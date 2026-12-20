"""Round 27 (Core Method Iteration): MD-MFD-v2.

Two clean, ablated upgrades built directly on ItemMFDT5 (enc_struct.py):
  1. LSSItemMFDT5 (--r27_lss): Level-Scoped 256-Way Softmax training & exact inference.
     - Instead of computing 32,128-way full-T5-vocabulary softmax (where >99.2% tokens are unused English words),
       projects each of the 5 target positions (s0, t0, t1, v0, v1) ONLY onto that level's valid code tokens
       (256-way tied rows of lm_head.weight).
     - Eliminates probability mass leakage onto dead tokens AND makes P1aOpt(..., restrict=True) 100% mathematically
       ranking-exact with training, cutting output-projection FLOPs by >100x (directly solving Audit §2.4 47 GFLOP critique).
  2. LSSGatedItemMFDT5 (--r27_lss --r27_mgate): adds Modality-Gated Item Encoder + Per-Item Stochastic Modality Dropout.
     - Pools each history item into (e_s, e_t, e_v) and applies a zero-initialized residual modality gate
       [g_t, g_v] = 1 + 0.5 * tanh(Linear([e_s; e_t; e_v])) + learned single-view norm scale (zero-init -> step 0 == MD-MFD).
     - During training, independently drops text or image branch on 15% of full-view history items (p_drop=0.15, half text / half image)
       to prevent unimodal shortcuts and build cross-item cross-modal synergy (inspired by ICML'26 SynGR, purely target-domain content-only).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput

from enc_struct import ItemMFDT5, MAX_ITEMS, OTHER, SLOTS


class GatedStructInput(nn.Module):
    """Drop-in replacement for StructInput with optional zero-initialized modality gate."""

    def __init__(self, vocab, d_model, use_gate=False):
        super().__init__()
        self.slot = nn.Embedding(len(SLOTS) + 1, d_model)
        self.rec = nn.Embedding(MAX_ITEMS, d_model)
        nn.init.zeros_(self.slot.weight)
        nn.init.zeros_(self.rec.weight)
        self.register_buffer("slot_of", torch.full((vocab,), OTHER, dtype=torch.long))
        self.use_gate = use_gate
        if use_gate:
            self.mod_gate = nn.Linear(3 * d_model, 2)
            nn.init.zeros_(self.mod_gate.weight)
            nn.init.zeros_(self.mod_gate.bias)
            # Zero-initialized residual scale boost when only one modality branch is present (e.g. text-only / image-only view)
            self.single_scale = nn.Parameter(torch.zeros(1))

    def set_table(self, tokenizer):
        from enc_struct import CODE_TOKEN, DEEP
        table = torch.full((len(tokenizer),), OTHER, dtype=torch.long)
        for tok, i in tokenizer.get_vocab().items():
            m = CODE_TOKEN.match(tok)
            if m and m.group(1) + m.group(2) in SLOTS:
                table[i] = SLOTS.index(m.group(1) + m.group(2))
            elif m and m.group(1) + m.group(2) in DEEP:
                table[i] = OTHER + 1 + DEEP.index(m.group(1) + m.group(2))
        self.slot_of = table.to(self.slot_of.device)

    def structure(self, ids):
        s = self.slot_of[ids]
        code = s != OTHER
        start = s == 0
        item = torch.cumsum(start.long(), 1) - 1
        n = start.sum(1, keepdim=True)
        rec = (n - 1 - item).clamp(0, MAX_ITEMS - 1)
        return s, code & (item >= 0), item, rec, n.squeeze(1)


class LSSItemMFDT5(ItemMFDT5):
    """ItemMFDT5 with Level-Scoped 256-Way Softmax and optional Modality-Gated Item Encoder + Stochastic Modality Dropout."""

    def __init__(self, config):
        super().__init__(config)
        self.r27_lss = bool(getattr(config, "r27_lss", False))
        self.r27_mgate = bool(getattr(config, "r27_mgate", False))
        self.r27_mod_drop = float(getattr(config, "r27_mod_drop", 0.0))
        if self.r27_mgate:
            self.struct = GatedStructInput(config.vocab_size, config.d_model, use_gate=True)
        # Level token buffers (populated by install_lss or reloaded from saved state_dict)
        # 5 levels for 1+2+2: 0=s0, 1=t0, 2=t1, 3=v0, 4=v1
        for lv in range(5):
            self.register_buffer(f"lss_tok_{lv}", torch.zeros(256, dtype=torch.long))
            self.register_buffer(f"lss_len_{lv}", torch.tensor(0, dtype=torch.long))
            self.register_buffer(f"lss_map_{lv}", torch.full((config.vocab_size,), -100, dtype=torch.long))

    def install_struct(self, tokenizer, mode):
        assert mode == "E2"
        dev = next(self.parameters()).device
        self.struct = GatedStructInput(len(tokenizer), self.config.d_model, use_gate=self.r27_mgate).to(dev)
        self.struct.set_table(tokenizer)
        self.struct_mode = mode
        self.config.struct_mode = mode
        return {
            "struct_mode": mode, "r27_mgate": self.r27_mgate, "r27_mod_drop": self.r27_mod_drop,
            "slot_tokens": {k: int((self.struct.slot_of == j).sum()) for j, k in enumerate(SLOTS)},
            "max_items": MAX_ITEMS, "zero_init": True,
        }

    def install_lss(self, cat, use_lss: bool, use_mgate: bool = False, mod_drop: float = 0.0):
        dev = next(self.parameters()).device
        self.r27_lss = bool(use_lss)
        self.r27_mgate = bool(use_mgate)
        self.r27_mod_drop = float(mod_drop)
        self.config.r27_lss = self.r27_lss
        self.config.r27_mgate = self.r27_mgate
        self.config.r27_mod_drop = self.r27_mod_drop
        V = self.config.vocab_size
        assert len(cat.tok) == 5, f"Expected 1+2+2 (5 levels), got {len(cat.tok)}"
        sizes = []
        for lv, toks in enumerate(cat.tok):
            t = toks.to(dev)
            n = len(t)
            sizes.append(int(n))
            buf_t = torch.zeros(max(256, n), dtype=torch.long, device=dev)
            buf_t[:n] = t
            self.register_buffer(f"lss_tok_{lv}", buf_t)
            self.register_buffer(f"lss_len_{lv}", torch.tensor(n, dtype=torch.long, device=dev))
            m = torch.full((V,), -100, dtype=torch.long, device=dev)
            m[t] = torch.arange(n, dtype=torch.long, device=dev)
            self.register_buffer(f"lss_map_{lv}", m)
        return {"r27_lss": self.r27_lss, "level_sizes": sizes, "r27_mgate": self.r27_mgate, "r27_mod_drop": self.r27_mod_drop}

    def struct_encode(self, input_ids, attention_mask):
        if not self.r27_mgate:
            return super().struct_encode(input_ids, attention_mask)

        emb = self.shared(input_ids)
        s, code, item, rec, n = self.struct.structure(input_ids)
        B, _, d = emb.shape
        nmax = max(int(n.max()), 1)
        idx = item.clamp(min=0)[..., None].expand(-1, -1, d)

        m_s = (code & (s == 0))[..., None].to(emb.dtype)
        m_t = (code & ((s == 1) | (s == 2)))[..., None].to(emb.dtype)
        m_v = (code & ((s == 3) | (s == 4)))[..., None].to(emb.dtype)

        es = torch.zeros(B, nmax, d, device=emb.device, dtype=emb.dtype).scatter_add(1, idx, emb * m_s)
        et = torch.zeros(B, nmax, d, device=emb.device, dtype=emb.dtype).scatter_add(1, idx, emb * m_t)
        ev = torch.zeros(B, nmax, d, device=emb.device, dtype=emb.dtype).scatter_add(1, idx, emb * m_v)

        idx1 = item.clamp(min=0)[..., None]
        has_t = torch.zeros(B, nmax, 1, device=emb.device, dtype=emb.dtype).scatter_add(1, idx1, m_t).clamp(max=1.0)
        has_v = torch.zeros(B, nmax, 1, device=emb.device, dtype=emb.dtype).scatter_add(1, idx1, m_v).clamp(max=1.0)

        # Per-item stochastic modality dropout during training on full-view items (never drops shared s or both branches)
        if self.training and self.r27_mod_drop > 0.0:
            both = (has_t > 0.5) & (has_v > 0.5)
            u = torch.rand(B, nmax, 1, device=emb.device)
            drop_t = both & (u < 0.5 * self.r27_mod_drop)
            drop_v = both & (u >= 0.5 * self.r27_mod_drop) & (u < self.r27_mod_drop)
            has_t = torch.where(drop_t, torch.zeros_like(has_t), has_t)
            has_v = torch.where(drop_v, torch.zeros_like(has_v), has_v)
            et = et * has_t
            ev = ev * has_v

        # Zero-init residual modality gate: g_t, g_v = 1 + 0.5 * tanh(Linear([es, et, ev]))
        gate_raw = self.struct.mod_gate(torch.cat([es, et, ev], dim=-1))   # (B, nmax, 2)
        g = 1.0 + 0.5 * torch.tanh(gate_raw)
        gt, gv = g[..., 0:1], g[..., 1:2]

        # Single-modality view norm compensation (zero-init -> 1.0 at step 0)
        single = ((has_t + has_v) == 1.0).to(emb.dtype)
        s_boost = 1.0 + single * self.struct.single_scale

        j = torch.arange(nmax, device=emb.device)[None]
        mask = (j < n[:, None]).long()
        rec_e = self.struct.rec((n[:, None] - 1 - j).clamp(0, MAX_ITEMS - 1)) * mask[..., None].to(emb.dtype)
        x = (es + s_boost * (has_t * gt * et + has_v * gv * ev)) * mask[..., None].to(emb.dtype) + rec_e

        out = self.encoder(inputs_embeds=x, attention_mask=mask, return_dict=True)
        return BaseModelOutput(last_hidden_state=out.last_hidden_state), mask

    def _lss_loss(self, dec_h, labels):
        """Compute exact Level-Scoped 256-Way Cross-Entropy over the 5 target slots (s0, t0, t1, v0, v1)."""
        # dec_h: (B, 2, L=4, d), labels: (B, 2, L=4)
        # Branch 0 (text): pos 0 -> s0 (lv 0), pos 2 -> t0 (lv 1), pos 3 -> t1 (lv 2)
        # Branch 1 (image): pos 2 -> v0 (lv 3), pos 3 -> v1 (lv 4)
        scale = self.config.d_model ** -0.5 if self.config.tie_word_embeddings else 1.0
        W = self.shared.full_weight() if hasattr(self.shared, "full_weight") else self.lm_head.weight
        slots = [(0, 0, 0), (0, 2, 1), (0, 3, 2), (1, 2, 3), (1, 3, 4)]
        tot_loss = 0.0
        tot_cnt = 0
        for br, pos, lv in slots:
            y_g = labels[:, br, pos]                                        # (B,)
            valid = y_g != -100
            cnt = int(valid.sum().item())
            if cnt == 0:
                continue
            n_lv = int(getattr(self, f"lss_len_{lv}").item())
            toks = getattr(self, f"lss_tok_{lv}")[:n_lv]
            lmap = getattr(self, f"lss_map_{lv}")
            y_loc = lmap[y_g[valid]]
            h_pos = dec_h[valid, br, pos] * scale                           # (cnt, d)
            logits_lv = F.linear(h_pos, W[toks]).float()                    # (cnt, n_lv)
            tot_loss = tot_loss + F.cross_entropy(logits_lv, y_loc, reduction="sum")
            tot_cnt += cnt
        return tot_loss / max(tot_cnt, 1)

    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, labels=None,
                encoder_outputs=None, **kwargs):
        if not self.r27_lss or labels is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   decoder_input_ids=decoder_input_ids, labels=labels,
                                   encoder_outputs=encoder_outputs, **kwargs)

        if encoder_outputs is None and input_ids is not None and self.struct_mode is not None:
            encoder_outputs, attention_mask = self.struct_encode(input_ids, attention_mask)
            input_ids = None
        elif encoder_outputs is None:
            encoder_outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)

        B, nb, L = decoder_input_ids.shape
        h = encoder_outputs[0].repeat_interleave(nb, 0)
        m = attention_mask.repeat_interleave(nb, 0)
        dec_out = self.decoder(
            input_ids=decoder_input_ids.reshape(B * nb, L),
            encoder_hidden_states=h,
            encoder_attention_mask=m,
            use_cache=False,
            return_dict=True,
        )
        dec_h = dec_out.last_hidden_state.view(B, nb, L, -1)
        loss = self._lss_loss(dec_h, labels)
        return Seq2SeqLMOutput(loss=loss, logits=None)
