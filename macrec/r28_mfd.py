"""Round 28: Two Strictly Independent Single-Domain Upgrades on Exact MD-MFD.

Both modes sit directly on top of exact ItemMFDT5 + GeoEmbedding (full-vocabulary softmax, lr=2e-3,
EMA 0.999, val HR@10 checkpoint selection, exact P1aOpt(restrict=False) inference) with ZERO extra
parameters, ZERO persistent state_dict keys, and ZERO inference overhead (0.00 ms).

Mode 1 (--r28_mode syn): MD-MFD-Syn (s-Aware Saliency-Guided Dominant-Modality Masking + Synergy InfoNCE)
  - Targets the empirical modality-redundancy / e_s shortcut found in R27 Audit Part A.
  - On full-view training examples, uses last-layer encoder self-attention + contextual modality projection
    to diagnose each user historys dominant modality (text vs image) and top-r most salient items.
  - Masks BOTH dominant modality e_dom AND shared root e_s on those top-r items -> anchor H_mask (forcing
    prediction through the non-dominant modality + cross-item context).
  - Constructs detached pure-dominant-modality shortcut negative H_uni (e_dom only, no e_s, no non-dom).
  - Optimizes convexly-normalized generative CE ((1 - alpha)*CE_ori + alpha*CE_mask) + lambda_syn * L_syn,
    pulling pooled decoder representation z_mask toward holistic z_ori and away from shortcut z_uni.

Mode 2 (--r28_mode comp): MD-MFD-Comp (Exposure-Bias-Free Composite-Score Hard-Negative Ranking)
  - Targets the train-test mismatch of MFD: standard training only ever runs teacher-forced true root f*,
    whereas inference ranks ~1,000 items across top-50 roots by exact composite score:
      S(i) = log P(f_i) + 0.5*(log P(t1_i|f_i) + log P(t2_i|f_i,t1_i)) + 0.5*(log P(v1_i|f_i) + log P(v2_i|f_i,v1_i)).
  - At each training step, uses live exact log P(f) + 4-slot branch embedding dot-product (0.2 ms) to mine
    M_cross hardest cross-root catalog items (f != f*) + M_sib hardest within-root sibling items (f == f*, i != i*),
    evaluates their EXACT full-vocabulary 2-branch T5 composite MFD scores S(i^-), and adds a margin-InfoNCE
    loss directly enforcing S(i*) > S(i^-) + margin.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput

from enc_struct import ItemMFDT5, MAX_ITEMS


class R28ItemMFDT5(ItemMFDT5):
    """Exact ItemMFDT5 at eval/deploy; mutually-exclusive syn or comp training objective when self.training."""

    def __init__(self, config):
        super().__init__(config)
        self.r28_mode = getattr(config, "r28_mode", "none")
        # Direction 1 (syn) hyperparams
        self.syn_mask_ratio = float(getattr(config, "syn_mask_ratio", 0.30))
        self.syn_alpha_mask = float(getattr(config, "syn_alpha_mask", 0.15))
        self.syn_lambda = float(getattr(config, "syn_lambda", 0.02))
        self.syn_tau = float(getattr(config, "syn_tau", 0.07))
        self.syn_drop_s = bool(getattr(config, "syn_drop_s", True))
        # Direction 2 (comp) hyperparams
        self.comp_m_cross = int(getattr(config, "comp_m_cross", 3))
        self.comp_m_sib = int(getattr(config, "comp_m_sib", 1))
        self.comp_lambda = float(getattr(config, "comp_lambda", 0.12))
        self.comp_margin = float(getattr(config, "comp_margin", 0.20))
        self.comp_tau = float(getattr(config, "comp_tau", 1.0))
        self.r28_T = -1
        self.r28_I = -1

    def install_r28(self, cat, tokenizer, mode="none", **kw):
        assert mode in ("none", "syn", "comp"), f"Invalid r28_mode: {mode}"
        self.r28_mode = mode
        self.config.r28_mode = mode
        for k, v in kw.items():
            if v is not None and hasattr(self, k):
                setattr(self, k, v)
                setattr(self.config, k, v)

        dev = next(self.parameters()).device
        T, I = tokenizer.convert_tokens_to_ids(["<T>", "<I>"])
        self.r28_T = int(T)
        self.r28_I = int(I)

        assert len(cat.tok) == 5, f"Expected 1+2+2 (5 levels), got {len(cat.tok)}"
        V = max(len(tokenizer), self.config.vocab_size) + 16
        tok2loc = torch.zeros(V, dtype=torch.long, device=dev)
        for lv in range(5):
            t = cat.tok[lv].to(dev)
            tok2loc[t] = torch.arange(len(t), dtype=torch.long, device=dev)

        item_tok = cat.item_tok.to(dev)                                      # (N_items, 5)
        c = tok2loc[item_tok]
        keys = ((((c[:, 0] * 512 + c[:, 1]) * 512 + c[:, 2]) * 512 + c[:, 3]) * 512 + c[:, 4])
        s_keys, s_ord = torch.sort(keys)
        assert len(torch.unique(s_keys)) == len(s_keys), "Duplicate 5-code item keys in catalog"

        # Non-persistent buffers: never pollute state_dict / saved safetensors
        self.register_buffer("r28_tok2loc", tok2loc, persistent=False)
        self.register_buffer("r28_item_tok", item_tok, persistent=False)
        self.register_buffer("r28_item_f", cat.code[:, 0].to(dev), persistent=False)
        self.register_buffer("r28_f_tok", cat.tok[0].to(dev), persistent=False)
        self.register_buffer("r28_sorted_keys", s_keys, persistent=False)
        self.register_buffer("r28_sorted_items", s_ord, persistent=False)

        info = {"r28_mode": mode}
        if mode == "syn":
            info.update(dict(
                syn_mask_ratio=self.syn_mask_ratio, syn_alpha_mask=self.syn_alpha_mask,
                syn_lambda=self.syn_lambda, syn_tau=self.syn_tau, syn_drop_s=self.syn_drop_s,
            ))
        elif mode == "comp":
            info.update(dict(
                comp_m_cross=self.comp_m_cross, comp_m_sib=self.comp_m_sib,
                comp_lambda=self.comp_lambda, comp_margin=self.comp_margin, comp_tau=self.comp_tau,
            ))
        return info

    def _decompose_items(self, input_ids):
        """Decompose tokenized history into per-item (es, et, ev, has_t, has_v, mask, rec_e)."""
        emb = self.shared(input_ids)
        s, code, item, _, n = self.struct.structure(input_ids)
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

        j = torch.arange(nmax, device=emb.device)[None]
        mask = (j < n[:, None]).long()
        rec_e = self.struct.rec((n[:, None] - 1 - j).clamp(0, MAX_ITEMS - 1)) * mask[..., None].to(emb.dtype)
        return es, et, ev, has_t, has_v, mask, rec_e

    def _run_decoder(self, enc_h, enc_mask, decoder_input_ids):
        """Exact MFD 2-branch decoder pass returning BOTH pre-head hidden states (B, 2, L, d) and logits (B, 2, L, V)."""
        B, nb, L = decoder_input_ids.shape
        h = enc_h.repeat_interleave(nb, 0)
        m = enc_mask.repeat_interleave(nb, 0)
        dec_out = self.decoder(
            input_ids=decoder_input_ids.reshape(B * nb, L),
            encoder_hidden_states=h,
            encoder_attention_mask=m,
            use_cache=False,
            return_dict=True,
        )
        dec_h = dec_out.last_hidden_state.view(B, nb, L, -1)
        scale = (self.config.d_model ** -0.5) if self.config.tie_word_embeddings else 1.0
        logits = self.lm_head(dec_h * scale)
        return dec_h, logits

    def _forward_syn(self, input_ids, attention_mask, decoder_input_ids, labels):
        """Direction 1: s-Aware Saliency-Guided Dominant-Modality Masking + Tripartite Synergy InfoNCE."""
        es, et, ev, has_t, has_v, mask, rec_e = self._decompose_items(input_ids)
        m3 = mask[..., None].to(es.dtype)
        x_ori = (es + et + ev) * m3 + rec_e

        enc_ori = self.encoder(inputs_embeds=x_ori, attention_mask=mask, output_attentions=True, return_dict=True)
        dec_h_ori, logits_ori = self._run_decoder(enc_ori.last_hidden_state, mask, decoder_input_ids)
        B = decoder_input_ids.shape[0]
        V = logits_ori.size(-1)

        # Full-view examples in batch (examples possessing both text and image branches)
        both_item = (has_t.squeeze(-1) > 0.5) & (has_v.squeeze(-1) > 0.5) & (mask == 1)
        idx_full = torch.nonzero(both_item.any(dim=1), as_tuple=False).squeeze(-1)
        if idx_full.numel() == 0 or (self.syn_alpha_mask == 0.0 and self.syn_lambda == 0.0):
            loss = F.cross_entropy(logits_ori.reshape(-1, V).float(), labels.reshape(-1), ignore_index=-100)
            return Seq2SeqLMOutput(loss=loss, logits=logits_ori)

        Bf = idx_full.numel()
        es_f, et_f, ev_f = es[idx_full], et[idx_full], ev[idx_full]
        has_t_f, has_v_f = has_t[idx_full], has_v[idx_full]
        mask_f, rec_f = mask[idx_full], rec_e[idx_full]
        m3_f = mask_f[..., None].to(es.dtype)

        with torch.no_grad():
            # 1. Item saliency from last encoder self-attention layer (B_f, H, nmax, nmax)
            attn_f = enc_ori.attentions[-1][idx_full]
            q_valid = mask_f[:, None, :, None].float()
            n_u = mask_f.sum(dim=1).clamp(min=1)                             # (B_f,)
            item_imp = (attn_f * q_valid).mean(dim=1).sum(dim=1) / n_u[:, None].float()
            item_imp = item_imp * mask_f.float()                             # (B_f, nmax)

            # 2. Per-item contextual modality contribution -> diagnose dominant modality per user history
            h_enc_f = enc_ori.last_hidden_state[idx_full].detach().float()
            contrib_t = F.relu((h_enc_f * et_f.detach().float()).sum(-1)) + 0.1 * et_f.detach().float().norm(dim=-1)
            contrib_v = F.relu((h_enc_f * ev_f.detach().float()).sum(-1)) + 0.1 * ev_f.detach().float().norm(dim=-1)
            sal_t = item_imp * contrib_t * (has_t_f.squeeze(-1) > 0.5).float()
            sal_v = item_imp * contrib_v * (has_v_f.squeeze(-1) > 0.5).float()

            dom_is_t = sal_t.sum(dim=1) >= sal_v.sum(dim=1)                  # (B_f,)
            dom_sal = torch.where(dom_is_t[:, None], sal_t, sal_v).masked_fill(mask_f == 0, -1e9)

            # 3. Select top-r most salient items to suppress dominant shortcut (and e_s shortcut)
            k_u = (n_u.float() * self.syn_mask_ratio).round().long().clamp(min=1)
            k_u = torch.minimum(k_u, n_u)
            ranks = dom_sal.argsort(dim=1, descending=True).argsort(dim=1)
            is_masked = (ranks < k_u[:, None]) & (mask_f == 1)               # (B_f, nmax)

            # Unimodal shortcut negative view (pure dominant-specific modality across history, detached)
            dt = dom_is_t[:, None, None].to(es.dtype)
            x_uni = (dt * et_f + (1.0 - dt) * ev_f) * m3_f + rec_f
            enc_uni = self.encoder(inputs_embeds=x_uni, attention_mask=mask_f, return_dict=True)
            B_u, nb_u, L_u = decoder_input_ids[idx_full].shape
            dec_uni_out = self.decoder(
                input_ids=decoder_input_ids[idx_full].reshape(B_u * nb_u, L_u),
                encoder_hidden_states=enc_uni.last_hidden_state.repeat_interleave(nb_u, 0),
                encoder_attention_mask=mask_f.repeat_interleave(nb_u, 0),
                use_cache=False,
                return_dict=True,
            )
            dec_h_uni = dec_uni_out.last_hidden_state.view(Bf, nb_u, L_u, -1).detach()

        # Construct differentiable masked anchor view x_mask
        m_keep = (~is_masked)[..., None].to(es.dtype)
        dt = dom_is_t[:, None, None].to(es.dtype)
        es_mask = es_f * m_keep if self.syn_drop_s else es_f
        et_mask = et_f * (m_keep + (1.0 - m_keep) * (1.0 - dt))
        ev_mask = ev_f * (m_keep + (1.0 - m_keep) * dt)
        x_mask = (es_mask + et_mask + ev_mask) * m3_f + rec_f

        enc_mask = self.encoder(inputs_embeds=x_mask, attention_mask=mask_f, return_dict=True)
        dec_h_mask, logits_mask = self._run_decoder(enc_mask.last_hidden_state, mask_f, decoder_input_ids[idx_full])

        # Mask-aware pooling over the 5 valid target positions
        lab_f = labels[idx_full]
        valid_f = (lab_f != -100).to(dec_h_mask.dtype)[..., None]            # (B_f, 2, L, 1)
        denom = valid_f.sum(dim=(1, 2)).clamp(min=1.0)
        z_ori = (dec_h_ori[idx_full] * valid_f).sum(dim=(1, 2)) / denom
        z_mask = (dec_h_mask * valid_f).sum(dim=(1, 2)) / denom
        z_uni = (dec_h_uni * valid_f).sum(dim=(1, 2)) / denom

        sim_pos = F.cosine_similarity(z_mask.float(), z_ori.float(), dim=-1) / self.syn_tau
        sim_neg = F.cosine_similarity(z_mask.float(), z_uni.float(), dim=-1) / self.syn_tau
        logits_syn = torch.stack([sim_pos, sim_neg], dim=1)
        loss_syn = F.cross_entropy(logits_syn, torch.zeros(Bf, dtype=torch.long, device=logits_syn.device))

        # Convexly normalized generative NLL (keeps 1.0x CE gradient scale!) + lambda_syn * L_syn
        nll_ori = F.cross_entropy(
            logits_ori.reshape(-1, V).float(), labels.reshape(-1), ignore_index=-100, reduction="none"
        ).view(B, -1).sum(dim=1)
        nll_mask = F.cross_entropy(
            logits_mask.reshape(-1, V).float(), lab_f.reshape(-1), ignore_index=-100, reduction="none"
        ).view(Bf, -1).sum(dim=1)
        nll_mix = nll_ori.clone()
        nll_mix[idx_full] = (1.0 - self.syn_alpha_mask) * nll_ori[idx_full] + self.syn_alpha_mask * nll_mask
        tot_valid = (labels != -100).sum().clamp(min=1)
        loss_ce = nll_mix.sum() / tot_valid
        loss = loss_ce + self.syn_lambda * loss_syn
        return Seq2SeqLMOutput(loss=loss, logits=logits_ori)

    def _lookup_gt_items(self, y_f, y_t0, y_t1, y_v0, y_v1):
        """O(log N) exact item ID recovery from the 5 target SID tokens."""
        t2l = self.r28_tok2loc
        k = ((((t2l[y_f] * 512 + t2l[y_t0]) * 512 + t2l[y_t1]) * 512 + t2l[y_v0]) * 512 + t2l[y_v1])
        pos = torch.searchsorted(self.r28_sorted_keys, k).clamp(max=len(self.r28_sorted_keys) - 1)
        return self.r28_sorted_items[pos]

    def _forward_comp(self, input_ids, attention_mask, decoder_input_ids, labels):
        """Direction 2: Exposure-Bias-Free Composite-Score Hard-Negative Ranking."""
        enc_out, enc_mask = self.struct_encode(input_ids, attention_mask)
        enc_h = enc_out[0]
        dec_h_pos, logits_pos = self._run_decoder(enc_h, enc_mask, decoder_input_ids)
        V = logits_pos.size(-1)
        loss_ce = F.cross_entropy(logits_pos.reshape(-1, V).float(), labels.reshape(-1), ignore_index=-100)

        if self.comp_lambda <= 0.0 or labels.shape[2] != 4:
            return Seq2SeqLMOutput(loss=loss_ce, logits=logits_pos)

        valid_c = (
            (labels[:, 0, 0] != -100) & (labels[:, 0, 2] != -100) & (labels[:, 0, 3] != -100)
            & (labels[:, 1, 2] != -100) & (labels[:, 1, 3] != -100)
        )
        idx_c = torch.nonzero(valid_c, as_tuple=False).squeeze(-1)
        if idx_c.numel() == 0:
            return Seq2SeqLMOutput(loss=loss_ce, logits=logits_pos)

        Bc = idx_c.numel()
        y_f = labels[idx_c, 0, 0]
        y_t0, y_t1 = labels[idx_c, 0, 2], labels[idx_c, 0, 3]
        y_v0, y_v1 = labels[idx_c, 1, 2], labels[idx_c, 1, 3]

        # Exact positive MFD composite score S(i* | H)
        lp_f0 = logits_pos[idx_c, 0, 0].float().log_softmax(-1)              # (Bc, V)
        lp_t0 = logits_pos[idx_c, 0, 2].float().log_softmax(-1)
        lp_t1 = logits_pos[idx_c, 0, 3].float().log_softmax(-1)
        lp_v0 = logits_pos[idx_c, 1, 2].float().log_softmax(-1)
        lp_v1 = logits_pos[idx_c, 1, 3].float().log_softmax(-1)

        s_pos = (
            lp_f0.gather(1, y_f[:, None]).squeeze(1)
            + 0.5 * (lp_t0.gather(1, y_t0[:, None]).squeeze(1) + lp_t1.gather(1, y_t1[:, None]).squeeze(1))
            + 0.5 * (lp_v0.gather(1, y_v0[:, None]).squeeze(1) + lp_v1.gather(1, y_v1[:, None]).squeeze(1))
        )                                                                    # (Bc,)

        scale = (self.config.d_model ** -0.5) if self.config.tie_word_embeddings else 1.0
        # Fast online mining of M_cross hardest cross-root items + M_sib hardest within-root sibling items
        with torch.no_grad():
            gt_items = self._lookup_gt_items(y_f, y_t0, y_t1, y_v0, y_v1)    # (Bc,)
            gt_f = self.r28_item_f[gt_items]                                 # (Bc,)
            lpf_cat = lp_f0.detach()[:, self.r28_f_tok][:, self.r28_item_f]  # (Bc, N_items)

            W_full = (self.shared.full_weight() if hasattr(self.shared, "full_weight") else self.lm_head.weight).detach().float()
            K_4 = W_full[self.r28_item_tok[:, 1:5]].reshape(self.r28_item_tok.shape[0], -1)  # (N_items, 4*d)
            Q_4 = torch.stack([
                dec_h_pos[idx_c, 0, 2], dec_h_pos[idx_c, 0, 3],
                dec_h_pos[idx_c, 1, 2], dec_h_pos[idx_c, 1, 3],
            ], dim=1).detach().float().reshape(Bc, -1) * scale               # (Bc, 4*d)
            fast_score = lpf_cat + 0.5 * (Q_4 @ K_4.t())                     # (Bc, N_items)
            fast_score.scatter_(1, gt_items[:, None], -1e9)

            same_root = (self.r28_item_f[None, :] == gt_f[:, None])          # (Bc, N_items)
            neg_parts = []
            if self.comp_m_cross > 0:
                cross_scores = fast_score.masked_fill(same_root, -1e9)
                neg_cross = cross_scores.topk(self.comp_m_cross, dim=1).indices
                neg_parts.append(neg_cross)
            else:
                neg_cross = None
            if self.comp_m_sib > 0:
                # Prioritize same-root siblings; fall back cleanly to next hardest non-gt item for singleton roots
                sib_scores = torch.where(same_root, fast_score, fast_score - 1e4)
                sib_scores.scatter_(1, gt_items[:, None], -1e9)
                if neg_cross is not None:
                    sib_scores.scatter_(1, neg_cross, -1e8)
                neg_sib = sib_scores.topk(self.comp_m_sib, dim=1).indices
                neg_parts.append(neg_sib)
            neg_items = torch.cat(neg_parts, dim=1)                          # (Bc, M)

        M = neg_items.shape[1]
        c_neg = self.r28_item_tok[neg_items]                                 # (Bc, M, 5)
        # Depth-0 log P(f_neg | H) is ALREADY computed in lp_f0!
        s_neg_f = lp_f0.gather(1, c_neg[:, :, 0])                            # (Bc, M)

        start_tok = torch.full_like(c_neg[:, :, 0:1], self.config.decoder_start_token_id)
        T_tok = torch.full_like(start_tok, self.r28_T)
        I_tok = torch.full_like(start_tok, self.r28_I)
        dec_neg_t = torch.cat([start_tok, c_neg[:, :, 0:1], T_tok, c_neg[:, :, 1:2]], dim=-1)
        dec_neg_i = torch.cat([start_tok, c_neg[:, :, 0:1], I_tok, c_neg[:, :, 3:4]], dim=-1)
        dec_neg = torch.stack([dec_neg_t, dec_neg_i], dim=2)                 # (Bc, M, 2, 4)

        dec_neg_out = self.decoder(
            input_ids=dec_neg.reshape(Bc * M * 2, 4),
            encoder_hidden_states=enc_h[idx_c].repeat_interleave(M * 2, 0),
            encoder_attention_mask=enc_mask[idx_c].repeat_interleave(M * 2, 0),
            use_cache=False,
            return_dict=True,
        )
        # Project ONLY positions 2 and 3 (t0, t1 / v0, v1) to cut vocab matmul in half
        h_neg_23 = dec_neg_out.last_hidden_state.view(Bc, M, 2, 4, -1)[:, :, :, 2:4, :]
        lp_neg_23 = self.lm_head(h_neg_23 * scale).float().log_softmax(-1)   # (Bc, M, 2, 2, V)

        lp_nt0 = lp_neg_23[:, :, 0, 0].gather(-1, c_neg[:, :, 1:2]).squeeze(-1)
        lp_nt1 = lp_neg_23[:, :, 0, 1].gather(-1, c_neg[:, :, 2:3]).squeeze(-1)
        lp_nv0 = lp_neg_23[:, :, 1, 0].gather(-1, c_neg[:, :, 3:4]).squeeze(-1)
        lp_nv1 = lp_neg_23[:, :, 1, 1].gather(-1, c_neg[:, :, 4:5]).squeeze(-1)

        s_neg = s_neg_f + 0.5 * (lp_nt0 + lp_nt1) + 0.5 * (lp_nv0 + lp_nv1)  # (Bc, M)
        slate = torch.cat([s_pos[:, None], s_neg + self.comp_margin], dim=1) / self.comp_tau
        loss_comp = F.cross_entropy(slate, torch.zeros(Bc, dtype=torch.long, device=slate.device))

        loss = loss_ce + self.comp_lambda * loss_comp
        return Seq2SeqLMOutput(loss=loss, logits=logits_pos)

    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, labels=None,
                encoder_outputs=None, **kwargs):
        if (
            not self.training
            or labels is None
            or self.r28_mode == "none"
            or input_ids is None
            or self.struct_mode is None
        ):
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids, labels=labels,
                encoder_outputs=encoder_outputs, **kwargs,
            )
        if self.r28_mode == "syn":
            return self._forward_syn(input_ids, attention_mask, decoder_input_ids, labels)
        if self.r28_mode == "comp":
            return self._forward_comp(input_ids, attention_mask, decoder_input_ids, labels)
        raise ValueError(f"Unknown r28_mode: {self.r28_mode}")
