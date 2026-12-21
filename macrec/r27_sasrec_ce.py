"""Round 27 (Audit P0-B): Exact-split Full-Catalog Cross-Entropy SASRec (SASRec-CE).

Closes literature_audit_md_mfd.md High-Risk #3: evaluates a properly trained full-catalog Cross-Entropy
SASRec on the exact same Amazon 2018 splits (<D>.inter.json, leave-one-out, history <= 20, full ranking
over all N items, ties broken by item id, identical HR@1/5/10 and NDCG@5/10 to macrec/evaluate.py).
Uses RIGHT-padding + length-indexed readout so causal attention NEVER encounters all-masked rows.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_splits_from_json(path: str, max_len: int):
    raw = json.load(open(path))
    tr_s, tr_t, va_s, va_t, te_s, te_t = [], [], [], [], [], []
    n_items = 0
    for uid in sorted(raw.keys(), key=lambda x: int(x)):
        items = [int(i) for i in raw[uid]]
        if not items:
            continue
        n_items = max(n_items, max(items) + 1)
        if len(items) >= 3:
            train_seq = items[:-2]
            for k in range(1, len(train_seq)):
                tr_s.append(train_seq[:k][-max_len:])
                tr_t.append(train_seq[k])
            va_s.append(items[:-2][-max_len:])
            va_t.append(items[-2])
            te_s.append(items[:-1][-max_len:])
            te_t.append(items[-1])
    return n_items, (tr_s, tr_t), (va_s, va_t), (te_s, te_t)


class SeqDS(Dataset):
    def __init__(self, seqs, tgts, max_len: int):
        self.seqs = seqs
        self.tgts = tgts
        self.max_len = max_len

    def __len__(self):
        return len(self.tgts)

    def __getitem__(self, i):
        s = self.seqs[i]
        L = len(s)
        # RIGHT-pad with 0 (items shifted by +1); valid positions are 0..L-1 so causal attn is never all-masked
        x = [v + 1 for v in s] + [0] * (self.max_len - L)
        return torch.tensor(x, dtype=torch.long), torch.tensor(L - 1, dtype=torch.long), torch.tensor(self.tgts[i], dtype=torch.long)


class SASRecCE(nn.Module):
    def __init__(self, n_items: int, max_len: int = 20, d_model: int = 128, n_heads: int = 2,
                 n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.n_items = n_items
        self.max_len = max_len
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.emb_ln = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_ln = nn.LayerNorm(d_model)
        # Float additive causal mask (-inf above diagonal)
        mask = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, last_idx):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.item_emb(x) + self.pos_emb(pos)
        h = self.emb_drop(self.emb_ln(h))
        # With right-padding + causal mask, valid positions 0..last_idx ONLY attend to valid positions <= themselves
        h = self.encoder(h, mask=self.causal_mask[:L, :L])
        h_last = self.final_ln(h[torch.arange(B, device=x.device), last_idx])
        logits = F.linear(h_last, self.item_emb.weight[1:])
        return logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ranks = []
    tot_loss, n = 0.0, 0
    for x, last_idx, y in loader:
        x, last_idx, y = x.to(device), last_idx.to(device), y.to(device)
        logits = model(x, last_idx)
        assert torch.isfinite(logits).all(), "Non-finite logits in evaluate!"
        loss = F.cross_entropy(logits, y, reduction="sum")
        tot_loss += float(loss.item())
        n += len(y)
        ts = logits.gather(1, y[:, None])
        item_ids = torch.arange(logits.size(1), device=device)[None, :]
        better = (logits > ts) | ((logits == ts) & (item_ids < y[:, None]))
        r = better.sum(dim=1)
        ranks.append(r.cpu().numpy())
    ranks = np.concatenate(ranks)
    hr1 = float((ranks < 1).mean())
    hr5 = float((ranks < 5).mean())
    hr10 = float((ranks < 10).mean())
    ndcg5 = float(np.where(ranks < 5, 1.0 / np.log2(ranks + 2.0), 0.0).mean())
    ndcg10 = float(np.where(ranks < 10, 1.0 / np.log2(ranks + 2.0), 0.0).mean())
    return dict(loss=tot_loss / n, hr1=hr1, hr5=hr5, hr10=hr10, ndcg5=ndcg5, ndcg10=ndcg10, n=int(n))


def run_one(args, dataset: str, seed: int):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ddir = os.path.join(args.data_path, dataset)
    n_items, (tr_s, tr_t), (va_s, va_t), (te_s, te_t) = load_splits_from_json(
        os.path.join(ddir, f"{dataset}.inter.json"), args.max_len
    )
    print(f"[SASRec-CE] {dataset}: items={n_items} train={len(tr_t)} valid={len(va_t)} test={len(te_t)}", flush=True)

    tr_loader = DataLoader(SeqDS(tr_s, tr_t, args.max_len), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(SeqDS(va_s, va_t, args.max_len), batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(SeqDS(te_s, te_t, args.max_len), batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    model = SASRecCE(n_items, args.max_len, args.d_model, args.n_heads, args.n_layers, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val, best_ep, best_state, bad = None, 0, None, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, last_idx, y in tr_loader:
            x, last_idx, y = x.to(device, non_blocking=True), last_idx.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x, last_idx)
            loss = F.cross_entropy(logits, y)
            assert torch.isfinite(loss), f"Non-finite loss at ep {ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val = evaluate(model, va_loader, device)
        key = (val["hr10"], val["ndcg10"])
        if best_val is None or key > (best_val["hr10"], best_val["ndcg10"]):
            best_val = val
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    test = evaluate(model, te_loader, device)
    elapsed = time.time() - t0
    res = dict(dataset=dataset, seed=seed, n_items=n_items, best_epoch=best_ep, elapsed_s=round(elapsed, 1),
               valid=best_val, test=test,
               hparams=dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
                            dropout=args.dropout, lr=args.lr, wd=args.wd, batch_size=args.batch_size))
    print(f"[SASRec-CE] {dataset} s{seed} ep={best_ep} ({elapsed:.1f}s) | "
          f"valid H@10={best_val['hr10']:.4f} N@10={best_val['ndcg10']:.4f} | "
          f"test H@1={test['hr1']:.4f} H@5={test['hr5']:.4f} H@10={test['hr10']:.4f} "
          f"N@5={test['ndcg5']:.4f} N@10={test['ndcg10']:.4f}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--datasets", default="Arts,Instruments,Games")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--out_json", required=True)
    p.add_argument("--max_len", type=int, default=20)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=2)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    args = p.parse_args()

    runs = []
    summary = {}
    for d in args.datasets.split(","):
        d_runs = []
        for s in [int(x) for x in args.seeds.split(",")]:
            r = run_one(args, d, s)
            runs.append(r)
            d_runs.append(r)
        summary[d] = {
            m: {"mean": float(np.mean([r["test"][m] for r in d_runs])),
                "std": float(np.std([r["test"][m] for r in d_runs], ddof=0))}
            for m in ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    json.dump({"summary": summary, "runs": runs}, open(args.out_json, "w"), indent=2)
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
