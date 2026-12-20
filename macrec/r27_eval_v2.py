"""Evaluate a Round 27 MD-MFD-v2 checkpoint on valid & test (with restrict=True when r27_lss=True),
compute paired bootstrap 95% CI against frozen MD-MFD (r25_sel__ema999hr), and time batch-1 / batch-64 latency."""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import T5Tokenizer

from mfd_data import BRANCH_TOKENS, Catalog
from mfd_eval import load_mfd_model, load_split
from mfd_mv_infer import BIG, metrics
from r23_p1aopt import P1aOpt
from r27_eval_audit import bench_latency, build_args, paired_boot


@torch.no_grad()
def eval_split_ranks(model, cat, ds, coll, T, I, K=50, restrict=False, bs=256):
    popt = P1aOpt(model, cat, T, I)
    R = []
    for s0 in range(0, len(ds), bs):
        batch = [ds[j] for j in range(s0, min(s0 + bs, len(ds)))]
        inp = coll(batch)
        ids, mask = inp["input_ids"].cuda(), inp["attention_mask"].cuda()
        tgt = torch.tensor([b["labels"] for b in batch], device="cuda")
        user, item, score = popt.infer(ids, mask, K, restrict=restrict)
        B = len(tgt)
        hit = item == tgt[user]
        ts = torch.full((B,), float("-inf"), device="cuda")
        ts[user[hit]] = score[hit]
        better = (score > ts[user]) | ((score == ts[user]) & (item < tgt[user]))
        r = torch.bincount(user[better], minlength=B)
        fin = torch.isfinite(ts)
        R.append(torch.where(fin, r, torch.full_like(r, BIG)).cpu())
    return torch.cat(R)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ref_ckpt", default=None, help="Frozen MD-MFD checkpoint for paired CI")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    idx_file = ".index_md122_a05_ep500_reassign.json"
    tok = T5Tokenizer.from_pretrained(args.ckpt)
    model = load_mfd_model(args.ckpt).cuda().eval()
    restrict = bool(getattr(model.config, "r27_lss", False))
    a = build_args(args.data_path, args.dataset, idx_file)
    cat = Catalog(a, tok, "cuda")
    T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
    ds_val, coll_val = load_split(a, "valid", tok)
    ds_test, coll_test = load_split(a, "test", tok)

    r_val = eval_split_ranks(model, cat, ds_val, coll_val, T, I, K=50, restrict=restrict)
    r_test = eval_split_ranks(model, cat, ds_test, coll_test, T, I, K=50, restrict=restrict)
    m_val, m_test = metrics(r_val), metrics(r_test)

    lat = dict(
        bs1=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=restrict, bs=1, n_batches=50),
        bs64=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=restrict, bs=64, n_batches=10),
    )

    out = dict(
        dataset=args.dataset, seed=args.seed, ckpt=args.ckpt, restrict=restrict,
        r27_lss=bool(getattr(model.config, "r27_lss", False)),
        r27_mgate=bool(getattr(model.config, "r27_mgate", False)),
        r27_mod_drop=float(getattr(model.config, "r27_mod_drop", 0.0)),
        valid=m_val, test=m_test, latency=lat,
    )

    if args.ref_ckpt and os.path.isdir(args.ref_ckpt):
        del model
        torch.cuda.empty_cache()
        ref_m = load_mfd_model(args.ref_ckpt).cuda().eval()
        r_ref = eval_split_ranks(ref_m, cat, ds_test, coll_test, T, I, K=50, restrict=False)
        out["ref_test"] = metrics(r_ref)
        out["paired_hr10_vs_ref"] = paired_boot(r_test, r_ref)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    json.dump(out, open(args.out_json, "w"), indent=2)
    print(f"[r27_eval_v2] {args.dataset} restrict={restrict} | valid H@10={m_val['hr10']:.4f} | "
          f"test H@1={m_test['hr1']:.4f} H@5={m_test['hr5']:.4f} H@10={m_test['hr10']:.4f} "
          f"N@5={m_test['ndcg5']:.4f} N@10={m_test['ndcg10']:.4f} | "
          f"lat bs1={lat['bs1']['ms_per_user']:.2f}ms bs64={lat['bs64']['ms_per_user']:.3f}ms", flush=True)
    if "paired_hr10_vs_ref" in out:
        print(f"  vs frozen MD-MFD: diff={out['paired_hr10_vs_ref']['mean']:+.4f} CI={out['paired_hr10_vs_ref']['ci95']}", flush=True)


if __name__ == "__main__":
    main()
