"""Round 27 (Audit P0-A): Zero-Collision Reassignment (ZCR) for TIGER / Early-Fusion RQ-VAE checkpoints.

Eliminates the collision-index confounder identified in literature_audit_md_mfd.md (High-Risk #1, CIKM 2026
FaithfulEvalSID & RecSys 2026 Don't Waste the Last Token): keeps levels 0..L-2 fixed and reassigns colliding
items on the last level to the nearest unused code (smallest quantization distance increase), with NO extra
collision token (3-token SID instead of 3+1). Deterministic.
"""
import argparse
import collections
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--data_path", default=None, help="Override data_path stored in checkpoint")
    p.add_argument("--output_file", required=True)
    p.add_argument("--content", default="text", choices=["text", "image"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stats_file", default=None)
    a = p.parse_args()

    ckpt = torch.load(a.ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    data_path = a.data_path or args.data_path
    if not os.path.exists(data_path):
        # Fallback: map /scratch/yw8866 -> /scratch/qz2086 or vice versa
        alt = data_path.replace("/scratch/yw8866", os.environ.get("MMGEN_ROOT", "/scratch/qz2086"))
        if os.path.exists(alt):
            data_path = alt
    data = EmbDataset(data_path)
    model = RQVAE(
        in_dim=data.dim, num_emb_list=args.num_emb_list, e_dim=args.e_dim,
        layers=args.layers, dropout_prob=args.dropout_prob, bn=args.bn,
        loss_type=args.loss_type, quant_loss_weight=args.quant_loss_weight,
        kmeans_init=args.kmeans_init, kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons, sk_iters=args.sk_iters,
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(a.device).eval()

    all_codes, all_dists = [], []
    with torch.no_grad():
        for d in DataLoader(data, batch_size=1024, shuffle=False):
            idx, dist = model.get_indices(d.to(a.device), use_sk=False)
            all_codes.append(idx.view(-1, idx.shape[-1]).cpu().numpy())
            all_dists.append(dist.cpu().numpy())

    codes = np.concatenate(all_codes).astype(int)          # (N, L)
    dists = np.concatenate(all_dists).astype(np.float64)   # (N, L, K)
    N, L = codes.shape
    K = dists.shape[-1]

    groups = collections.defaultdict(list)
    for item in range(N):
        groups[tuple(codes[item].tolist())].append(item)

    n_unique_before = len(groups)
    used = set(groups.keys())
    reassigned = codes.copy()
    moved = 0
    moved_l2 = 0
    delta_dists = []

    # Deterministic order: process colliding groups sorted by tuple
    for tup in sorted(groups.keys()):
        items = groups[tup]
        if len(items) == 1:
            continue
        # Item with smallest last-level quantization distance keeps the tuple
        items_sorted = sorted(items, key=lambda i: (dists[i, L - 1, tup[L - 1]], i))
        prefix = tup[:-1]
        for item in items_sorted[1:]:
            base_d = dists[item, L - 1, tup[L - 1]]
            order_c = np.argsort(dists[item, L - 1])
            placed = False
            for c in order_c:
                cand = prefix + (int(c),)
                if cand not in used:
                    used.add(cand)
                    reassigned[item, L - 1] = int(c)
                    delta_dists.append(float(dists[item, L - 1, c] - base_d))
                    moved += 1
                    placed = True
                    break
            if not placed:
                # Fallback when all K slots under prefix are full (e.g. Games 25.1% identical banner images):
                # search all K choices at level L-2 (ordered by distance), picking nearest free slot at L-1
                best_pair = None
                best_cost = float("inf")
                c2_order = np.argsort(dists[item, L - 2])
                c3_order = np.argsort(dists[item, L - 1])
                for c2 in c2_order:
                    p2 = tup[:-2] + (int(c2),)
                    for c3 in c3_order:
                        cand = p2 + (int(c3),)
                        if cand not in used:
                            cost = float(dists[item, L - 2, c2] + dists[item, L - 1, c3])
                            if cost < best_cost:
                                best_cost = cost
                                best_pair = cand
                            break
                    if best_pair is not None and float(dists[item, L - 2, c2]) >= best_cost:
                        break
                assert best_pair is not None, f"Failed to place item {item}"
                used.add(best_pair)
                reassigned[item] = np.array(best_pair, dtype=int)
                moved += 1
                moved_l2 += 1

    prefix_tok = (["<A_{}>", "<B_{}>", "<C_{}>", "<D_{}>"] if a.content == "image"
                  else ["<a_{}>", "<b_{}>", "<c_{}>", "<d_{}>"])
    index = {str(i): [prefix_tok[l].format(int(reassigned[i, l])) for l in range(L)] for i in range(N)}
    n_unique_after = len({"".join(v) for v in index.values()})
    assert n_unique_after == N, f"Collisions remain: {n_unique_after} != {N}"

    stats = {
        "items": N,
        "levels_rq": L,
        "sid_len": L,
        "collision_rate_before": (N - n_unique_before) / N,
        "items_moved": moved,
        "items_moved_l2_fallback": moved_l2,
        "mean_delta_dist": float(np.mean(delta_dists)) if delta_dists else 0.0,
        "unique_final": n_unique_after,
        "utilization_per_level": [int(len(np.unique(reassigned[:, l]))) for l in range(L)],
        "all_unique": True,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.output_file)), exist_ok=True)
    with open(a.output_file, "w") as f:
        json.dump(index, f, indent=4)
    print(json.dumps(stats))
    if a.stats_file:
        with open(a.stats_file, "w") as f:
            json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
