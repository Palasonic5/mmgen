"""Round 27 (Audit P2 + Zero-Training AMU-MFD + Restrict Benchmark) on frozen MD-MFD checkpoints.

Evaluates frozen MD-MFD checkpoints (/scratch/yw8866/mmgen_runs/mfd/<D>/r25_sel__ema999hr/seed<S>):
  Part A: Modality-missing robustness on TEST (drop image codes or text codes on 0/25/50/75/100% of history items).
  Part B: Zero-training Adaptive Modality-Utility MFD (AMU-MFD): sweeps static asymmetric (w_t, w_v) and
          per-(user, s) entropy-calibrated adaptive weights on VALIDATION, selects best on val HR@10,
          evaluates ONCE on TEST with paired bootstrap 95% CI vs fixed (0.5, 0.5).
  Part C: Level-restricted (restrict=True) vs full-vocab (restrict=False) accuracy & batch-1/batch-64 latency.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import T5Tokenizer

from mfd_data import BRANCH_TOKENS, Catalog, view_maps
from mfd_eval import excl_cumsum, load_mfd_model, load_split
from mfd_mv_infer import BIG, encode, metrics
from r23_p1aopt import P1aOpt
from utils import parse_dataset_args, parse_global_args, parse_test_args


def build_args(data_path, dataset, index_file):
    p = argparse.ArgumentParser()
    p = parse_global_args(p)
    p = parse_dataset_args(p)
    p = parse_test_args(p)
    a, _ = p.parse_known_args([
        "--data_path", data_path, "--dataset", dataset,
        "--index_file", index_file, "--image_index_file", index_file,
        "--max_his_len", "20", "--test_batch_size", "256",
        "--tasks", "seqrec_mv", "--prompt_num", "4",
    ])
    return a


@torch.no_grad()
def eval_modality_missing(model, tokenizer, cat, ds, T, I, K, bs=256):
    """Evaluate frozen MD-MFD under per-item image-missing and text-missing histories."""
    popt = P1aOpt(model, cat, T, I)
    vmap = view_maps(ds.indices)
    inter = ds.inter_data
    sid2item = ds.sid2item

    results = {}
    for drop_mod in ("image", "text"):
        # If image is dropped -> keep text view; if text is dropped -> keep image view
        fallback_view = "text" if drop_mod == "image" else "image"
        results[drop_mod] = {}
        for p in (0.0, 0.25, 0.5, 0.75, 1.0):
            if drop_mod == "text" and p == 0.0:
                results[drop_mod]["0.0"] = results["image"]["0.0"]
                continue
            rng = np.random.default_rng(12345)
            all_ranks = []
            for s0 in range(0, len(inter), bs):
                chunk = inter[s0:s0 + bs]
                texts, tgts = [], []
                for row in chunk:
                    hist = row["inters"]
                    tgt = sid2item[row["item"]]
                    if p <= 0.0:
                        s_in = "".join(vmap["full"][h] for h in hist)
                    elif p >= 1.0:
                        s_in = "".join(vmap[fallback_view][h] for h in hist)
                    else:
                        s_in = "".join(vmap[fallback_view][h] if rng.random() < p else vmap["full"][h] for h in hist)
                    texts.append(s_in)
                    tgts.append(tgt)
                inp = tokenizer(texts, return_tensors="pt", padding="longest",
                                max_length=tokenizer.model_max_length, truncation=True, return_attention_mask=True)
                ids, mask = inp["input_ids"].cuda(), inp["attention_mask"].cuda()
                tgt_t = torch.tensor(tgts, device="cuda")
                user, item, score = popt.infer(ids, mask, K)
                B = len(tgt_t)
                hit = item == tgt_t[user]
                ts = torch.full((B,), float("-inf"), device="cuda")
                ts[user[hit]] = score[hit]
                better = (score > ts[user]) | ((score == ts[user]) & (item < tgt_t[user]))
                r = torch.bincount(user[better], minlength=B)
                fin = torch.isfinite(ts)
                all_ranks.append(torch.where(fin, r, torch.full_like(r, BIG)).cpu())
            R = torch.cat(all_ranks)
            results[drop_mod][str(p)] = metrics(R)
            print(f"  [mod-miss] drop={drop_mod:5s} p={p:.2f} -> H@10={results[drop_mod][str(p)]['hr10']:.4f} N@10={results[drop_mod][str(p)]['ndcg10']:.4f}", flush=True)
    return results


@torch.no_grad()
def extract_branch_components(popt: P1aOpt, ds, coll, K=50, bs=256, restrict=False):
    """Run P1aOpt once per split and return per-candidate (user_global, item, fv, st, sv, Ht, Hv, targets)."""
    cat = popt.cat
    lv_t, lv_i = cat.levels["t"], cat.levels["i"]
    ct, ci = cat.tok[lv_t[1]], cat.tok[lv_i[1]]

    all_fv, all_st, all_sv, all_ht, all_hv, all_u, all_it, all_tgt = [], [], [], [], [], [], [], []
    u_offset = 0
    for s0 in range(0, len(ds), bs):
        batch = [ds[j] for j in range(s0, min(s0 + bs, len(ds)))]
        inp = coll(batch)
        ids, mask = inp["input_ids"].cuda(), inp["attention_mask"].cuda()
        tgt = torch.tensor([b["labels"] for b in batch], device="cuda")
        B = ids.shape[0]
        dev = ids.device

        enc, m = encode(popt.model, ids, mask)
        cx = popt._crosskv(enc, m)
        rows0 = torch.arange(B, device=dev)
        h0, K0, V0 = popt._depth(torch.full((B, 1), popt.start, device=dev, dtype=torch.long), 0, [], rows0, cx)
        K0, V0 = [k[:, 0] for k in K0], [v[:, 0] for v in V0]
        lpf = popt._out(h0[:, 0], [cat.tok[0]], restrict)[0]
        fsel = lpf.topk(min(K, lpf.shape[1]), dim=-1).indices
        K_eff = fsel.shape[1]
        fflat = fsel.reshape(-1)
        BK = B * K_eff
        rows = torch.arange(B, device=dev).repeat_interleave(K_eff)
        ftok = cat.tok[0][fflat]
        slot2 = torch.arange(BK, device=dev).repeat_interleave(2)
        br = torch.tensor([popt.T, popt.I], device=dev).repeat(BK)
        h12, K12, V12 = popt._depth(torch.stack([ftok[slot2], br], 1), 1, [(K0, V0, rows[slot2])], rows[slot2], cx)
        K1, V1 = [k[0::2, 0] for k in K12], [v[0::2, 0] for v in V12]
        K2, V2 = [k[:, 1] for k in K12], [v[:, 1] for v in V12]
        h2 = h12[:, 1]
        lp_t0 = popt._out(h2[0::2], [cat.tok[lv_t[0]]], restrict)[0]    # (BK, Nt0)
        lp_i0 = popt._out(h2[1::2], [cat.tok[lv_i[0]]], restrict)[0]    # (BK, Ni0)

        # Conditional entropy of first branch code given (user, f)
        pt0 = lp_t0.exp()
        pi0 = lp_i0.exp()
        ht_slot = -(pt0 * lp_t0.clamp(min=-30)).sum(-1)                 # (BK,)
        hv_slot = -(pi0 * lp_i0.clamp(min=-30)).sum(-1)                 # (BK,)

        parts, meta = [], {}
        for b_i, (name, lv) in enumerate((("t", lv_t), ("i", lv_i))):
            P = cat.pref[(name, 1)]
            cnt = P["cnt"][fflat]
            slot = torch.arange(BK, device=dev).repeat_interleave(cnt)
            stt = excl_cumsum(cnt)
            local = torch.arange(len(slot), device=dev) - stt[slot]
            codes = P["code"][P["ptr"][fflat[slot]] + local]
            meta[name] = stt
            parts.append((slot, cat.tok[lv[0]][codes[:, 0]], slot * 2 + b_i))
        n_t = len(parts[0][0])
        slot3 = torch.cat([x[0] for x in parts])
        tok3 = torch.cat([x[1] for x in parts])
        par3 = torch.cat([x[2] for x in parts])
        order = torch.argsort(rows[slot3], stable=True)
        n3 = len(order)
        is_t = order < n_t
        dest = torch.where(is_t, order, order - n_t)
        out_t = torch.empty(n_t, len(ct), device=dev)
        out_i = torch.empty(n3 - n_t, len(ci), device=dev)
        for c0 in range(0, n3, popt.chunk):
            o = order[c0:c0 + popt.chunk]
            so = slot3[o]
            h3, _, _ = popt._depth(tok3[o][:, None], 3, [(K0, V0, rows[so]), (K1, V1, so), (K2, V2, par3[o])], rows[so], cx)
            tm, d = is_t[c0:c0 + popt.chunk], dest[c0:c0 + popt.chunk]
            if restrict:
                out_t[d[tm]] = popt._out(h3[tm, 0], [ct], True)[0]
                out_i[d[~tm]] = popt._out(h3[~tm, 0], [ci], True)[0]
            else:
                a_t, a_i = popt._out(h3[:, 0], [ct, ci], False)
                out_t[d[tm]] = a_t[tm]
                out_i[d[~tm]] = a_i[~tm]

        cnt_c = cat.f_item_cnt[fflat]
        slot_c = torch.arange(BK, device=dev).repeat_interleave(cnt_c)
        local_c = torch.arange(len(slot_c), device=dev) - excl_cumsum(cnt_c)[slot_c]
        item = cat.items_by_f[cat.f_item_ptr[fflat[slot_c]] + local_c]
        c = cat.code[item]
        st = lp_t0[slot_c, c[:, lv_t[0]]] + out_t[meta["t"][slot_c] + cat.pref[("t", 1)]["item_local"][item], c[:, lv_t[1]]]
        sv = lp_i0[slot_c, c[:, lv_i[0]]] + out_i[meta["i"][slot_c] + cat.pref[("i", 1)]["item_local"][item], c[:, lv_i[1]]]
        user = slot_c // K_eff
        frank = slot_c % K_eff
        fv = lpf.gather(1, fsel).reshape(-1)[user * K_eff + frank]

        all_u.append((user + u_offset).cpu())
        all_it.append(item.cpu())
        all_fv.append(fv.cpu())
        all_st.append(st.cpu())
        all_sv.append(sv.cpu())
        all_ht.append(ht_slot[slot_c].cpu())
        all_hv.append(hv_slot[slot_c].cpu())
        all_tgt.append(tgt.cpu())
        u_offset += B

    return dict(
        u=torch.cat(all_u), item=torch.cat(all_it),
        fv=torch.cat(all_fv), st=torch.cat(all_st), sv=torch.cat(all_sv),
        ht=torch.cat(all_ht), hv=torch.cat(all_hv), tgt=torch.cat(all_tgt),
    )


def ranks_from_scores(pack, score_fn):
    u, item, tgt = pack["u"].cuda(), pack["item"].cuda(), pack["tgt"].cuda()
    score = score_fn(pack["fv"].cuda(), pack["st"].cuda(), pack["sv"].cuda(), pack["ht"].cuda(), pack["hv"].cuda())
    B = len(tgt)
    hit = item == tgt[u]
    ts = torch.full((B,), float("-inf"), device="cuda")
    ts[u[hit]] = score[hit]
    better = (score > ts[u]) | ((score == ts[u]) & (item < tgt[u]))
    r = torch.bincount(u[better], minlength=B)
    fin = torch.isfinite(ts)
    return torch.where(fin, r, torch.full_like(r, BIG)).cpu()


def paired_boot(r_new, r_base, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a = (r_new.numpy() < 10).astype(np.float64)
    b = (r_base.numpy() < 10).astype(np.float64)
    diff = a - b
    N = len(diff)
    idx = rng.integers(0, N, size=(n_boot, N))
    means = diff[idx].mean(axis=1)
    return dict(mean=float(diff.mean()), ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))])


@torch.no_grad()
def bench_latency(model, cat, ds, coll, T, I, K=50, restrict=False, bs=64, n_batches=10):
    popt = P1aOpt(model, cat, T, I)
    batches = []
    for b in range(n_batches + 2):
        s0 = (b * bs) % max(1, len(ds) - bs)
        batch = [ds[j] for j in range(s0, min(s0 + bs, len(ds)))]
        inp = coll(batch)
        batches.append((inp["input_ids"].cuda(), inp["attention_mask"].cuda()))
    # warmup
    for ids, mask in batches[:2]:
        popt.infer(ids, mask, K, restrict=restrict)
    torch.cuda.synchronize()
    t0 = time.time()
    n_u = 0
    for ids, mask in batches[2:]:
        popt.infer(ids, mask, K, restrict=restrict)
        n_u += ids.shape[0]
    torch.cuda.synchronize()
    dt = time.time() - t0
    return dict(ms_per_user=1000.0 * dt / n_u, users=n_u, bs=bs, restrict=restrict)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--ckpt_root", default="/scratch/yw8866/mmgen_runs/mfd")
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    idx_file = ".index_md122_a05_ep500_reassign.json"
    ckpt = os.path.join(args.ckpt_root, args.dataset, "r25_sel__ema999hr", f"seed{args.seed}")
    print(f"=== Loading frozen MD-MFD: {ckpt} ===", flush=True)
    tok = T5Tokenizer.from_pretrained(ckpt)
    model = load_mfd_model(ckpt).cuda().eval()
    a = build_args(args.data_path, args.dataset, idx_file)
    cat = Catalog(a, tok, "cuda")
    T, I = tok.convert_tokens_to_ids(list(BRANCH_TOKENS))
    ds_val, coll_val = load_split(a, "valid", tok)
    ds_test, coll_test = load_split(a, "test", tok)

    # Part A: Modality-missing robustness on test
    print("=== Part A: Modality-Missing Robustness (TEST) ===", flush=True)
    mod_miss = eval_modality_missing(model, tok, cat, ds_test, T, I, K=50)

    # Part B: AMU-MFD (select on valid, evaluate once on test)
    print("=== Part B: AMU-MFD Adaptive Branch Calibration ===", flush=True)
    popt = P1aOpt(model, cat, T, I)
    val_pack = extract_branch_components(popt, ds_val, coll_val, K=50, restrict=False)
    test_pack = extract_branch_components(popt, ds_test, coll_test, K=50, restrict=False)

    grid = []
    # Static asymmetric weights
    for wt in (0.5, 0.6, 0.7, 0.4, 0.3):
        wv = round(1.0 - wt, 2)
        grid.append((f"static_{wt:.1f}_{wv:.1f}", lambda fv, st, sv, ht, hv, wt=wt, wv=wv: fv + wt * st + wv * sv))
    # Entropy-calibrated adaptive weights (gamma > 0 trusts lower-entropy branch more per user & s)
    for gamma in (0.25, 0.5, 1.0, 2.0):
        def make_fn(g):
            def fn(fv, st, sv, ht, hv):
                w = torch.softmax(torch.stack([-g * ht, -g * hv], dim=-1), dim=-1)
                return fv + w[:, 0] * st + w[:, 1] * sv
            return fn
        grid.append((f"amu_ent_g{gamma}", make_fn(gamma)))
    # Scaled branch total weight alpha * (0.5*st + 0.5*sv)
    for alpha in (0.8, 1.2):
        grid.append((f"scale_{alpha}", lambda fv, st, sv, ht, hv, al=alpha: fv + al * (0.5 * st + 0.5 * sv)))

    val_grid = {}
    best_name, best_m = None, None
    for name, fn in grid:
        m = metrics(ranks_from_scores(val_pack, fn))
        val_grid[name] = m
        if best_name is None or (m["hr10"], m["ndcg10"]) > (best_m["hr10"], best_m["ndcg10"]):
            best_name, best_m = name, m
        print(f"  [valid] {name:18s} H@10={m['hr10']:.4f} N@10={m['ndcg10']:.4f}", flush=True)

    r_base_test = ranks_from_scores(test_pack, dict(grid)["static_0.5_0.5"])
    r_best_test = ranks_from_scores(test_pack, dict(grid)[best_name])
    amu_test = dict(
        selected_on_valid=best_name,
        base_test=metrics(r_base_test),
        selected_test=metrics(r_best_test),
        paired_hr10_diff=paired_boot(r_best_test, r_base_test),
    )
    print(f"  [TEST] selected={best_name}: H@10 {amu_test['base_test']['hr10']:.4f} -> {amu_test['selected_test']['hr10']:.4f} "
          f"(diff={amu_test['paired_hr10_diff']['mean']:+.4f}, CI={amu_test['paired_hr10_diff']['ci95']})", flush=True)

    # Part C: Restrict=True vs Restrict=False on frozen checkpoint + Latency
    print("=== Part C: Level-Restricted Output Projection Diagnostic ===", flush=True)
    test_pack_r = extract_branch_components(popt, ds_test, coll_test, K=50, restrict=True)
    r_restr = ranks_from_scores(test_pack_r, dict(grid)["static_0.5_0.5"])
    lat = dict(
        bs1_full=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=False, bs=1, n_batches=50),
        bs1_restr=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=True, bs=1, n_batches=50),
        bs64_full=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=False, bs=64, n_batches=10),
        bs64_restr=bench_latency(model, cat, ds_test, coll_test, T, I, K=50, restrict=True, bs=64, n_batches=10),
    )
    restrict_diag = dict(
        full_test=metrics(r_base_test),
        restrict_test=metrics(r_restr),
        paired_hr10_diff=paired_boot(r_restr, r_base_test),
        latency=lat,
    )
    print(f"  [restrict=True on frozen full-vocab ckpt] H@10={restrict_diag['restrict_test']['hr10']:.4f} | "
          f"bs1: {lat['bs1_full']['ms_per_user']:.2f} -> {lat['bs1_restr']['ms_per_user']:.2f} ms/u | "
          f"bs64: {lat['bs64_full']['ms_per_user']:.3f} -> {lat['bs64_restr']['ms_per_user']:.3f} ms/u", flush=True)

    out = dict(dataset=args.dataset, seed=args.seed, ckpt=ckpt,
               modality_missing=mod_miss, amu_valid_grid=val_grid, amu_test=amu_test,
               restrict_diag=restrict_diag)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    json.dump(out, open(args.out_json, "w"), indent=2)
    print(f"[DONE] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
