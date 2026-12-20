"""§25.10.1 tokenizer diagnostics (container, GPU or CPU): E-attn next to E-raw, E-norm, TIGER-text, TIGER-image and MD v1 1+2+2.
Per dataset and tokenizer:
  utilization   distinct codes used per level (of 256), from the index file (TIGER-style: the 3 RQ levels, the appended
                collision index reported separately as max_group; MD: f, t1, t2, i1, i2)
  collision     share of items whose code tuple is shared before de-duplication (TIGER-style: (N - unique 3-tuples) / N, = MACRec's
                definition; MD v1: full-SID collision of the final-epoch codes before distance reassignment, reassign_md122_a05_ep500_reassign.json)
  recon cosine  mean cosine(reconstruction, input) over the catalog, per modality (E variants: the text / image blocks of the
                decoder output vs the input blocks; cosine is per-vector scale-invariant, so E-norm's rescaled-unit input and MD's
                prepared input are comparable with the raw features); TIGER-text: text only, TIGER-image: image only; MD v1: from
                md/<D>/tok/a05_122/diagnostics_md122_a05_ep500_reassign.json (same definition, final.pth = the v1 checkpoint)
  AMI           adjusted mutual information of the first-level code with TIGER-text's and TIGER-image's first-level codes
-> mmgen_runs/e_attn/diagnostics.json + printed table. Usage: EATTN_CI=<cross_index dir> python eattn_diag.py Arts Instruments Games"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_mutual_info_score as ami

sys.path.insert(0, os.environ.get("EATTN_CI", _MMGEN_ROOT + "/mmgen/macrec/cross_index"))
from models.rqvae import RQVAE  # noqa: E402
from main_eattn import build  # noqa: E402

R = _MMGEN_ROOT + "/mmgen_runs"
DATA = f"{R}/data"
dev = "cuda" if torch.cuda.is_available() else "cpu"
TOKS = {  # name: (index tag, checkpoint or None, input file suffix or None, kind)
    "E-attn": ("feattn_tiger", "e_attn/{D}/tok/best_collision_model.pth", "emb-fused-raw", "eattn"),
    "E-raw": ("fraw_tiger", "baselines/{D}/tok/tiger_fraw/best_collision_model.pth", "emb-fused-raw", "concat"),
    "E-norm": ("fnormj_tiger", "baselines/{D}/tok/tiger_fnormj/best_collision_model.pth", "emb-fused-normj", "concat"),
    "TIGER-text": ("lemb_tiger", "baselines/{D}/tok/tiger_text/best_collision_model.pth", "emb-llama-td", "text"),
    "TIGER-image": ("vitemb_tiger", "baselines/{D}/tok/tiger_image/best_collision_model.pth", "emb-ViT-L-14", "image"),
    "MD v1 1+2+2": ("md122_a05_ep500_reassign", None, None, "md"),
}


def load_index(D, tag):
    idx = json.load(open(f"{DATA}/{D}/{D}.index_{tag}.json"))
    return [idx[str(i)] for i in range(len(idx))]


@torch.no_grad()
def recon(D, name, ckpt, suf, kind):
    ck = torch.load(f"{R}/" + ckpt.format(D=D), map_location="cpu", weights_only=False)
    a = ck["args"]
    x = torch.from_numpy(np.load(f"{DATA}/{D}/{D}.{suf}.npy").astype(np.float32))
    if kind == "eattn":
        m = build(a, x.shape[1])
    else:
        m = RQVAE(in_dim=x.shape[1], num_emb_list=a.num_emb_list, e_dim=a.e_dim, layers=a.layers, dropout_prob=a.dropout_prob, bn=a.bn,
                  loss_type=a.loss_type, quant_loss_weight=a.quant_loss_weight, kmeans_init=a.kmeans_init, kmeans_iters=a.kmeans_iters,
                  sk_epsilons=a.sk_epsilons, sk_iters=a.sk_iters)
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    out = torch.cat([m(x[s:s + 4096].to(dev), use_sk=False)[0].cpu() for s in range(0, len(x), 4096)])
    cos = lambda o, t: float(F.cosine_similarity(o, t, dim=-1).mean())
    if kind in ("eattn", "concat"):
        td = np.load(f"{DATA}/{D}/{D}.emb-llama-td.npy", mmap_mode="r").shape[1]
        return {"text": cos(out[:, :td], x[:, :td]), "image": cos(out[:, td:], x[:, td:]), "epoch": ck.get("epoch")}
    return {kind: cos(out, x), "epoch": ck.get("epoch")}


def main(datasets):
    res = {}
    for D in datasets:
        res[D] = {}
        A0 = [s[0] for s in load_index(D, "lemb_tiger")]
        B0 = [s[0] for s in load_index(D, "vitemb_tiger")]
        md_diag = json.load(open(f"{R}/md/{D}/tok/a05_122/diagnostics_md122_a05_ep500_reassign.json"))
        md_re = json.load(open(f"{R}/md/{D}/tok/a05_122/reassign_md122_a05_ep500_reassign.json"))   # collision BEFORE reassignment
        for name, (tag, ckpt, suf, kind) in TOKS.items():
            f = f"{DATA}/{D}/{D}.index_{tag}.json"
            if not os.path.exists(f):
                res[D][name] = {"missing": f}
                continue
            sids = load_index(D, tag)
            N = len(sids)
            if kind == "md":
                L = len(sids[0])
                util = [len({s[l] for s in sids}) for l in range(L)]
                r = {"utilization": util, "levels": ["f", "t1", "t2", "i1", "i2"][:L],
                     "collision_before_dedup": md_re["collision_before"], "recon_cos": {"text": md_diag["recon"]["md_text"],
                     "image": md_diag["recon"]["md_image"]}, "md_ckpt": md_diag.get("ckpt")}
            else:
                L = len(sids[0]) - 1                        # last token = TIGER's appended collision index
                util = [len({s[l] for s in sids}) for l in range(L)]
                tup = {tuple(s[:L]) for s in sids}
                r = {"utilization": util, "levels": [f"l{l + 1}" for l in range(L)], "collision_before_dedup": (N - len(tup)) / N,
                     "max_group": len({s[L] for s in sids}), "recon_cos": recon(D, name, ckpt, suf, kind)}
            first = [s[0] for s in sids]
            r["ami_first_vs_tiger_text"] = float(ami(A0, first))
            r["ami_first_vs_tiger_image"] = float(ami(B0, first))
            r["items"] = N
            res[D][name] = r
    old = json.load(open(f"{R}/e_attn/diagnostics.json")) if os.path.exists(f"{R}/e_attn/diagnostics.json") else {}
    old.update(res)
    json.dump(old, open(f"{R}/e_attn/diagnostics.json", "w"), indent=1, default=str)
    for D in datasets:
        print(f"== {D}  (utilization per level of 256 | collision before de-dup | recon cos text / image | AMI first level vs TIGER-text / -image)")
        for name, r in res[D].items():
            if "missing" in r:
                print(f"  {name:13s} missing")
                continue
            rc = r["recon_cos"]
            print(f"  {name:13s} util {r['utilization']}  coll {r['collision_before_dedup']:.4f}  recon "
                  f"{rc.get('text', float('nan')):.4f} / {rc.get('image', float('nan')):.4f}  AMI {r['ami_first_vs_tiger_text']:.3f} / "
                  f"{r['ami_first_vs_tiger_image']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["Arts", "Instruments", "Games"])
