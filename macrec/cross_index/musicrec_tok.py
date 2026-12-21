"""Round 27 (§27): MusicRec-style tokenizer (content only), end to end for one dataset. Steps = the plug-in's, only the model differs:
  1. train   : main_mdrqvae.main() with models/musicrec_tok.MusicRecTok in place of MDRQVAE and MD-RQ-VAE a05's own settings (read from the
               locked v1 run_config.json: inputs, layers, lr, wd, batch, epochs, dead-code reset, seed); final epoch, no selection
  2. unique  : reassign_md.main() (full-SID distance reassignment) on the final epoch
  3. views   : text [s1 s2 a b], image [S1 S2 A B], each made unique with plugin_views.mql_reassign (shared codes never change)
  -> data/<D>/<D>.index_musicrec_{text,image}.json, <out>/views.json (hashes, collisions, code usage)
  --check_views: build the views of the locked MD-RQ-VAE 1+2+2 SIDs with step 3 and compare them with the plug-in files (must be equal).
Works on CPU (the .cuda() calls of the reused loop become no-ops)."""
import argparse
import collections
import functools
import json
import os
import sys

import numpy as np
import torch

import generate_indices_md as G
import main_mdrqvae as MT
import plugin_views as PV
import reassign_md as RA
from models.musicrec_tok import MusicRecTok

R = "/scratch/yw8866/mmgen_runs"
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.cuda.get_device_name = lambda *a: "cpu"
    RA.compute_codes = functools.partial(G.compute_codes, device="cpu")


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    m = MusicRecTok(c["text_dim"], c["image_dim"], n_shared=c["n_shared"], n_modal=c["n_modal"], codebook_size=c["codebook_size"], e_dim=c["e_dim"], layers=c["layers"])
    for rq in (m.shared_rq, m.text_rq, m.image_rq):
        for vq in rq.vq_layers:
            vq.initted = True
    m.load_state_dict(ck["state_dict"])
    return m.eval(), c, ck.get("epoch")


def build_views(model, c, codes):
    """-> {name: (codes of the view, unique)}, stats"""
    S, L = c["n_shared"], c["n_modal"]
    dist = PV.chain_distances(model, c, codes, S, L)
    out, st = {}, {}
    for name, ch, cols in (("text", "t", list(range(S + L))), ("image", "v", list(range(S)) + list(range(S + L, S + 2 * L)))):
        v = codes[:, cols]
        n = collections.Counter(map(tuple, v.tolist()))
        new, changes, passes = PV.mql_reassign(v, dist[ch][L - 1], dist[ch][L - 2])
        assert np.array_equal(new[:, :S], v[:, :S]), "a shared code changed"
        assert len(set(map(tuple, new.tolist()))) == len(new), f"{name}: not unique"
        out[name] = new
        st[name] = {"items_colliding": sum(x for x in n.values() if x > 1), "share_colliding": sum(x for x in n.values() if x > 1) / len(v),
                    "collision_rate": (len(v) - len(n)) / len(v), "max_group": max(n.values()), "items_reassigned": int((new != v).any(1).sum()),
                    "second_to_last_changed": sum(x["second_to_last_changed"] for x in changes), "passes": passes}
    return out, st


def tokens(view, prefixes):
    return {str(i): [prefixes[j].format(int(k)) for j, k in enumerate(r)] for i, r in enumerate(view.tolist())}


def usage(codes, names):
    o = {}
    for j, n in enumerate(names):
        p = np.bincount(codes[:, j], minlength=256) / len(codes)
        q = p[p > 0]
        o[n] = {"used": int((p > 0).sum()), "perplexity": float(np.exp(-(q * np.log(q)).sum()))}
    return o


def check_views(D):
    model, c, _ = G.load(f"{R}/md/sids/v1/{D}/1+2+2/tokenizer.pth")
    idx = json.load(open(f"{R}/md/sids/v1/{D}/1+2+2/index.json"))
    codes = np.array([[int(t.split("_")[1][:-1]) for t in idx[str(i)]] for i in range(len(idx))])
    v, _ = build_views(model, c, codes)
    for name, pre in (("text", PV.TEXT_P), ("image", PV.IMAGE_P)):
        same = tokens(v[name], pre) == json.load(open(f"{R}/data/{D}/{D}.index_plug122_{name}.json"))
        print("check_views", D, name, "identical to the plug-in file:", same)
        assert same


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--check_views", action="store_true")
    a = p.parse_args()
    D = a.dataset
    if a.check_views:
        return check_views(D)
    out = f"{R}/r27/{D}/tok"
    os.makedirs(out, exist_ok=True)
    v = json.load(open(f"{R}/md/sids/v1/{D}/1+2+2/run_config.json"))
    keep = ("codebook_size", "e_dim", "input_mode", "quant_loss_weight", "dead_code_reset", "dead_code_until", "lr", "weight_decay", "batch_size", "epochs", "eval_every", "seed")
    if not os.path.exists(f"{out}/final.pth"):
        MT.MDRQVAE = MusicRecTok
        sys.argv = ["main_mdrqvae.py", "--dataset", D, "--out_dir", out, "--n_shared", "2", "--n_modal", "2", "--info_nce_weight", "0", "--layers", *map(str, v["layers"]),
                    "--note", "MusicRec-style content-only (fusion argument unused)", *[x for k in keep for x in (f"--{k}", str(v[k]))]]
        MT.main()
    c = json.load(open(f"{out}/run_config.json"))
    assert all(c[k] == v[k] for k in keep) and c["layers"] == v["layers"]
    RA.load = load
    sys.argv = ["reassign_md.py", "--ckpt", f"{out}/final.pth", "--tag", "musicrec_full"]
    RA.main()
    model, c, epoch = load(f"{out}/final.pth")
    raw, _, _ = G.compute_codes(model, c, device="cpu")
    codes = np.load(f"{out}/codes_musicrec_full.npy")
    views, st = build_views(model, c, codes)
    raw_n = len(set(map(tuple, raw.tolist())))
    res = {"dataset": D, "epoch": epoch, "items": len(raw), "full_sid_collision": (len(raw) - raw_n) / len(raw),
           "usage": usage(raw, ["shared1", "shared2", "text1", "text2", "image1", "image2"]), "views": st, "files": {}}
    for name, cols in (("text", [0, 1, 2, 3]), ("image", [0, 1, 4, 5])):
        n = len(set(map(tuple, raw[:, cols].tolist())))
        st[name]["collision_rate_raw_codes"] = (len(raw) - n) / len(raw)           # before any reassignment
    for name, pre in (("text", PV.TEXT_P), ("image", PV.IMAGE_P)):
        fn = f"{D}.index_musicrec_{name}.json"
        json.dump(tokens(views[name], pre), open(f"{R}/data/{D}/{fn}", "w"), indent=1)
        res["files"][name] = {"file": fn, "sha256": PV.sha(f"{R}/data/{D}/{fn}")}
    last = json.loads(open(f"{out}/train_log.jsonl").read().strip().splitlines()[-1])
    res["last_epoch"] = {k: last[k] for k in ("epoch", "rec_t", "rec_i", "quant", "rec_cos_text", "rec_cos_image")}
    json.dump(res, open(f"{R}/r27/{D}/views.json", "w"), indent=1)
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
