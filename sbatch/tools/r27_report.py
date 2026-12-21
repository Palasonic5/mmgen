"""Round 27 (§27): MusicRec-style tokenizer in the plug-in setting vs plug-in (MD-RQ-VAE 1+2+2), MD-MFD, MQL4GRec; seed 42, merged lists (CPU).
-> geo/r27_report.json + printed tables. Missing evaluations are skipped (listed)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r25_main as RM  # noqa: E402

E, RB, R, DS = RM.E, RM.RB, RM.R, ("Arts", "Instruments", "Games")
for b in ("musicrec", "plug122"):
    RB.TASKS[b] = (("seqrec", f".index_{b}_text.json"), ("seqimage", f".index_{b}_image.json"))
ROWS = (("MusicRec-style", "musicrec"), ("plug-in (MD-RQ-VAE)", "plug122"), ("MD-MFD", "F"), ("MQL4GRec", "C"))


def rk(b, D, sp):
    if b in "FC":
        return RM.ranks(b, D, 42, sp)
    rd = f"{R}/baselines/{D}/{b}/seed42"
    return RB.ranks(D, b, rd, sp) if os.path.exists(f"{rd}/eval/{sp}/results_ensemble_20.json") else None


res = {"metrics": {}, "paired_test": {}, "missing": [], "tokenizer": {}}
K = {(n, D, sp): rk(b, D, sp) for n, b in ROWS for D in DS for sp in ("valid", "test")}
for n, _ in ROWS:
    line = f"{n:20s}"
    for D in DS:
        for sp in ("valid", "test"):
            r = K[(n, D, sp)]
            if r is None:
                res["missing"].append([n, D, sp])
            else:
                res["metrics"][f"{n}|{D}|{sp}"] = {k: float(RM.FN[k](r).mean()) for k, _, _ in RM.K}
        m = res["metrics"].get(f"{n}|{D}|test")
        line += f" | {D} " + (f"{m['hr10']:.4f} / {m['ndcg10']:.4f}" if m else "—")
    print(line)
for a in ("MusicRec-style", "plug-in (MD-RQ-VAE)"):
    for b in ("MD-MFD", "MQL4GRec") + (("plug-in (MD-RQ-VAE)",) if a == "MusicRec-style" else ()):
        for D in DS:
            x, y = K[(a, D, "test")], K[(b, D, "test")]
            if x is None or y is None:
                continue
            assert len(x) == len(y)
            z = {k: E.strat_boot({D: RM.FN[k](x) - RM.FN[k](y)}, np.random.default_rng(0)) for k in ("hr10", "ndcg10")}
            res["paired_test"][f"{a} - {b}|{D}"] = z
            print(f"{a} - {b}, {D}: HR@10 {E.fmt(z['hr10'])}, NDCG@10 {E.fmt(z['ndcg10'])}")
for D in DS:
    f = f"{R}/r27/{D}/views.json"
    if os.path.exists(f):
        v = json.load(open(f))
        res["tokenizer"][D] = v
        print(D, "full-SID collision", round(v["full_sid_collision"], 4), "| view collision", {n: round(x["collision_rate_raw_codes"], 4) for n, x in v["views"].items()},
              "| codes used", {n: x["used"] for n, x in v["usage"].items()})
print("missing:", res["missing"])
json.dump(res, open(f"{R}/geo/r27_report.json", "w"), indent=1)
