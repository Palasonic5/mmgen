"""Round 26b Step 2 (§26.6): evaluation planning + report for the SynGR paper-setting variants, one dataset (env VAR_D, default Instruments), seed 42 (CPU).
VAR_OWN=1: only the lowest-validation-loss rule (no snapshot evaluations are planned).
  syngr_var.py plan <run+run+...>    -> prints JSON {"untrained": [...], "todo": [[D, S, OUTROOT, splits], ...]}
                                    own rule = run dir (valid + test); every snapshot: valid; best validation HR@10 snapshot: test
  syngr_var.py report <run+run+...>  -> geo/r26_syngr_var.json + table: metrics (both checkpoint rules), epochs, paired differences vs paper447 / MQL4GRec / MD-MFD
Same definitions as syngr_report.py (functions imported from it)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import syngr_report as S  # noqa: E402

E, RM, D, SEED, BASE = S.E, S.RM, os.environ.get("VAR_D") or "Instruments", 42, "paper447"
OWN, SUF = os.environ.get("VAR_OWN") == "1", "" if D == "Instruments" else f"_{D}"


def plan(runs):
    out = {"untrained": [], "todo": []}
    for r in runs:
        S.RUN = r
        if not S.trained(D, SEED):
            out["untrained"].append(r)
            continue
        miss = [sp for sp in ("valid", "test") if not S.merged(S.rd(D, SEED), sp)]
        if miss:
            out["todo"].append([D, SEED, f"{S.R}/syngr/{D}/{r}", "+".join(miss)])
        if OWN:
            continue
        b, sn = S.best_snapshot(D, SEED)
        out["todo"] += [[D, SEED, os.path.dirname(p), "valid"] for p in sn.values() if not S.merged(p, "valid")]
        if b is not None and not S.merged(sn[b], "test"):
            out["todo"].append([D, SEED, os.path.dirname(sn[b]), "test"])
    print("PLAN " + json.dumps(out))


def report(runs):
    res, rk = {"dataset": D, "seed": SEED, "runs": {}, "paired_test": {}}, {}
    f = lambda m: "—" if m is None else f"{m['hr10']:.4f} / {m['ndcg10']:.4f}"
    for r in runs:
        S.RUN = r
        if not S.trained(D, SEED):
            print(r, "not trained")
            continue
        x = {"own": S.own_epoch(D, SEED), "hr_best_epoch": S.best_snapshot(D, SEED)[0]}
        for rule in ("own", "hr"):
            for sp in ("valid", "test"):
                k = S.ranks(D, SEED, rule, sp)
                x[f"{rule}_{sp}"] = None if k is None else S.mets(k)
                rk[(r, rule, sp)] = k
        res["runs"][r] = x
        print(f"{r}: early stop at epoch {x['own']['epochs_run']}, best loss epoch {x['own']['best_epoch']} ({x['own']['best_eval_loss']}), best HR@10 epoch {x['hr_best_epoch']}")
        for rule in ("hr", "own"):
            print(f"   {rule:3s} rule: valid {f(x[rule + '_valid'])} | test {f(x[rule + '_test'])}")
    ref = {n: {sp: RM.ranks(c, D, SEED, sp) for sp in ("valid", "test")} for n, c in (("MQL4GRec", "C"), ("MD-MFD", "F"))}
    for n, y in ref.items():
        res["runs"][n] = {sp: S.mets(k) for sp, k in y.items()}
        print(f"{n}: valid {f(res['runs'][n]['valid'])} | test {f(res['runs'][n]['test'])}")
    for rule in ("hr", "own"):
        for r in runs:
            a = rk.get((r, rule, "test"))
            for n, b in ([(BASE, rk.get((BASE, rule, "test")))] if r != BASE else []) + [(n, y["test"]) for n, y in ref.items()]:
                if a is None or b is None:
                    continue
                assert len(a) == len(b)
                z = {k: E.strat_boot({D: S.FN[k](a) - S.FN[k](b)}, np.random.default_rng(0)) for k in ("hr10", "ndcg10")}
                res["paired_test"][f"{rule}: {r} - {n}"] = z
                print(f"[{rule}] {r} - {n}: HR@10 {E.fmt(z['hr10'])}, NDCG@10 {E.fmt(z['ndcg10'])}")
    json.dump(res, open(f"{S.R}/geo/r26_syngr_var{SUF}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    {"plan": plan, "report": report}[sys.argv[1]](sys.argv[2].split("+"))
