"""Round 26 T1 (docs/MFD_REPORT.md §26): SynGR (target domain only) planning + report (CPU).

  usage: syngr_report.py plan|report <seeds, + separated> <run = SETTING+TFV, e.g. code447 | paper447>
  plan   <seeds>  -> geo/r26_syngr_<run>_plan.json: per (dataset, seed) which evaluations are still missing
                     (own rule = the run dir: valid + test; every snapshot snaps/ep<EEE>: valid; our rule = best merged validation HR@10
                     over the snapshots, ties -> earliest: test, only once every snapshot's validation is in).
  report <seeds>  -> geo/r26_syngr_<run>.json + a printed table: valid / test HR@1/5/10, NDCG@5/10 for both rules, curves, paired differences
                     vs MD-MFD (F) and MQL4GRec (C), per dataset and pooled (stratified bootstrap, r22_e10_report.strat_boot; over seeds:
                     per-user difference averaged first), and the T2 gate (pooled validation HR@10, our rule, seed 42: SynGR - F >= 0.001).
Our rule uses a coarse schedule (user, 2026-12-21): every 4th epoch from epoch 40, same for every dataset and run; SynGR's own rule (lowest
validation loss) is the primary number, our rule a cross-check.
Ranks come from the saved beam outputs merged with the MQL4GRec rule (r24_baselines.ranks, checked against the results file).
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r22_e10_report as E  # noqa: E402
import r24_baselines as RB  # noqa: E402
import r25_main as RM  # noqa: E402

R, DS = E.R, ("Arts", "Instruments", "Games")
RB.TASKS["syngr"] = (("seqrec", ".index_lemb_syngr.json"), ("seqimage", ".index_vitemb_syngr.json"))
K = RM.K
FN = RM.FN


RUN = "code447"                                            # <SETTING><TFV> (sbatch/syngr/syngr_run.sh), set from argv


def rd(D, S):
    return f"{R}/syngr/{D}/{RUN}/seed{S}"


def merged(d, sp):
    return os.path.exists(f"{d}/eval/{sp}/results_ensemble_20.json")


def hr10(d, sp):
    j = json.load(open(f"{d}/eval/{sp}/results_ensemble_20.json"))
    return j.get("mean_results", j)["hit@10"]


SNAP_START, SNAP_STEP = 40, 4


def snaps(D, S):
    """snapshots on the coarse schedule only"""
    out = {}
    for p in sorted(glob.glob(f"{rd(D, S)}/snaps/ep*/seed{S}")):
        e = int(re.search(r"ep(\d+)", p).group(1))
        if e >= SNAP_START and (e - SNAP_START) % SNAP_STEP == 0:
            out[e] = p
    return out


def trained(D, S):
    return os.path.exists(f"{rd(D, S)}/model.safetensors") and os.path.exists(f"{rd(D, S)}/trainer_state.json")


def best_snapshot(D, S):
    sn = snaps(D, S)
    if not sn or not all(merged(p, "valid") for p in sn.values()):
        return None, sn
    v = {e: hr10(p, "valid") for e, p in sn.items()}
    b = max(sorted(v), key=lambda e: (v[e], -e))           # highest HR@10, earliest on ties
    return b, sn


def own_epoch(D, S):
    st = json.load(open(f"{rd(D, S)}/trainer_state.json"))
    bc = st.get("best_model_checkpoint") or ""
    m = re.search(r"checkpoint-(\d+)", bc)
    step = int(m.group(1)) if m else None
    ep = next((h["epoch"] for h in st["log_history"] if "eval_loss" in h and h.get("step") == step), None)
    evals = [h for h in st["log_history"] if "eval_loss" in h]
    return {"best_step": step, "best_epoch": ep, "best_eval_loss": st.get("best_metric"), "epochs_run": evals[-1]["epoch"] if evals else None,
            "steps": st.get("global_step"), "eval_loss_curve": [(h["epoch"], h["eval_loss"]) for h in evals]}


def plan(seeds):
    out = {}
    for S in seeds:
        for D in DS:
            p = {"trained": trained(D, S), "todo": []}
            if p["trained"]:
                miss = [sp for sp in ("valid", "test") if not merged(rd(D, S), sp)]
                if miss:
                    p["todo"].append([D, S, f"{R}/syngr/{D}/{RUN}", "+".join(miss)])
                b, sn = best_snapshot(D, S)
                for e, d in sn.items():
                    if not merged(d, "valid"):
                        p["todo"].append([D, S, os.path.dirname(d), "valid"])
                if b is not None:
                    p["best_epoch_hr"] = b
                    if not merged(sn[b], "test"):
                        p["todo"].append([D, S, os.path.dirname(sn[b]), "test"])
                p["snapshots"] = sorted(sn)
            out[f"{D}:{S}"] = p
    json.dump(out, open(f"{R}/geo/r26_syngr_{RUN}_plan.json", "w"), indent=1)
    print(json.dumps({k: {"trained": v["trained"], "todo": len(v["todo"]), "best_epoch_hr": v.get("best_epoch_hr")} for k, v in out.items()}))
    return out


def rule_dir(D, S, rule):
    if rule == "own":
        return rd(D, S)
    b, sn = best_snapshot(D, S)
    return sn[b] if b is not None else None


def ranks(D, S, rule, sp):
    d = rule_dir(D, S, rule)
    if d is None or not merged(d, sp):
        return None
    return RB.ranks(D, "syngr", d, sp)


def mets(r):
    return {k: float(FN[k](r).mean()) for k, _, _ in K}


def report(seeds):
    rng = np.random.default_rng(0)
    res = {"run": RUN, "seeds": seeds, "per_run": {}, "contrasts": {}, "means": {}}
    for S in seeds:
        for D in DS:
            if not trained(D, S):
                continue
            x = {"own": own_epoch(D, S)}
            b, sn = best_snapshot(D, S)
            x["hr_rule"] = {"best_epoch": b, "valid_hr10_curve": {e: hr10(p, "valid") for e, p in sn.items() if merged(p, "valid")}}
            for rule in ("own", "hr"):
                for sp in ("valid", "test"):
                    r = ranks(D, S, rule, sp)
                    x[f"{rule}_{sp}"] = mets(r) if r is not None else None
            x["F_s%d" % S] = {sp: (mets(RM.ranks("F", D, S, sp)) if RM.ranks("F", D, S, sp) is not None else None) for sp in ("valid", "test")}
            res["per_run"][f"{D}:{S}"] = x
    # 3-seed means (where all seeds are in)
    for rule in ("own", "hr"):
        for sp in ("valid", "test"):
            for D in DS:
                v = [res["per_run"].get(f"{D}:{S}", {}).get(f"{rule}_{sp}") for S in seeds]
                if all(v):
                    res["means"][f"{rule}_{sp}_{D}"] = {k: RM.ms([z[k] for z in v]) for k, _, _ in K}
    # paired contrasts: SynGR(rule) vs F / C, per seed and over the seeds present for all datasets
    for rule in ("own", "hr"):
        for other in ("F", "C"):
            for sp in ("valid", "test"):
                key = f"SynGR[{rule}] - {other} ({sp})"
                y = {}
                for k in ("hr10", "ndcg10", "hr5", "ndcg5", "hr1"):
                    full, per_seed = {}, {}
                    for S in seeds:
                        d = {}
                        for D in DS:
                            a, b_ = ranks(D, S, rule, sp), RM.ranks(other, D, S, sp)
                            if a is not None and b_ is not None:
                                d[D] = FN[k](a) - FN[k](b_)
                        if d:
                            per_seed[str(S)] = {"pooled_over": sorted(d), "pooled": E.strat_boot(d, rng),
                                                "per_dataset": {D: E.strat_boot({D: v}, rng) for D, v in d.items()}}
                        if len(d) == len(DS):
                            full[S] = d
                    z = {"per_seed": per_seed}
                    if len(full) > 1:
                        avg = {D: np.mean([full[S][D] for S in full], 0) for D in DS}
                        z["over_seeds"] = {"seeds": sorted(full), "pooled": E.strat_boot(avg, rng),
                                           "per_dataset": {D: E.strat_boot({D: avg[D]}, rng) for D in DS}}
                    y[k] = z
                res["contrasts"][key] = y
    g = res["contrasts"].get("SynGR[hr] - F (valid)", {}).get("hr10", {}).get("per_seed", {}).get("42")
    res["t2_gate"] = None if not g or len(g["pooled_over"]) < 3 else {"diff": g["pooled"]["diff"], "ci95": g["pooled"]["ci95"],
                                                                      "fires": g["pooled"]["diff"] >= 0.001}
    json.dump(res, open(f"{R}/geo/r26_syngr_{RUN}.json", "w"), indent=1, default=float)
    # printed summary
    for S in seeds:
        for D in DS:
            x = res["per_run"].get(f"{D}:{S}")
            if not x:
                continue
            f = lambda m: "—" if m is None else " / ".join(f"{m[k]:.4f}" for k in ("hr1", "hr5", "hr10", "ndcg5", "ndcg10"))
            print(f"{D} s{S} own (ep {x['own']['best_epoch']} of {x['own']['epochs_run']}): valid {f(x['own_valid'])} | test {f(x['own_test'])}")
            print(f"{D} s{S} hr  (ep {x['hr_rule']['best_epoch']}): valid {f(x['hr_valid'])} | test {f(x['hr_test'])}")
            print(f"{D} s{S} F: valid {f(x['F_s%d' % S]['valid'])} | test {f(x['F_s%d' % S]['test'])}")
    for key, y in res["contrasts"].items():
        for k in ("hr10", "ndcg10"):
            for S, z in y[k]["per_seed"].items():
                print(f"{key} {k} s{S}: pooled({'+'.join(z['pooled_over'])}) {E.fmt(z['pooled'])}; "
                      + "; ".join(f"{D} {E.fmt(c)}" for D, c in z["per_dataset"].items()))
            if "over_seeds" in y[k]:
                z = y[k]["over_seeds"]
                print(f"{key} {k} seeds {z['seeds']}: pooled {E.fmt(z['pooled'])}; " + "; ".join(f"{D} {E.fmt(c)}" for D, c in z["per_dataset"].items()))
    print("T2 gate:", res["t2_gate"])


if __name__ == "__main__":
    mode, seeds = sys.argv[1], [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "42").split("+")]
    RUN = sys.argv[3] if len(sys.argv) > 3 else RUN
    (plan if mode == "plan" else report)(seeds)
