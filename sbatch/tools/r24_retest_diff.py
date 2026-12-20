"""§24.8 config gate (docs/MFD_REPORT.md): each re-test run <VAR>_lr2e3 vs the SAME method's own command (VAR, lr 5e-4), dry run
vs dry run (both made by the gate with DRYDIR=geo/gate/r24_retest_dryrun, so round 21 / 22's own gate folders stay untouched).
Only the learning rate may differ (resolved args + training args), and it must be 2e-3; run paths and volatile fields as in
tools/r24_config_diff.py. Family: E* -> run_r22_train.sh (r22_* reference), else run_r21_train.sh (r21_*).
Writes runs.r24_<VAR>_lr2e3 into geo/gate/<D>/r21_config_diff.json or r22_config_diff.json (merged; other entries untouched),
which is what run_r21_train.sh / run_r22_train.sh check before training.
Usage: python r24_retest_diff.py <D> VAR [VAR ...]   (VAR without the suffix, e.g. A01 C033 E9k4)"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import sys

from r24_config_diff import LR, classify

RUNS = _MMGEN_ROOT + "/mmgen_runs"


def main():
    D, vars_ = sys.argv[1], sys.argv[2:]
    allok = True
    for V in vars_:
        fam = "r22" if V.startswith("E") else "r21"
        base = f"{RUNS}/geo/gate/r24_retest_dryrun/{D}/{fam}_{V}/dryrun.json"
        new = f"{RUNS}/geo/gate/r24_retest_dryrun/{D}/r24_{V}_lr2e3/dryrun.json"
        cls = classify(json.load(open(base)), json.load(open(new)), LR)
        lr = {k: v for k, v in cls["allowed"].items() if k in LR}
        lr_ok = set(lr) == LR and all(float(v[1]) == 2e-3 and float(v[0]) == 5e-4 for v in lr.values())
        ok = not cls["UNINTENDED"] and lr_ok
        allok &= ok
        path = f"{RUNS}/geo/gate/{D}/{fam}_config_diff.json"
        try:
            out = json.load(open(path))
        except (FileNotFoundError, json.JSONDecodeError):
            out = {"runs": {}}
        out.setdefault("runs", {})[f"r24_{V}_lr2e3"] = {"ok": ok, "reference": base, "lr_changed_5e-4_to_2e-3": lr_ok, **cls}
        json.dump(out, open(path, "w"), indent=1)
        print(f"r24_{V}_lr2e3 vs {fam}_{V}: {'OK' if ok else 'NOT OK'} unintended {json.dumps(cls['UNINTENDED'])} allowed {json.dumps(cls['allowed'])}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
