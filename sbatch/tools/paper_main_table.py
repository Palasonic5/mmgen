"""PAPER_REPORT §4.1 main table + §9 MACRec reproduction gap, generated (no hand edits).

Inputs: mmgen_runs/paper/r25_main_test.csv (our rows, from tools/r25_main.py), mmgen_runs/geo/r25_main.json (paired per-dataset CIs),
docs/data/reported_macrec_table2.csv (MACRec arXiv:2511.15122v2 Table 2, copied digit for digit; only methods we did NOT run enter
the main table, marked †; "MACRec (paper)" is used only for the reproduction-gap table).
Convention: bold = best of ALL rows (incl. †) per dataset and metric, underline = second best; ranking on the values as shown
(4 decimals; ties share the mark). * = MD-MFD's per-dataset paired 95% CI (3 seeds) above 0 vs both MQL4GRec and MACRec.
Rel. impr. = MD-MFD / best other row (incl. †) - 1, from the shown values.
Light CPU only (csv + json). Usage: python3 sbatch/tools/paper_main_table.py > mmgen_runs/paper/main_table.md
"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import csv
import json

R = _MMGEN_ROOT + "/mmgen_runs"
REPO = _MMGEN_ROOT + "/mmgen"
DS = ("Arts", "Instruments", "Games")
MET = ("hr1", "hr5", "hr10", "ndcg5", "ndcg10")
HDR = ("HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10")
REPORTED = ("BERT4Rec", "SASRec", "FDSA", "S3-Rec", "MISSRec", "P5-CID", "VIP5")
OURS = (("TIGER-text", "TIGER (text)"), ("TIGER-image", "TIGER (image)"), ("D", "MACRec"), ("C", "MQL4GRec"), ("F", "MD-MFD"))

ours = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(f"{R}/paper/r25_main_test.csv"))}
rep = {(r["dataset"], r["method"]): r for r in csv.DictReader(open(f"{REPO}/docs/data/reported_macrec_table2.csv"))}
MJ = json.load(open(f"{R}/geo/r25_main.json"))
pt = MJ["paired_test"]


def sig(D, m):
    return all(pt[c][m]["per_dataset"][D]["ci95"][0] > 0 for c in ("F - C", "F - D"))


out, counts = [], {}
out.append("| dataset | method | " + " | ".join(HDR) + " |")
out.append("|---|---|" + "---|" * len(HDR))
for D in DS:
    rows = [(f"{n}†", {m: float(rep[(D, n)][m]) for m in MET}, None) for n in REPORTED]
    rows += [(lab, {m: round(float(ours[(D, k)][f"{m}_mean"]), 4) for m in MET},
              {m: float(ours[(D, k)][f"{m}_std"]) for m in MET}) for k, lab in OURS]
    marks = {}
    for m in MET:
        vals = sorted({v[m] for _, v, _ in rows}, reverse=True)
        marks[m] = (vals[0], vals[1] if len(vals) > 1 else None)
    for i, (lab, v, sd) in enumerate(rows):
        cells = []
        for m in MET:
            x = f"{v[m]:.4f}" + (f" ± {sd[m]:.4f}".replace("0.", ".", 1) if sd else "")
            if lab == "MD-MFD" and sig(D, m):
                x += "*"
            if v[m] == marks[m][0]:
                x = f"**{x}**"
            elif v[m] == marks[m][1]:
                x = f"<u>{x}</u>"
            cells.append(x)
        out.append(f"| {D if i == 0 else ''} | {lab} | " + " | ".join(cells) + " |")
    f = dict(rows[-1][1])
    imp = []
    for m in MET:
        best_other = max(v[m] for lab, v, _ in rows[:-1])
        imp.append(f"{(f[m] / best_other - 1) * 100:+.1f}%")
        counts.setdefault("best", []).append((D, m, f[m] >= best_other and f[m] == marks[m][0], f[m] > best_other))
    out.append(f"| | rel. impr. vs best other row | " + " | ".join(imp) + " |")
print("\n".join(out))
strict = sum(x[3] for x in counts["best"])
print(f"\nMD-MFD strictly above every other row (incl. †) in {strict} of {len(counts['best'])} dataset-metric cells; not strictly above in: "
      + ", ".join(f"{D} {m}" for D, m, _, s in counts["best"] if not s))

# MACRec reproduction gap (ours = macrecpaper, 3 seeds; paper = MACRec Table 2)
print("\n| dataset | metric | ours (3 seeds) | MACRec paper | abs. gap | rel. gap |\n|---|---|---|---|---|---|")
for D in DS:
    for m, h in (("hr10", "HR@10"), ("ndcg10", "NDCG@10")):
        o, p = MJ["test"][D]["D"][m]["mean"], float(rep[(D, "MACRec (paper)")][m])   # unrounded 3-seed mean
        print(f"| {D} | {h} | {o:.4f} | {p:.4f} | {o - p:+.4f} | {(o / p - 1) * 100:+.1f}% |")
