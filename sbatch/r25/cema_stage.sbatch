#!/bin/bash
# §25.6 fairness control, chaining (CPU). Each round: tools/r25_cema.py plan B (HR rule on the evaluated EMA snapshots, emahr rule dir
# when a dataset's rule has stopped) -> submit sbatch/r25/cema.sbatch MODE=eval jobs for everything still missing:
#   rule dirs loss / emaloss / avg5 (valid + test), the next wave of EMA snapshots (valid only, in epoch order), emahr (test; its
#   valid result is the snapshot's) -> resubmit itself after those jobs (afterany; ROUND <= 12).
# Nothing missing -> r25_cema.py report B (-> geo/r25_cema_<B>.json). Previous round's jobs have finished when a round starts (afterany),
# so a missing result is either not yet submitted or failed, and is (re)submitted once per round. Job IDs -> logs/round25_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_cema_stage
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
# §25.7: TAG (run <B>_<TAG>, e.g. B=mdmv122 TAG=f = chain under F's recipe) and START (first snapshot of the HR rule; chain 12);
# single-list baselines are evaluated on seqrec only (twice the evaluations per job) and end with the plan only (no C report).
set -euo pipefail
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round25_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${B:?}"; ROUND=${ROUND:-1}; TAG=${TAG:-}; START=${START:-40}; N=$B${TAG:+_$TAG}
tool() { singularity exec --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u r25_cema.py $*"; }
tool plan $N $START
JOBS=$(B=$B N=$N RUNS=$RUNS REPO=$REPO python3 - <<'EOF'
import json, os, subprocess
B, N, R, REPO = os.environ["B"], os.environ["N"], os.environ["RUNS"], os.environ["REPO"]
SINGLE = not B.startswith(("mql", "macrec"))
plan = json.load(open(f"{R}/geo/r25_cema_{N}_plan.json"))
def merged(rd, sp):
    return os.path.exists(f"{rd}/eval/{sp}/results_{'seqrec' if SINGLE else 'ensemble'}_20.json")
items = []                                                     # (D, OUTROOT, SPLITS)
for D, p in plan.items():
    if not p.get("trained"):
        continue
    for rule in ("loss", "emaloss", "avg5"):
        rr = f"{R}/baselines_tuned/{D}/{N}_ema__{rule}"
        miss = [sp for sp in ("valid", "test") if not merged(f"{rr}/seed42", sp)]
        if miss and os.path.exists(f"{rr}/seed42/model.safetensors"):
            items.append((D, rr, "+".join(miss)))   # "+" separates splits (no commas in --export values)
    for e in p.get("todo", []):
        items.append((D, f"{R}/baselines_tuned/{D}/{N}_ema/seed42/ema_snaps/ep{e:03d}", "valid"))
    if p.get("done") and p.get("best_epoch") is not None and not merged(f"{R}/baselines_tuned/{D}/{N}_ema__emahr/seed42", "test"):
        items.append((D, f"{R}/baselines_tuned/{D}/{N}_ema__emahr", "test"))
if not all(p.get("trained") for p in plan.values()):
    print("UNTRAINED")
    raise SystemExit(0)
ids = []
CH = {"Arts": 3, "Instruments": 4, "Games": 2}                 # sequential evaluations per job (< 2 h on an A100; one = 2 lists + merge)
for D in ("Arts", "Instruments", "Games"):
    mine = [x for x in items if x[0] == D]
    ch = CH[D] * (2 if SINGLE else 1)                         # one list instead of two + merge
    if any("+" in x[2] for x in mine):                         # rule dirs need valid + test: two evaluations' worth
        mine = [x for x in mine if "+" in x[2]] + [x for x in mine if "+" not in x[2]]
    for i in range(0, len(mine), ch):
        ev = " ".join(f"{d}:{B}:{o}:{s}" for d, o, s in mine[i:i + ch])
        j = subprocess.run(["sbatch", "--parsable", f"--export=ALL,MODE=eval,EVALS={ev}", f"{REPO}/sbatch/r25/cema.sbatch"],
                           capture_output=True, text=True, check=True).stdout.strip()
        ids.append(j)
print(" ".join(ids))
EOF
)
if [ "$JOBS" = UNTRAINED ]; then echo "--- $(date +%F) §25.6 cema stage $N: a training is missing (see the plan), nothing chained" | tee -a $L; exit 1; fi
if [ -n "$JOBS" ]; then
  if [ $ROUND -ge 12 ]; then echo "--- $(date +%F) §25.6 cema stage $N round $ROUND: still missing results after 12 rounds, stopping" | tee -a $L; exit 1; fi
  S=$(sbatch --parsable --dependency=afterany:${JOBS// /:} --export=ALL,B=$B,TAG=$TAG,START=$START,ROUND=$((ROUND + 1)) $REPO/sbatch/r25/cema_stage.sbatch)
  echo "--- $(date +%F) §25.6 cema stage $N round $ROUND: evals $JOBS; next round $S" | tee -a $L
elif [ "$N" = "$B" ] && [[ $B == mql* || $B == macrec* ]]; then
  tool report $B
  echo "--- $(date +%F) §25.6 cema stage $B round $ROUND: all results in -> geo/r25_cema_$B.json" | tee -a $L
else
  echo "--- $(date +%F) §25.7 cema stage $N round $ROUND: all results in (plan geo/r25_cema_${N}_plan.json; report = tools/r25_ablate.py)" | tee -a $L
fi
