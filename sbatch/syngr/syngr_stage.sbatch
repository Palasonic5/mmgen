#!/bin/bash
# Round 26 T1: SynGR evaluation chaining (CPU). Each round: tools/syngr_report.py plan SEEDS -> submit syngr_eval.sbatch jobs for every
# missing evaluation (own rule valid + test; snapshot validations; then the HR-rule snapshot's test) -> resubmit itself after them
# (afterany; ROUND <= 8). Nothing missing and every run trained -> syngr_report.py report SEEDS (-> geo/r26_syngr.json).
# EVAL_NICE (default 700): the evaluations queue behind ablation + round 27 trainings (user priority, 2026-12-21); own-rule jobs 50 ahead of the rest.
# SEEDS: "+"-separated (no commas in --export values), e.g. 42 or 42+43+44. Job IDs -> logs/round26_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_syngr_stage
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/yw8866/mmgen; RUNS=/scratch/yw8866/mmgen_runs; L=$RUNS/logs/round26_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
SEEDS=${SEEDS:-42}; ROUND=${ROUND:-1}; RUN=${RUN:-code447}; export EVAL_NICE=${EVAL_NICE:-700}   # RUN = <SETTING><TFV> (syngr_run.sh)
tool() { singularity exec --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u syngr_report.py $*"; }
tool plan $SEEDS $RUN
JOBS=$(RUNS=$RUNS REPO=$REPO RUN=$RUN python3 - <<'PY'
import json, os, subprocess
R, REPO = os.environ["RUNS"], os.environ["REPO"]
plan = json.load(open(f"{R}/geo/r26_syngr_{os.environ['RUN']}_plan.json"))
if not all(p["trained"] for p in plan.values()):
    print("UNTRAINED"); raise SystemExit(0)
CH = {"Arts": 3, "Instruments": 4, "Games": 2}            # merged evaluations per job (< 2 h); valid+test counts twice
ids = []
# in-flight guard: an evaluation already queued / running in another stage's job (marker <OUTROOT>/seed<S>/eval/inflight_<job>) is skipped
active = set(subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"], capture_output=True, text=True).stdout.split())
def inflight(t):
    d = f"{t[2]}/seed{t[1]}/eval"
    return any(f.split("_", 1)[1] in active for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith("inflight_"))
def mark(batch, job):
    for d_, s_, o_, sp_ in batch:
        d = f"{o_}/seed{s_}/eval"; os.makedirs(d, exist_ok=True); open(f"{d}/inflight_{job}", "w").write(sp_)
for D in ("Arts", "Instruments", "Games"):
    items = [t for p in plan.values() for t in p["todo"] if t[0] == D and not inflight(t)]
    w = lambda t: 2 if "+" in t[3] else 1
    cur, n = [], 0
    for t in items + [None]:
        if t is None or (cur and n + w(t) > CH[D]):
            if cur:
                ev = " ".join(f"{d}:{s}:{o}:{sp}" for d, s, o, sp in cur)
                j = subprocess.run(["sbatch", "--parsable", f"--nice={max(0, int(os.environ['EVAL_NICE']) - (50 if '+' in ev else 0))}", f"--export=ALL,EVALS={ev}", f"{REPO}/sbatch/syngr/syngr_eval.sbatch"],
                                   capture_output=True, text=True, check=True).stdout.strip()
                ids.append(j); mark(cur, j)
            cur, n = [], 0
        if t is not None:
            cur.append(t); n += w(t)
if not ids:                                                # nothing new, but other stages' evaluations still running -> wait for them
    waiting = sorted({f.split("_", 1)[1] for p in plan.values() for t in p["todo"] if inflight(t)
                      for f in os.listdir(f"{t[2]}/seed{t[1]}/eval") if f.startswith("inflight_") and f.split("_", 1)[1] in active})
    ids = waiting
print(" ".join(ids))
PY
)
if [ "$JOBS" = UNTRAINED ]; then echo "--- $(date +%F) T1 syngr stage $RUN seeds $SEEDS: a training is missing (plan geo/r26_syngr_${RUN}_plan.json), nothing chained" | tee -a $L; exit 1; fi
if [ -n "$JOBS" ]; then
  if [ $ROUND -ge 8 ]; then echo "--- $(date +%F) T1 syngr stage $RUN seeds $SEEDS round $ROUND: still missing after 8 rounds, stopping" | tee -a $L; exit 1; fi
  S=$(sbatch --parsable --dependency=afterany:${JOBS// /:} --export=ALL,SEEDS=$SEEDS,RUN=$RUN,ROUND=$((ROUND + 1)) $REPO/sbatch/syngr/syngr_stage.sbatch)
  echo "--- $(date +%F) T1 syngr stage $RUN seeds $SEEDS round $ROUND: evals $JOBS; next round $S" | tee -a $L
else
  tool report $SEEDS $RUN > $RUNS/geo/r26_syngr_report_${RUN}_${SEEDS}.txt
  echo "--- $(date +%F) T1 syngr stage $RUN seeds $SEEDS round $ROUND: all results in -> geo/r26_syngr_$RUN.json, geo/r26_syngr_report_${RUN}_${SEEDS}.txt" | tee -a $L
fi
