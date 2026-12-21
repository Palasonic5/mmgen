#!/bin/bash
# Round 26b Step 2: evaluation chain for the SynGR variants (syngr_var.sbatch), CPU. RUNS="paper447+papera0447" ("+"-separated). Each round submits the
# missing evaluations (syngr_eval.sbatch, 4 per job; queued ones are skipped by their inflight markers), then itself (ROUND <= 6); nothing missing -> report.
# VAR_D = dataset (default Instruments); VAR_OWN=1 = lowest-validation-loss checkpoint only (no snapshot sweep).
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_syngr_varst
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
: "${RUNS:?}"; ROUND=${ROUND:-1}; export VAR_D=${VAR_D:-Instruments} VAR_OWN=${VAR_OWN:-0}
TAG=${RUNS//+/_}; if [ $VAR_D != Instruments ]; then TAG=${VAR_D}_$TAG; fi
REPO=/scratch/yw8866/mmgen; R=/scratch/yw8866/mmgen_runs
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR/tools"; cp $REPO/sbatch/tools/*.py $TMPDIR/tools/
tool() { singularity exec --bind /scratch/yw8866 --overlay /scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  /bin/bash -c "source /ext3/env.sh && conda activate py310 && cd $TMPDIR/tools && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u syngr_var.py $*"; }
if [ "${REPORT_ONLY:-0}" = 1 ]; then tool report $RUNS; exit 0; fi
tool plan $RUNS | grep '^PLAN ' | cut -c6- > $TMPDIR/plan.json; cat $TMPDIR/plan.json
IDS=$(python3 - $TMPDIR/plan.json $REPO <<'P'
import json, os, subprocess, sys
p, REPO = json.load(open(sys.argv[1])), sys.argv[2]
act = set(subprocess.run(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"], capture_output=True, text=True, check=True).stdout.split())
wait, new = set(), []
for t in p["todo"]:
    d = f"{t[2]}/seed{t[1]}/eval"
    q = {f.split("_", 1)[1] for f in (os.listdir(d) if os.path.isdir(d) else []) if f.startswith("inflight_")} & act
    if q: wait |= q
    else: new.append(t)
cur, n = [], 0
for t in new + [None]:
    w = 0 if t is None else 1 + ("+" in t[3])
    if cur and (t is None or n + w > {"Arts": 3, "Instruments": 4, "Games": 2}[os.environ["VAR_D"]]):      # < 2 h per job
        ev = " ".join(":".join(map(str, x)) for x in cur)
        e = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}
        j = subprocess.run(["sbatch", "--parsable", f"--nice={os.environ.get('EVAL_NICE', '0')}", "--export=ALL", f"{REPO}/sbatch/syngr/syngr_eval.sbatch"], env={**e, "EVALS": ev}, capture_output=True, text=True, check=True).stdout.strip()
        for x in cur:
            d = f"{x[2]}/seed{x[1]}/eval"; os.makedirs(d, exist_ok=True); open(f"{d}/inflight_{j}", "w").write(x[3])
        wait.add(j); cur, n = [], 0
    if t: cur.append(t); n += w
print(":".join(sorted(wait)))
P
)
if [ -n "$IDS" ]; then
  [ "$ROUND" -lt 6 ] || { echo "still missing after 6 rounds, stopping"; exit 1; }
  N=$(RUNS=$RUNS ROUND=$((ROUND + 1)) sbatch --parsable --dependency=afterany:$IDS --export=ALL $REPO/sbatch/syngr/syngr_var_stage.sbatch)
  echo "--- $(date '+%F %T') SynGR variants $VAR_D $RUNS round $ROUND: evals $IDS; next round $N" | tee -a $R/logs/round26_jobs.txt
else
  tool report $RUNS | tee $R/geo/r26_syngr_var_$TAG.txt
  echo "--- $(date '+%F %T') SynGR variants $VAR_D $RUNS: all results in -> geo/r26_syngr_var_$TAG.txt" | tee -a $R/logs/round26_jobs.txt
fi
