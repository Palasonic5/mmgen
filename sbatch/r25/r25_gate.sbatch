#!/bin/bash
# Gate of the round-25 runs, one dataset (docs/MFD_REPORT.md §25.0):
#   r25 (R25VARS, sbatch/r25/run_r25_train.sh): dry runs of Mref + VARS -> tools/r25_config_diff.py --r25 (Mref == round 24's M dry run;
#       each VAR changes only its own fields) -> every VAR through the exact training command for 5 real optimizer steps (SMOKE=1:
#       smoke.json + smoke_r25.json, incl. for `sel` one selection pass on 512 validation users) -> tools/r25_smoke_check.py.
#   r22 (R22VARS, E9k4 lr search, sbatch/r22/run_r22_train.sh): dry runs of the method's own command and of each lr variant (DRYDIR =
#       geo/gate/r25_dryrun) -> r25_config_diff.py --r22 (lr only) -> 5-step smoke runs -> r25_smoke_check.py r22.
#   The model checks of E9k4 (geo/<D>/r22_check.json, r22_e89_check.json) are round 22's; the model code is unchanged since.
# Submit: sbatch --export=ALL,D=Arts,R25VARS="sel cos100",R22VARS="E9k4_lr1e3 E9k4_lr3e3" sbatch/r25/r25_gate.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r25_gate
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export WANDB_MODE=offline WANDB_DIR=$RUNS/wandb             # gate runs: offline
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
cp $REPO/sbatch/r25/run_r25_train.sh $REPO/sbatch/r22/run_r22_train.sh $TMPDIR/
D=${D:-Arts}; R25VARS=${R25VARS:-}; R22VARS=${R22VARS:-}
DRY=$RUNS/geo/gate/r25_dryrun; mkdir -p $RUNS/geo/gate/$D $DRY
echo "job $SLURM_JOB_ID on $(hostname) D=$D R25VARS=$R25VARS R22VARS=$R22VARS commit $(cd $REPO && git rev-parse --short HEAD)"
singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
if [ -n '$R25VARS' ]; then for V in Mref $R25VARS; do M=$M D=$D VAR=\$V SEED=42 DRYRUN=1 bash $TMPDIR/run_r25_train.sh; done; fi
B22=''; for V in $R22VARS; do B22=\"\$B22 \${V%_*}\"; done
for V in \$(echo \$B22 | tr ' ' '\n' | sort -u) $R22VARS; do M=$M D=$D VAR=\$V SEED=42 DRYRUN=1 DRYDIR=$DRY bash $TMPDIR/run_r22_train.sh; done
cd $T
python r25_config_diff.py $D --r25 $R25VARS --r22 $R22VARS || { echo 'R25 CONFIG DIFF NOT OK'; exit 1; }
cd $M
for V in $R25VARS; do
  M=$M D=$D VAR=\$V SEED=42 SMOKE=1 bash $TMPDIR/run_r25_train.sh || true
  (cd $T && python r25_smoke_check.py $D r25 \$V) || { tail -30 $RUNS/geo/gate/r25_smoke/$D/r25_\$V/train.log; exit 1; }
done
for V in $R22VARS; do
  M=$M D=$D VAR=\$V SEED=42 SMOKE=1 bash $TMPDIR/run_r22_train.sh || true
  (cd $T && python r25_smoke_check.py $D r22 \$V)
done
"
echo done
