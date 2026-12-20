#!/bin/bash
# Gate of the §24.8 re-tests at lr 2e-3 (docs/MFD_REPORT.md §24.8), one dataset. VARS = method names without the suffix
# (A01 C033 -> sbatch/r21/run_r21_train.sh; E9k4 -> sbatch/r22/run_r22_train.sh). For each: dry run of the method's own command
# and of <VAR>_lr2e3 (DRYDIR=geo/gate/r24_retest_dryrun), tools/r24_retest_diff.py (only the learning rate may differ, 5e-4 -> 2e-3;
# writes runs.r24_<VAR>_lr2e3 into the family's config-diff file), then <VAR>_lr2e3 through the exact training command for 5 real
# optimizer steps (SMOKE=1 -> geo/gate/<fam>_smoke/<D>/r24_<VAR>_lr2e3/smoke.json; must be ok with learning_rate 2e-3).
# The method checks (geo/<D>/r21_check.json, r22_check.json, r22_e89_check.json) are the existing round-21 / 22 ones: the model code
# is unchanged since (finetune_r21.py only logs the lr in smoke.json); the run scripts still require them.
# Submit: sbatch --export=ALL,D=Arts,VARS="A01 C033 E9k4" sbatch/r24/r24_retest_gate.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r24_rgate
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
cp $REPO/sbatch/r21/run_r21_train.sh $REPO/sbatch/r22/run_r22_train.sh $TMPDIR/
D=${D:-Arts}; VARS=${VARS:?}
DRY=$RUNS/geo/gate/r24_retest_dryrun
mkdir -p $RUNS/geo/gate/$D $DRY
echo "job $SLURM_JOB_ID on $(hostname) D=$D VARS=$VARS commit $(cd $REPO && git rev-parse --short HEAD)"
singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
for V in $VARS; do
  case \$V in E*) RR=$TMPDIR/run_r22_train.sh; F=r22 ;; *) RR=$TMPDIR/run_r21_train.sh; F=r21 ;; esac
  M=$M D=$D VAR=\$V SEED=42 DRYRUN=1 DRYDIR=$DRY bash \$RR
  M=$M D=$D VAR=\${V}_lr2e3 SEED=42 DRYRUN=1 DRYDIR=$DRY bash \$RR
done
cd $T
python r24_retest_diff.py $D $VARS || { echo 'R24 RETEST CONFIG DIFF NOT OK'; exit 1; }
cd $M
for V in $VARS; do
  case \$V in E*) RR=$TMPDIR/run_r22_train.sh; F=r22 ;; *) RR=$TMPDIR/run_r21_train.sh; F=r21 ;; esac
  M=$M D=$D VAR=\${V}_lr2e3 SEED=42 SMOKE=1 bash \$RR || true
  S=$RUNS/geo/gate/\${F}_smoke/$D/r24_\${V}_lr2e3/smoke.json
  python -c \"import json, sys; r = json.load(open('\$S')); ok = r['ok'] and abs(r['learning_rate'] - 2e-3) < 1e-12; \
print('smoke r24_\${V}_lr2e3', 'OK' if ok else 'NOT OK', r['steps'], [round(x, 4) for x in r['losses']], [round(x, 2) for x in r['grad_norms']], \
'lr', r['learning_rate'], 'max_grad_norm', r['max_grad_norm'], 'batch', r['per_device_train_batch_size'], 'x', r['gradient_accumulation_steps']); \
sys.exit(0 if ok else 1)\"
done
"
echo done
