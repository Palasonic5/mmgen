#!/bin/bash
# Baselines: tokenizers. Submit: sbatch --export=ALL,D=Instruments sbatch/baselines/tokenizers.sbatch
# D may list several datasets (D="Arts Games"): they run concurrently on the one GPU (keeps utilisation up).
# ONLY="mql macrecpaper" restricts the tokenizers (see tokenizers.sh).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=96GB
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --job-name=mmgen_tokenizers
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-baselines WANDB_DIR=$MMGEN_ROOT/mmgen_runs/wandb
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR
echo "job $SLURM_JOB_ID on $(hostname)  D=${D:-} B=${B:-} SEED=${SEED:-}  commit $(cd $REPO && git rev-parse --short HEAD)"
START=$(date +%s)
FAIL=0; PIDS=()
for DD in $D; do
  singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "D=$DD ONLY='${ONLY:-}' bash $REPO/sbatch/baselines/tokenizers.sh" \
    > $MMGEN_ROOT/mmgen_runs/logs/tokenizers_${SLURM_JOB_ID}_$DD.log 2>&1 &
  PIDS+=($!)
done
for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"; exit $FAIL
