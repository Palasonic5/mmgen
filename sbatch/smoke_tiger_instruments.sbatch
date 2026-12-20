#!/bin/bash
# STEP 4 smoke test: MACRec preprocessing + short TIGER run on Instruments (see the .sh payload).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=96GB
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=mmgen_smoke_tiger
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
echo "W&B mode: ${WANDB_MODE:-online}"
export WANDB_PROJECT=${WANDB_PROJECT:-mmgen}
export WANDB_DIR=$MMGEN_ROOT/mmgen_runs/wandb; mkdir -p "$WANDB_DIR"

export HF_HOME=$MMGEN_ROOT/hf_cache
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
export USE_TF=0                       # overlay has TF+Keras3; transformers must not import TF
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # see template.sbatch

START=$(date +%s)
singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" \
    /bin/bash $REPO/sbatch/smoke_tiger_instruments.sh
echo "job wall time: $(( $(date +%s) - START )) s"
