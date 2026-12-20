#!/bin/bash
# Round 27 (Audit P2 + AMU-MFD + Restrict Diagnostic): Modality-missing robustness, zero-training entropy branch calibration,
# and level-restricted output projection diagnostic on frozen MD-MFD checkpoints (Arts, Instruments, Games, seed 42).
#SBATCH --account=torch_pr_69_tandon_priority
#SBATCH --partition=a100_tandon,h100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 6
#SBATCH --mem=48GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=r27_eval_audit
#SBATCH --output=/scratch/%u/mmgen_runs/r27/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs/r27
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" "$RUNS/audit_eval" "$RUNS/logs"
SNAP=$TMPDIR/macrec; cp -r "$REPO/macrec" "$SNAP"

echo "job $SLURM_JOB_ID on $(hostname) commit $(cd $REPO && git rev-parse --short HEAD) $(date)"
singularity exec --nv --bind "$MMGEN_ROOT" --bind /scratch/yw8866:/scratch/yw8866:ro --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SNAP
for D in Instruments Arts Games; do
  echo \"================ \$D ================\"
  python -u r27_eval_audit.py \
    --data_path $MMGEN_ROOT/mmgen_runs/data \
    --ckpt_root /scratch/yw8866/mmgen_runs/mfd \
    --dataset \$D \
    --seed 42 \
    --out_json $RUNS/audit_eval/results_\${D}_s42.json
done
"
echo "[DONE] $(date)"
