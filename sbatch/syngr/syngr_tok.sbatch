#!/bin/bash
# Round 26 T1: SynGR tokenizers, the datasets in $DS concurrently on CPU (sbatch/syngr/syngr_tok.sh; DEV=cpu: a small MLP RQ-VAE on
# 6-14k items; the GPU queue is at the per-user cap). Code = snapshot of third_party/SynGR.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 32
#SBATCH --mem=96GB
#SBATCH --time=06:00:00
#SBATCH --job-name=mmgen_syngr_tok
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
export USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HOME=$MMGEN_ROOT/hf_cache
SG=$TMPDIR/SynGR; cp -r $REPO/third_party/SynGR $SG; rm -rf $SG/.git
cp $REPO/sbatch/syngr/syngr_tok.sh $TMPDIR/
echo "SynGR commit $(cat $REPO/third_party/SynGR.COMMIT)"
DS=${DS:-"Arts Instruments Games"}
for D in $DS; do
  singularity exec --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c \
    "source /ext3/env.sh && conda activate py310 && D=$D SG=$SG TOK_EPOCHS=${TOK_EPOCHS:-500} TOK_SUFFIX=${TOK_SUFFIX:-} DEV=cpu OMP_NUM_THREADS=10 bash $TMPDIR/syngr_tok.sh" > $MMGEN_ROOT/mmgen_runs/logs/syngr_tok_${D}_$SLURM_JOB_ID.log 2>&1 &
done
wait
for D in $DS; do echo "== $D"; tail -5 $MMGEN_ROOT/mmgen_runs/logs/syngr_tok_${D}_$SLURM_JOB_ID.log; done
