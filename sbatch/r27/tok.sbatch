#!/bin/bash
# Round 27 (§27): MusicRec-style tokenizer (content only) for D, CPU; CHECK=1 = only the view-builder check against the plug-in files.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH -c 16
#SBATCH --mem=48GB
#SBATCH --time=03:00:00
#SBATCH --job-name=mmgen_r27_tok
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/yw8866/mmgen; R=/scratch/yw8866/mmgen_runs
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p $TMPDIR; cp -r $REPO/macrec/cross_index $TMPDIR/ci
echo "job $SLURM_JOB_ID on $(hostname) D=$D CHECK=${CHECK:-0} commit $(cd $REPO && git rev-parse --short HEAD)"
F=""; if [ "${CHECK:-0}" = 1 ]; then F=--check_views; else echo "EXPECT $R/r27/$D/views.json"; fi
singularity exec --bind /scratch/yw8866 --overlay /scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c "
source /ext3/env.sh && conda activate py310 && export OMP_NUM_THREADS=16 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 && cd $TMPDIR/ci && python -u musicrec_tok.py --dataset $D $F"
