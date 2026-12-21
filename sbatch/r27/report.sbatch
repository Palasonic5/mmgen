#!/bin/bash
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=00:30:00
#SBATCH --job-name=mmgen_r27_report
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
echo "EXPECT /scratch/yw8866/mmgen_runs/geo/r27_report.txt"
singularity exec --bind /scratch/yw8866 --overlay /scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c "
source /ext3/env.sh && conda activate py310 && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u /scratch/yw8866/mmgen/sbatch/tools/r27_report.py" | tee /scratch/yw8866/mmgen_runs/geo/r27_report.txt
