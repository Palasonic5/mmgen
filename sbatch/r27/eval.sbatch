#!/bin/bash
# Round 27: evaluations (run_baseline.sh STAGE=eval, both lists + merge), sequential, < 2 h. EVALS="<D>:<B>:<valid|test|valid+test> ..."
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r27_eval
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
REPO=/scratch/yw8866/mmgen; RD=/scratch/yw8866/mmgen_runs
export HF_HOME=/scratch/yw8866/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 WANDB_MODE=offline
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/; RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB
LOGD=$RD/logs/r27_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) EVALS=$EVALS commit $(cd $REPO && git rev-parse --short HEAD)"
for E in $EVALS; do IFS=: read D B SPL <<< "$E"; for s in ${SPL//+/ }; do echo "EXPECT $RD/baselines/$D/$B/seed42/eval/$s/results_ensemble_20.json"; echo "ACTIVITY $RD/baselines/$D/$B/seed42/eval/$s/eval_*.log"; done; done
FAIL=0
for E in $EVALS; do IFS=: read D B SPL <<< "$E"
  [ -f $RD/baselines/$D/$B/seed42/train_stats.json ] || { echo "$D $B not trained"; FAIL=1; continue; }
  singularity exec --nv --bind /scratch/yw8866 --overlay /scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3:ro /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c \
    "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=eval NW=2 SPLITS='${SPL//+/ }' NO_SUMMARY=1 bash $RB" > $LOGD/eval_$D-$B-$SPL.log 2>&1 || FAIL=1
done
echo "fail=$FAIL"; exit $FAIL
