#!/bin/bash
# Round 26 T1: SynGR evaluations through our shared path (run_baseline.sh B=syngr STAGE=eval: eval_split.py = MACRec test_ddp_save on
# valid / test, 20-beam trie search for seqrec + seqimage, ensemble.py merge; per-user outputs saved). SEQUENTIAL (concurrent beam
# searches time-slice, §25.6), each job < 2 h. EVALS="<D>:<SEED>:<OUTROOT>:<SPLITS> ..." (SPLITS valid | test | valid+test).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_syngr_eval
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS_DIR=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 WANDB_MODE=offline
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB
LOGD=$RUNS_DIR/logs/syngr_eval_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) EVALS=$EVALS commit $(cd $REPO && git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $LOGD/gpu_util.csv &
FAIL=0
for E in $EVALS; do
  IFS=: read D S OR SPL <<< "$E"
  echo "== $(date +%T) $D seed $S $OR $SPL"
  singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c \
    "MACREC_DIR=$M D=$D B=syngr SEED=$S STAGE=eval NW=2 OUTROOT=$OR SPLITS='${SPL//+/ }' NO_SUMMARY=1 bash $RB" > $LOGD/eval_${D}_s${S}_$(basename $OR).log 2>&1 || FAIL=1
done
echo "fail=$FAIL"; exit $FAIL
