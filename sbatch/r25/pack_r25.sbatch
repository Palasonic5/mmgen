#!/bin/bash
# Round-25 pack (docs/MFD_REPORT.md §25.0): several runs CONCURRENTLY on one GPU (utilisation policy), each one TRAINED AND THEN
# EVALUATED on the same GPU (sbatch/r25/run_r25_eval.sh = r22_run.sbatch's eval + fdump commands), so no separate eval jobs and no
# H200 queue. Frozen copies of macrec/ and the run scripts made at job start. Latency is never measured here (H200 timing jobs).
# RUNS entries: <fam>:<D>:<VAR>[:<SEED>]   fam r25 = sbatch/r25/run_r25_train.sh (M + round-25 tokens; run r25_<VAR>)
#                                          fam r22 = sbatch/r22/run_r22_train.sh (E9k4 lr search; run r24_/r25_<VAR> by the lr suffix)
# EVAL_ONLY=1 re-evaluates finished trainings (e.g. an eval OOM when 4 evals share a GPU).
# Submit: sbatch --dependency=afterok:<gates> --export=ALL,RUNS="r25:Arts:sel r25:Instruments:sel r25:Games:sel" sbatch/r25/pack_r25.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 12
#SBATCH --mem=96GB
#SBATCH --time=16:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r25_pack
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS_DIR=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-mfd WANDB_DIR=$RUNS_DIR/wandb
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
cp $REPO/sbatch/r25/run_r25_train.sh $REPO/sbatch/r22/run_r22_train.sh $REPO/sbatch/r25/run_r25_eval.sh $TMPDIR/
LOGD=$RUNS_DIR/logs/pack_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname)  RUNS=$RUNS  commit $(cd $REPO && git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $LOGD/gpu_util.csv &
START=$(date +%s); PIDS=()
for R in $RUNS; do
  IFS=: read F D V S <<< "$R"; S=${S:-42}
  if [ $F = r25 ]; then RR=$TMPDIR/run_r25_train.sh; NAME=r25_$V
  else RR=$TMPDIR/run_r22_train.sh; case $V in *_lr2e3) NAME=r24_$V ;; *_lr1e3|*_lr3e3) NAME=r25_$V ;; *) NAME=r22_$V ;; esac; fi
  TRAIN="M=$M D=$D VAR=$V SEED=$S bash $RR && "; if [ "${EVAL_ONLY:-0}" = 1 ]; then TRAIN=""; fi   # EVAL_ONLY=1: evaluate a trained run only
  singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c \
    "${TRAIN}M=$M D=$D RUN=$NAME SEED=$S bash $TMPDIR/run_r25_eval.sh" > $LOGD/${R//:/_}.log 2>&1 &
  PIDS+=($!); sleep 20
done
FAIL=0; for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
awk -F', ' '{u+=$2; n++} END {printf "mean GPU util over job: %.1f%% (%d samples)\n", u/n, n}' $LOGD/gpu_util.csv
echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"
exit $FAIL
