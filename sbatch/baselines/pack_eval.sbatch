#!/bin/bash
# Evaluate several trained runs in ONE GPU job (the cluster is GPU-quota-bound, so 1 job beats 5).
# MODE=sequential (default): runs are evaluated one after another, so every beam search runs alone on the
#   GPU and its cost file is uncontended. (MODE=concurrent was tried in job 20769295: GPU 98.6% busy but each
#   search ~20x slower than alone; beam search does not share a GPU well. Do not use it.)
# A single beam search keeps the GPU only ~12% busy, so the job must END within 2 h or the cluster cancels it
#   (job 20819917, cancelled at 2 h 09). Keep RUNS to ONE C/D run (~40 min) or two TIGER runs per job.
# COST2K=1: extra cost phase on a 2,000-user test subsample (only needed after a concurrent phase).
# Finished searches (results_*.json present) are skipped, so a timed-out job can simply be resubmitted.
# Accepts any of the GPU partitions; the GPU type is recorded in every cost file.
# Submit: sbatch --export=ALL,RUNS="Instruments:mql:42 Instruments:macrec:42" sbatch/baselines/pack_eval.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=h200_tandon,a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=128GB
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_pack_eval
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
# bash reads scripts while running: run a snapshot so later edits of run_baseline.sh cannot break this job (job 21047067)
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB
# frozen copy of the Python code too (run_baseline.sh uses MACREC_DIR when set)
MC_DIR=$TMPDIR/macrec; mkdir -p $MC_DIR; cp $REPO/macrec/*.py $MC_DIR/; cp -r $REPO/macrec/config $MC_DIR/
LOGD=$MMGEN_ROOT/mmgen_runs/logs/pack_eval_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) partition $SLURM_JOB_PARTITION  RUNS=$RUNS  commit $(cd $REPO && git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader -l 10 > $LOGD/gpu_util.csv &
START=$(date +%s)
SING="singularity exec --nv --bind $MMGEN_ROOT --overlay $OVERLAY:ro $SIF /bin/bash -c"

# ---- phase 1: full evaluation ----
MODE=${MODE:-sequential}; FAIL=0; PIDS=()
for R in $RUNS; do
  IFS=: read D B SEED <<< "$R"
  if [ $MODE = concurrent ]; then
    $SING "MACREC_DIR=$MC_DIR D=$D B=$B SEED=$SEED STAGE=eval bash $RB" > $LOGD/$D-$B-$SEED.log 2>&1 &
    PIDS+=($!); sleep 10
  else
    $SING "MACREC_DIR=$MC_DIR D=$D B=$B SEED=$SEED STAGE=eval bash $RB" > $LOGD/$D-$B-$SEED.log 2>&1 || FAIL=1
    echo "$R done after $(( $(date +%s) - START )) s"
  fi
done
for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
echo "phase 1 ($MODE) done after $(( $(date +%s) - START )) s  fail=$FAIL"
[ "${COST2K:-0}" = 1 ] || { for R in $RUNS; do IFS=: read D B SEED <<< "$R"; python3 $REPO/sbatch/tools/summarize_run.py $MMGEN_ROOT/mmgen_runs/baselines/$D/$B/seed$SEED || true; done; echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"; exit $FAIL; }

# ---- phase 2: uncontended inference cost on a fixed 2,000-user test subsample, one search at a time ----
for R in $RUNS; do
  IFS=: read D B SEED <<< "$R"
  $SING "source /ext3/env.sh && conda activate py310
    OUT=$MMGEN_ROOT/mmgen_runs/baselines/$D/$B/seed$SEED; C=\$OUT/eval/cost2000; mkdir -p \$C
    IDX=\$(python -c \"import json; print(json.load(open('\$OUT/config_eval.json'))['index_file'])\")
    IIDX=\$(python -c \"import json; print(json.load(open('\$OUT/config_eval.json'))['image_index_file'])\")
    TESTS=\$(python -c \"import json; print(json.load(open('\$OUT/config_eval.json'))['test_tasks'])\")
    cd $REPO/macrec
    for T in \$TESTS; do
      torchrun --nproc_per_node=1 --master_port=\$((20000 + RANDOM % 20000)) eval_split.py --split test --sample_num 2000 \
        --ckpt_path \$OUT --data_path $MMGEN_ROOT/mmgen_runs/data/ --dataset $D --test_batch_size 64 --num_beams 20 \
        --index_file \$IDX --image_index_file \$IIDX --test_task \$T --results_file \$C/results_\${T}_20.json \
        --save_file \$C/save_\${T}_20.json --stats_file \$C/cost_\${T}.json --filter_items > \$C/eval_\${T}.log 2>&1
    done" || FAIL=1
done
for R in $RUNS; do IFS=: read D B SEED <<< "$R"; python3 $REPO/sbatch/tools/summarize_run.py $MMGEN_ROOT/mmgen_runs/baselines/$D/$B/seed$SEED || true; done
echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"
exit $FAIL
