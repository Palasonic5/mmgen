#!/bin/bash
# Round 27 (§27): plug-in trainings (run_baseline.sh B=musicrec | plug122, exactly C's recipe) CONCURRENTLY on one GPU. RUNS="<D>:<B> ...", TAG = name.
# Before training: config dry runs vs C (only index / vocabulary may differ), file hashes, 5 real optimizer steps per run.
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 12
#SBATCH --mem=96GB
#SBATCH --time=47:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r27_pack
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
: "${RUNS:?}" "${TAG:?}"
REPO=/scratch/yw8866/mmgen; RD=/scratch/yw8866/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3   # always :ro
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-plugin WANDB_DIR=$RD/wandb HF_HOME=/scratch/yw8866/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR $RD/r27
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB; cp $REPO/sbatch/tools/plugin_{gate,config_diff}.py $TMPDIR/
LOGD=$RD/logs/r27_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) TAG=$TAG RUNS=$RUNS commit $(cd $REPO && git rev-parse --short HEAD)"
for R in $RUNS; do echo "EXPECT $RD/baselines/${R%%:*}/${R##*:}/seed42/train_stats.json"; echo "ACTIVITY $RD/baselines/${R%%:*}/${R##*:}/seed42/train.log"; done
box() { singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "$1"; }
export DIFF_OUT=$RD/r27/config_diff_$TAG.json
DS=$(for R in $RUNS; do echo ${R%%:*}; done | sort -u | tr '\n' ' ')
box "set -euo pipefail
export WANDB_MODE=offline
for D in $DS; do MACREC_DIR=$M D=\$D B=mql SEED=42 DRYRUN=1 NW=2 bash $RB; done
for R in $RUNS; do MACREC_DIR=$M D=\${R%%:*} B=\${R##*:} SEED=42 DRYRUN=1 NW=2 bash $RB; done
source /ext3/env.sh && conda activate py310
python -u $TMPDIR/plugin_config_diff.py $RUNS
for R in $RUNS; do python $TMPDIR/plugin_gate.py \$R; done" > $LOGD/gate.log 2>&1 || { echo "CONFIG GATE FAILED"; tail -20 $LOGD/gate.log; exit 1; }
grep -E 'ALL OK|gate ok' $LOGD/gate.log
for R in $RUNS; do D=${R%%:*}; B=${R##*:}; O=$RD/r27/gate/$D/$B
  box "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=train NW=2 SMOKE_STEPS=5 OUTROOT=$O WANDB_MODE=offline bash $RB" > $LOGD/smoke_$D-$B.log 2>&1 || true
  python3 -c "import json; r=json.load(open('$O/seed42/smoke.json')); print('smoke $R', r); assert r['ok'] and r['steps'] >= 5"; done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $LOGD/gpu_util.csv &
one() { D=${1%%:*}; B=${1##*:}; for k in 1 2 3; do
    box "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=train NW=2 bash $RB" > $LOGD/$D-$B.log 2>&1 && return 0
    grep -q EADDRINUSE $RD/baselines/$D/$B/seed42/train.log || return 1; sleep 5; done; return 1; }      # only a port clash at launch is retried
PIDS=(); for R in $RUNS; do one $R & PIDS+=($!); sleep 20; done
FAIL=0; for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
awk -F', ' '{u+=$2; n++} END {printf "mean GPU util: %.1f%% (%d samples)\n", u/n, n}' $LOGD/gpu_util.csv
echo "fail=$FAIL"; exit $FAIL
