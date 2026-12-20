#!/bin/bash
# Round 26 T1: SynGR runs CONCURRENTLY on one GPU (utilisation policy). RUNS="<D>:<SEED>:<SETTING>:<TFV> ..." (SETTING code|paper,
# TFV 447|445; sbatch/syngr/syngr_run.sh). SMOKE=5 = gate (5 real optimizer steps per run + checks -> mmgen_runs/syngr/gate/<SETTING><TFV>/<D>/smoke.json). Code = snapshots of third_party/SynGR + third_party/syngr_wrap at job start.
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 16
#SBATCH --mem=128GB
#SBATCH --time=47:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_syngr
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS_DIR=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-syngr WANDB_DIR=$RUNS_DIR/wandb
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR
SG=$TMPDIR/SynGR; cp -r $REPO/third_party/SynGR $SG; rm -rf $SG/.git; cp $REPO/third_party/SynGR.COMMIT $SG/SYNGR_COMMIT
W=$TMPDIR/syngr_wrap; cp -r $REPO/third_party/syngr_wrap $W; cp $REPO/sbatch/syngr/syngr_run.sh $TMPDIR/
LOGD=$RUNS_DIR/logs/syngr_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) RUNS=$RUNS SMOKE=${SMOKE:-0} commit $(cd $REPO && git rev-parse --short HEAD) syngr $(cat $SG/SYNGR_COMMIT)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $LOGD/gpu_util.csv &
START=$(date +%s); PIDS=()
# REPLACES=<job id> (2026-12-19): this job takes over the run of an older job of the same run dir: stop it, then resume from its last complete checkpoint
if [ -n "${REPLACES:-}" ]; then
  scancel "$REPLACES" || true
  for _ in $(seq 1 60); do [ -z "$(squeue -j "$REPLACES" -h -o %i 2>/dev/null)" ] && break; sleep 5; done
  [ -z "$(squeue -j "$REPLACES" -h -o %i 2>/dev/null)" ] || { echo "job $REPLACES still alive"; exit 1; }
  echo "replaced job $REPLACES"
fi
# GATE_FIRST=1 (2026-12-18): the 5-step gate (smoke.json checks) runs in the same job right before training (one run per GPU: SynGR's
# per-example masking loop is many tiny kernels, and runs sharing a GPU time-slice them; the code setting needs > 54 GB alone).
if [ "${GATE_FIRST:-0}" = 1 ] && [ "${SMOKE:-0}" = 0 ]; then
  for R in $RUNS; do
    IFS=: read D S ST TV <<< "$R"; ST=${ST:-code}; TV=${TV:-447}
    singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c \
      "source /ext3/env.sh && conda activate py310 && D=$D SEED=$S SG=$SG W=$W SMOKE=5 SETTING=$ST TFV=$TV bash $TMPDIR/syngr_run.sh" > $LOGD/gate_${D}_${S}_$ST$TV.log 2>&1 || true
    python3 -c "
import json,sys; r=json.load(open('$RUNS_DIR/syngr/gate/$ST$TV/$D/smoke.json')); print('gate $D $ST$TV', 'ok' if r['ok'] else 'FAIL', 'sec/step', r['sec_per_step'], 'peak GB', r['peak_mem_gb'])
sys.exit(0 if r['ok'] else 1)" || { echo "gate failed: $R"; exit 1; }
  done
fi
for R in $RUNS; do
  IFS=: read D S ST TV <<< "$R"; ST=${ST:-code}; TV=${TV:-447}
  singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c \
    "source /ext3/env.sh && conda activate py310 && D=$D SEED=$S SG=$SG W=$W SMOKE=${SMOKE:-0} SETTING=$ST TFV=$TV bash $TMPDIR/syngr_run.sh" > $LOGD/${D}_${S}_$ST$TV.log 2>&1 &
  PIDS+=($!); sleep 10
done
FAIL=0; for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
awk -F', ' '{u+=$2; n++} END {printf "mean GPU util over job: %.1f%% (%d samples)\n", u/n, n}' $LOGD/gpu_util.csv
echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"
if [ "${SMOKE:-0}" != 0 ]; then
  for R in $RUNS; do IFS=: read D S ST TV <<< "$R"; ST=${ST:-code}; TV=${TV:-447}; python3 -c "
import json,sys; r=json.load(open('$RUNS_DIR/syngr/gate/$ST$TV/$D/smoke.json')); print('$D $ST$TV', 'ok' if r['ok'] else 'FAIL', r['sec_per_step'], r['peak_mem_gb'], r['train_examples_per_task'])
sys.exit(0 if r['ok'] else 1)" || FAIL=1; done
fi
exit $FAIL
