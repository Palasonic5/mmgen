#!/bin/bash
# §25.6 fairness control (docs/MFD_REPORT.md): a baseline (B = mql = C; later macrecpaper = D) with EMA 0.999 + rule checkpoints, its
# own exact command (sbatch/baselines/run_baseline.sh, CEMA_ARGS -> macrec/finetune_cema.py). Frozen copies of macrec/ and
# run_baseline.sh at job start.
#   MODE=gate   D=<D> B=<B>: 5 real optimizer steps of the exact command + finetune_cema's smoke checks (live TrainingArguments ==
#               the baseline's seed-42 training_args.bin, loss loop, EMA, snapshot reload, rule simulation) -> exit 1 unless ok
#   MODE=train  RUNS="<D>:<B> ...": concurrent trainings on one GPU -> mmgen_runs/baselines_tuned/<D>/<B>_ema/seed42/
#   MODE=eval   EVALS="<D>:<B>:<OUTROOT>:<SPLITS> ..." (SPLITS valid | test | valid+test): concurrent evaluations (C's trie beam search, valid / test, merged list) of
#               run dirs <OUTROOT>/seed42 (EMA snapshots: <run>/ema_snaps/epEEE; rule dirs: <B>_ema__<rule>), one after another; keep each job < 2 h
#               (GPU-utilisation policy): 2-4 evaluations per job
# §25.7 (chain under F's recipe, B=mdmv122): optional TAG / LR / EPOCHS for gate + train: run name <B>_<TAG>, LR_OVERRIDE / EPOCHS_OVERRIDE
#   to run_baseline.sh, and the gate allows exactly those TrainingArguments fields to differ from the reference (finetune_cema
#   --cema_ref_allow). REF_B = baseline whose seed-42 training_args.bin is the reference when <D>/<B>/seed42 does not exist
#   (Games has no mdmv122 run: md122_a05_ep500_reassign = the same chain command without the history views; tasks are not a
#   TrainingArguments field).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 12
#SBATCH --mem=96GB
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_cema
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS_DIR=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-baselines WANDB_DIR=$RUNS_DIR/wandb
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB
LOGD=$RUNS_DIR/logs/cema_$SLURM_JOB_ID; mkdir -p $LOGD
CEMA="--cema_decay 0.999 --cema_snap 4 --cema_extra 40"
TAG=${TAG:-}; LR=${LR:-}; EPOCHS=${EPOCHS:-}
OVR=""; ALLOW=""
[ -n "$LR" ] && { OVR="$OVR LR_OVERRIDE=$LR"; ALLOW="${ALLOW:+$ALLOW+}learning_rate=$LR"; }
[ -n "$EPOCHS" ] && { OVR="$OVR EPOCHS_OVERRIDE=$EPOCHS"; ALLOW="${ALLOW:+$ALLOW+}num_train_epochs=$EPOCHS"; }
nm() { echo "$1${TAG:+_$TAG}"; }
: "${MODE:?}"
echo "job $SLURM_JOB_ID on $(hostname) MODE=$MODE commit $(cd $REPO && git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $LOGD/gpu_util.csv &
run() { singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "$1"; }
START=$(date +%s); PIDS=(); FAIL=0
case $MODE in
  gate)
    OR=$RUNS_DIR/geo/gate/cema_smoke/$D/$(nm $B)_ema; rm -rf $OR
    REF=$RUNS_DIR/baselines/$D/$B/seed42/training_args.bin
    [ -f $REF ] || REF=$RUNS_DIR/baselines/$D/${REF_B:?no seed-42 $B run on $D: set REF_B}/seed42/training_args.bin
    echo "gate $D $(nm $B): reference $REF, allowed '$ALLOW'"
    run "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=train NW=2 OUTROOT=$OR SMOKE_STEPS=5 $OVR CEMA_ARGS='$CEMA --cema_ref_args $REF${ALLOW:+ --cema_ref_allow $ALLOW}' bash $RB" > $LOGD/gate_$D.log 2>&1 || true
    python3 - <<EOF || FAIL=1
import json, sys
r = json.load(open("$OR/seed42/smoke_cema.json"))
print("cema smoke $D $(nm $B):", "OK" if r["ok"] else "NOT OK", "| args diff vs ref", r["args_diff_vs_ref"], "| allowed", r.get("args_allowed_diff"), "| callbacks", r["callbacks"])
print("  loss hf / own", r["loss_hf"], r["loss_own"], "| EMA finite", r["ema_finite"], "max|ema-raw|", r["ema_max_abs_diff"],
      "| reload same", r["reload_same_params"], "| sim ok", r["sim"]["ok"], r["sim"]["dirs"], "snaps", r["sim"]["summary"]["snapshots"])
sys.exit(0 if r["ok"] else 1)
EOF
    ;;
  train)
    for R in $RUNS; do
      IFS=: read D B <<< "$R"
      run "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=train NW=2 OUTROOT=$RUNS_DIR/baselines_tuned/$D/$(nm $B)_ema $OVR CEMA_ARGS='$CEMA' bash $RB" > $LOGD/train_$D-$(nm $B).log 2>&1 &
      PIDS+=($!); sleep 20
    done ;;
  eval)
    # SEQUENTIAL: several C trie beam searches sharing one GPU time-slice their tiny kernels and run 13-18x slower per user
    # (277-375 ms/user with 3-4 concurrent vs 17-21 ms alone; jobs 26291116-28 all hit 2 h), so one evaluation at a time
    for E in $EVALS; do
      IFS=: read D B OR SPL <<< "$E"
      run "MACREC_DIR=$M D=$D B=$B SEED=42 STAGE=eval NW=2 OUTROOT=$OR SPLITS='${SPL//+/ }' NO_SUMMARY=1 bash $RB" > $LOGD/eval_$D-$(basename $OR).log 2>&1 || FAIL=1
    done ;;
  *) echo "MODE?"; exit 1 ;;
esac
for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
awk -F', ' '{u+=$2; n++} END {printf "mean GPU util over job: %.1f%% (%d samples)\n", u/n, n}' $LOGD/gpu_util.csv
echo "job wall time: $(( $(date +%s) - START )) s  fail=$FAIL"
exit $FAIL
