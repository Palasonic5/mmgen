#!/bin/bash
# §25.7 ablations under the final recipe F (docs/MFD_REPORT.md): F = r25_sel__ema999hr (P1a lr 2e-3 + EMA 0.999 + checkpoint by
# validation HR@10; STAGE best kept EMA-by-HR alone). Each ablation removes ONE component and keeps F's recipe; seed 42, 3 datasets.
#   MFD ablations (sbatch/r25/run_r25_train.sh tokens): sel_noinit, sel_noitem, sel_nomv; second row at the model's own lr: *_lr5e4.
#     gate r25_gate.sbatch per dataset (dry runs + config diff + 5-step smoke incl. the selection checks) -> one pack per dataset and
#     lr (3 runs each), evaluation of F's rule checkpoint only (EVAL_RULES=ema999hr).
#   chain (MD 1+2+2 chain + multi-view history = mdmv122; no MFD, no item-level input, no codebook init) under F's recipe through the
#     §25.6 machinery: lr 2e-3 (TAG f) / 5e-4 (TAG f5e4), 400-epoch cosine, EMA 0.999, HR rule on EMA snapshots every 4 epochs
#     from epoch 12 (cema.sbatch gate -> train -> cema_stage.sbatch).
#   PART=f (F-recipe rows, nice 0) | lr5e4 (second rows, nice 100: never ahead of the F rows) | all
#     | mfd (MFD gates + both pack rows only; resubmission after a gate fix, chain jobs untouched)
# Usage: bash sbatch/r25/r25_ablate_submit.sh [PART]
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round25_jobs.txt
PART=${1:-all}
cd $REPO
echo "=== $(date +%F) §25.7 ablations under F, PART=$PART, commit $(git rev-parse --short HEAD)" >> $L
sub() { sbatch --parsable "$@"; }
declare -A G
for D in Arts Instruments Games; do
  G[$D]=$(sub --export=ALL,D=$D,R25VARS="sel_noinit sel_noitem sel_nomv sel_noinit_lr5e4 sel_noitem_lr5e4 sel_nomv_lr5e4" sbatch/r25/r25_gate.sbatch)
done
echo "  MFD gates: Arts ${G[Arts]} Instruments ${G[Instruments]} Games ${G[Games]}" >> $L
chain() {   # $1 TAG, $2 LR ('' = own 5e-4), $3 nice
  local CG="" T S
  for D in Arts Instruments Games; do
    CG="$CG:$(sub --time=01:00:00 --export=ALL,MODE=gate,D=$D,B=mdmv122,TAG=$1,LR=$2,EPOCHS=400,REF_B=md122_a05_ep500_reassign sbatch/r25/cema.sbatch)"
  done
  T=$(sub --nice=$3 --time=30:00:00 --dependency=afterok$CG --export=ALL,MODE=train,RUNS="Arts:mdmv122 Instruments:mdmv122 Games:mdmv122",TAG=$1,LR=$2,EPOCHS=400 sbatch/r25/cema.sbatch)
  S=$(sub --dependency=afterok:$T --export=ALL,B=mdmv122,TAG=$1,START=12 sbatch/r25/cema_stage.sbatch)
  echo "  chain mdmv122_$1 (lr ${2:-5e-4}, 400 epochs): gates ${CG#:} train $T stage $S" >> $L
}
packs() {   # $1 suffix ('' | _lr5e4), $2 nice, $3 time
  local P=""
  for D in Arts Instruments Games; do
    P="$P $(sub --nice=$2 --time=$3 --dependency=afterok:${G[$D]} --export=ALL,EVAL_RULES=ema999hr,RUNS="r25:$D:sel_noinit$1 r25:$D:sel_noitem$1 r25:$D:sel_nomv$1" sbatch/r25/pack_r25.sbatch)"
  done
  echo "  MFD ablation packs${1:+ ($1)}:$P" >> $L
}
if [ "$PART" = f ] || [ "$PART" = all ]; then packs "" 0 24:00:00; chain f 2e-3 0; fi
if [ "$PART" = lr5e4 ] || [ "$PART" = all ]; then packs _lr5e4 100 40:00:00; chain f5e4 "" 100; fi
if [ "$PART" = mfd ]; then packs "" 0 24:00:00; packs _lr5e4 100 40:00:00; fi
tail -6 $L
