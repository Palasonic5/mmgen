#!/bin/bash
# Round-25 evaluation of one trained run on the GPU it trained on (inside the container; docs/MFD_REPORT.md §25.0). The SAME commands
# as sbatch/r22/r22_run.sbatch STEP=eval (macrec/r21_eval.py: valid + test at K_f 50, plain + 1c, f diagnostics -> <ck>/r21_eval/)
# and STEP=fdump (macrec/r22_e4_first.py -> geo/r22/<D>/fdump_<RUN>_s<S>.pt, for the E6 split), same arguments (batch 64).
# Accuracy only: ms/user written by r21_eval here is NOT a latency number (shared GPU, not an H200); latency = separate H200 jobs.
# Env: D, RUN (run dir name), SEED, M (frozen macrec/ copy). OUTSUB (default r21_eval) / FDUMP (1|0) for the identity check.
# A run with r25_select.json (VAR sel): every rule's checkpoint run dir <RUN>__<rule> is evaluated instead of <RUN>; rules that picked
# the same weights (same kind and epoch) share one evaluation (copied).
# EVAL_RULES (§25.7, space-separated, e.g. "ema999hr" = F's rule): evaluate only these rules' checkpoints (others stay on disk).
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
source /ext3/env.sh && conda activate py310
RUNS=$MMGEN_ROOT/mmgen_runs; IDX=.index_md122_a05_ep500_reassign.json; V1=$RUNS/md/sids/v1/$D/1+2+2
OUTSUB=${OUTSUB:-r21_eval}; FDUMP=${FDUMP:-1}
[ "$(sha256sum < $RUNS/data/$D/$D$IDX | cut -d' ' -f1)" = "$(cut -d' ' -f1 $V1/index.sha256)" ] || { echo "index != v1"; exit 1; }
SEL=$RUNS/mfd/$D/$RUN/seed$SEED/r25_select.json
if [ -f $SEL ]; then
  TARGETS=$(python -c "
import json; c = json.load(open('$SEL'))['checkpoints']; seen = {}
for n, v in c.items():
    if v.get('epoch') is None and n != 'avg5': continue
    if '${EVAL_RULES:-}'.split() and n not in '${EVAL_RULES:-}'.split(): continue
    key = n if n == 'avg5' else f\"{v['kind']}:{v['epoch']}\"
    print(v['run'] + ':' + seen.setdefault(key, v['run']))")
else
  TARGETS="$RUN:$RUN"
fi
cd $M
nvidia-smi --query-gpu=name --format=csv,noheader
for t in $TARGETS; do
  R=${t%%:*}; SRC=${t#*:}; CK=$RUNS/mfd/$D/$R/seed$SEED; OUT=$CK/$OUTSUB
  [ -f $OUT/eval.json ] && { echo "eval exists: $OUT"; continue; }
  if [ $SRC != $R ] && [ -f $RUNS/mfd/$D/$SRC/seed$SEED/$OUTSUB/eval.json ]; then           # same weights as an evaluated rule
    rm -rf $OUT; cp -r $RUNS/mfd/$D/$SRC/seed$SEED/$OUTSUB $OUT; echo "same weights as $SRC" > $OUT/COPIED_FROM
    [ "$FDUMP" = 1 ] && cp $RUNS/geo/r22/$D/fdump_${SRC}_s$SEED.pt $RUNS/geo/r22/$D/fdump_${R}_s$SEED.pt
    continue
  fi
  A="--ckpt_path $CK --data_path $RUNS/data --dataset $D --index_file $IDX --image_index_file $IDX --max_his_len 20 --test_batch_size 64 --tasks seqrec_mv --prompt_num 4"
  mkdir -p $OUT
  python -u r21_eval.py $A --out_dir $OUT > $OUT/eval.log 2>&1 || { tail -30 $OUT/eval.log; exit 1; }
  tail -c 400 $OUT/eval.log; echo
  if [ "$FDUMP" = 1 ]; then mkdir -p $RUNS/geo/r22/$D; python -u r22_e4_first.py $A --kind mfd --out_file $RUNS/geo/r22/$D/fdump_${R}_s$SEED.pt | tail -3; fi
done
echo "eval done $RUN"
