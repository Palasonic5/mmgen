#!/bin/bash
# §25.10 E-attn (docs/MFD_REPORT.md): whole chain at normal priority (alongside the §25.7 ablations, ahead of D + EMA at nice 200).
#   tokenizer gate (5 real steps + diff vs E-raw, 3 datasets) -> tokenizer training + SIDs + hashes + diagnostics (eattn_tok.sbatch)
#   -> downstream gate (eattn_down_gate.sbatch: TIGER command == E-raw's except the index, lr5e4 / lr1e3, 5 real steps)
#   -> packs seed 42 (lr5e4 | lr1e3, 3 datasets each) -> one evaluation per job (valid + test) -> eattn_stage.sbatch STAGE=select
#   (lr on pooled seed-42 validation; seeds 43 / 44 iff it beats TIGER-text there) -> STAGE=final.
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; L=$MMGEN_ROOT/mmgen_runs/logs/round25_jobs.txt; cd $REPO
sub() { sbatch --parsable "$@"; }
# TOK_D=<datasets> skips the (passed) tokenizer gate and retrains only those datasets (2026-12-15: Instruments NaN in 26702013)
if [ -n "${TOK_D:-}" ]; then TG=skipped; TT=$(sub --export=ALL,MODE=train,D="$TOK_D" sbatch/eattn/eattn_tok.sbatch)
else
TG=$(sub --time=01:00:00 --export=ALL,MODE=gate sbatch/eattn/eattn_tok.sbatch)
TT=$(sub --dependency=afterok:$TG --export=ALL,MODE=train sbatch/eattn/eattn_tok.sbatch)
fi
RUNS=""; for D in Arts Instruments Games; do for t in lr5e4 lr1e3; do RUNS="$RUNS $D:tiger_feattn:$t"; done; done
DG=$(sub --dependency=afterok:$TT --export=ALL,RUNS="${RUNS# }" sbatch/eattn/eattn_down_gate.sbatch)
EV=""; PK=""
for t in lr5e4 lr1e3; do
  P=$(sub --time=20:00:00 --dependency=afterok:$DG --export=ALL,RUNS="Arts:tiger_feattn:$t Instruments:tiger_feattn:$t Games:tiger_feattn:$t" sbatch/r24/r24_base_pack.sbatch)
  PK="$PK $P"
  for D in Arts Instruments Games; do EV="$EV:$(sub --time=02:00:00 --dependency=afterok:$P --export=ALL,RUNS="$D:tiger_feattn:$t" sbatch/r24/r24_base_eval.sbatch)"; done
done
ST=$(sub --dependency=afterok$EV --export=ALL,STAGE=select sbatch/eattn/eattn_stage.sbatch)
echo "--- $(date +%F) §25.10 E-attn (commit $(git rev-parse --short HEAD)): tok gate $TG -> tok train $TT -> down gate $DG -> packs$PK -> evals ${EV//:/ } -> stage $ST" | tee -a $L
