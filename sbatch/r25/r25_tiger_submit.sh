#!/bin/bash
# §25.8 main table: TIGER-text at its validation-selected lr (1e-3, §24.4; selected on Arts + Instruments seed 42) for 3 seeds on
# every dataset: Arts / Instruments seeds 43, 44 and Games seeds 42-44 (gate first: Games had no lr-1e-3 run) through the §24.4 path
# (r24_base_pack / r24_base_eval with RUNS D:B:TAG:SEED) -> baselines_tuned/<D>/tiger_text_lr1e3/seed<S>. One evaluation per job.
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; L=$MMGEN_ROOT/mmgen_runs/logs/round25_jobs.txt; cd $REPO
G=$(sbatch --parsable --export=ALL,RUNS="Games:tiger_text:lr1e3" sbatch/r24/r24_base_gate.sbatch)
P1=$(sbatch --parsable --nice=50 --time=20:00:00 --export=ALL,RUNS="Arts:tiger_text:lr1e3:43 Arts:tiger_text:lr1e3:44 Instruments:tiger_text:lr1e3:43 Instruments:tiger_text:lr1e3:44" sbatch/r24/r24_base_pack.sbatch)
P2=$(sbatch --parsable --nice=50 --time=20:00:00 --dependency=afterok:$G --export=ALL,RUNS="Games:tiger_text:lr1e3:42 Games:tiger_text:lr1e3:43 Games:tiger_text:lr1e3:44" sbatch/r24/r24_base_pack.sbatch)
EV=""
for r in Arts:43 Arts:44 Instruments:43 Instruments:44; do EV="$EV $(sbatch --parsable --time=02:00:00 --dependency=afterok:$P1 --export=ALL,RUNS="${r%%:*}:tiger_text:lr1e3:${r#*:}" sbatch/r24/r24_base_eval.sbatch)"; done
for s in 42 43 44; do EV="$EV $(sbatch --parsable --time=02:00:00 --dependency=afterok:$P2 --export=ALL,RUNS="Games:tiger_text:lr1e3:$s" sbatch/r24/r24_base_eval.sbatch)"; done
echo "--- $(date +%F) §25.8 TIGER-text lr 1e-3 seeds: gate $G packs $P1 $P2 evals$EV" | tee -a $L
