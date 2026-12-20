#!/bin/bash
# Round 24 (continued), 2026-11-29 (docs/MFD_REPORT.md §24.6 / §24.7 / §24.8). Main method = P1a at lr 2e-3 (mfd/<D>/r24_lr2e3).
#  Task 3 (§24.6, Games seed 42): P1a without codebook init (default lr + lr 2e-3) and V2-MFD lr 2e-3 through run_r24_train.sh
#         (r24_gate -> one pack -> H200 evals), V2-MFD default Games run (existing mfd122_mv_geoV2) evaluated at K_f 50, MD chain lr 2e-3
#         through the baseline path (gate -> pack -> eval; its default run exists); then tools/r24_lrspec.py on 3 datasets (+ plot).
#  Task 4b (§24.8): sbatch/r24/r24_retest_stage.sbatch STAGE=start (A01 / C033 / E9k4 at lr 2e-3, Arts + Instruments seed 42 ->
#         STAGE screen vs M on pooled validation -> Games -> seeds 43/44 -> 3 x 3 tables vs M and C).
#  Task 1 (§24.7 latency): P1a-opt == the lr-2e-3 model (round-23 check, Arts), then timing P1a-opt on the P1a and the lr-2e-3
#         checkpoints in one job (K_f 50, batch 1 / 64, H200) -> timing/r23/Arts/time_r24_main.json.
# Task 4a / the paired D test run separately (tools/r24_main.py). Normal priority (the seed 43/44 chain is done).
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round24_jobs.txt; cd $REPO
[ -z "$(git status --porcelain -- macrec sbatch)" ] || { echo "commit macrec/ and sbatch/ first"; exit 1; }
K=--kill-on-invalid-dep=yes
COMMIT=$(git rev-parse --short HEAD)
echo "=== $(date +%F) round 24 continued (Tasks 1 / 3 / 4b), commit $COMMIT" | tee -a $L
# Task 3
V="v2_lr2e3 noinit noinit_lr2e3"
G=$(sbatch --parsable --export=ALL,D=Games,VARS="$V" sbatch/r24/r24_gate.sbatch)
P=$(sbatch --parsable $K --dependency=afterok:$G --export=ALL,RUNS="Games:v2_lr2e3 Games:noinit Games:noinit_lr2e3" sbatch/r24/pack_r24_train.sbatch)
ME=""
for v in $V; do ME="$ME:$(sbatch --parsable --time=02:00:00 $K --dependency=afterok:$P --export=ALL,D=Games,RUN=r24_$v,SEED=42,STEP=eval sbatch/r22/r22_run.sbatch)"; done
ME="$ME:$(sbatch --parsable --time=02:00:00 --export=ALL,D=Games,RUN=mfd122_mv_geoV2,SEED=42,STEP=eval sbatch/r22/r22_run.sbatch)"
CR="Games:md122_a05_ep500_reassign:lr2e3"
BG=$(sbatch --parsable --export=ALL,RUNS="$CR" sbatch/r24/r24_base_gate.sbatch)
BP=$(sbatch --parsable $K --dependency=afterok:$BG --export=ALL,RUNS="$CR" sbatch/r24/r24_base_pack.sbatch)
BE=$(sbatch --parsable $K --dependency=afterok:$BP --export=ALL,RUNS="$CR" sbatch/r24/r24_base_eval.sbatch)
F=$(sbatch --parsable --dependency=afterany$ME:$BE --export=ALL,TOOL="r24_lrspec.py" sbatch/r21/r21_tool.sbatch)
echo "§24.6 Games: gate $G pack $P evals ${ME#:} | chain lr2e3 gate $BG pack $BP eval $BE | lr-specificity (3 datasets) $F" | tee -a $L
# Task 4b
S=$(sbatch --parsable --export=ALL,STAGE=start sbatch/r24/r24_retest_stage.sbatch)
echo "§24.8 re-tests at lr 2e-3: STAGE start $S (screen runs, then STAGE screen)" | tee -a $L
# Task 1 latency
CODE=$RUNS/timing/r23/code_$COMMIT; mkdir -p $CODE; cp macrec/*.py $CODE/; cp -r macrec/config $CODE/; echo $COMMIT > $CODE/COMMIT
VJ=$(D=Arts STEP=p1aoptverify VRUN=r24_lr2e3 CODE=$CODE sbatch --parsable --export=ALL sbatch/r23/r23_job.sbatch)
TJ=$(D=Arts STEP=time TAG=r24_main METHODS=P1aopt:50,opt@r24_lr2e3:50 BATCHES=1,64 REPEATS=3 CODE=$CODE \
  sbatch --parsable --dependency=afterok:$VJ --export=ALL sbatch/r23/r23_job.sbatch)
echo "§24.7 latency (Arts): P1a-opt check $VJ, timing $TJ (code $COMMIT)" | tee -a $L
