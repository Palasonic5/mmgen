#!/bin/bash
# §25 chaining stage (CPU; docs/MFD_REPORT.md §25). Decisions by tools/r25_report.py on POOLED 3-dataset seed-42 validation HR@10.
#   STAGE=e1     E9k4 lr search -> selected lr (geo/r25_stage_e1.json) -> seeds 43 / 44 on 3 datasets (2 merged train + eval packs)
#                -> r25_report.py --final <run> (3 x 3 vs M, C, D)
#   STAGE=t      T1-T4 screen -> winners + combination of the compatible winners (geo/r25_stage_t.json) -> if the combination has
#                >= 2 components: gates (3 datasets) + one pack (3 datasets, seed 42) -> STAGE=best; else STAGE=best now
#   STAGE=best   best config overall by pooled valid (winners + combination; geo/r25_stage_best.json) -> none: stop (M stays best);
#                else seeds 43 / 44 on 3 datasets (2 packs) -> r25_report.py --final <best run>
# A stage that lacks a result it needs exits (r25_report.py exit 2) and chains nothing. No promotion call. Job IDs -> logs/round25_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=48GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_r25_stage
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
shopt -s inherit_errexit
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round25_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${STAGE:?}"
K=--kill-on-invalid-dep=yes
report() { singularity exec --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u r25_report.py $*"; }
jq() { python3 -c "import json; v = json.load(open('$1'))['$2']; print('' if v is None else v)"; }
seeds() {   # $1 fam, $2 VAR, $3 run name to report, [$4 nice] -> 2 packs (seeds 43 / 44, 3 datasets each) + final report; prints nothing
  local TL=16:00:00; [[ $2 == *sel* ]] && TL=36:00:00
  local P1 P2 F N=${4:-0}
  P1=$(sbatch --parsable --nice=$N --time=$TL --export=ALL,RUNS="$1:Arts:$2:43 $1:Instruments:$2:43 $1:Games:$2:43" $REPO/sbatch/r25/pack_r25.sbatch)
  P2=$(sbatch --parsable --nice=$N --time=$TL --export=ALL,RUNS="$1:Arts:$2:44 $1:Instruments:$2:44 $1:Games:$2:44" $REPO/sbatch/r25/pack_r25.sbatch)
  F=$(sbatch --parsable --dependency=afterany:$P1:$P2 --export=ALL,TOOL="r25_report.py --final $3" $REPO/sbatch/r21/r21_tool.sbatch)
  echo "  seeds 43 / 44 of $2: packs $P1 $P2, final 3 x 3 ($3) $F" >> $L
}
case $STAGE in
  e1)
    report --stage e1 || { echo "--- $(date +%F) §25.1 STAGE e1: results missing, nothing chained" | tee -a $L; exit 0; }
    V=$(jq $RUNS/geo/r25_stage_e1.json var); RUN=$(jq $RUNS/geo/r25_stage_e1.json selected)
    echo "--- $(date +%F) §25.1 STAGE e1: $(tr -d '\n ' < $RUNS/geo/r25_stage_e1.json)" | tee -a $L
    seeds r22 $V $RUN 100 ;;   # E1 = low priority (user 2026-12-10)
  t)
    report --stage t || { echo "--- $(date +%F) §25 STAGE t: results missing, nothing chained" | tee -a $L; exit 0; }
    echo "--- $(date +%F) §25 STAGE t: $(tr -d '\n ' < $RUNS/geo/r25_stage_t.json)" | tee -a $L
    V=$(jq $RUNS/geo/r25_stage_t.json combo_var)
    if [ -z "$V" ]; then
      S=$(sbatch --parsable --export=ALL,STAGE=best $REPO/sbatch/r25/r25_stage.sbatch)
      echo "  no combination (< 2 winning components); STAGE best $S" | tee -a $L; exit 0
    fi
    G=""; for D in Arts Instruments Games; do G="$G:$(sbatch --parsable --export=ALL,D=$D,R25VARS="$V" $REPO/sbatch/r25/r25_gate.sbatch)"; done
    TL=16:00:00; [[ $V == *sel* ]] && TL=24:00:00
    P=$(sbatch --parsable $K --time=$TL --dependency=afterok$G --export=ALL,RUNS="r25:Arts:$V r25:Instruments:$V r25:Games:$V" $REPO/sbatch/r25/pack_r25.sbatch)
    S=$(sbatch --parsable --dependency=afterany:$P --export=ALL,STAGE=best $REPO/sbatch/r25/r25_stage.sbatch)
    echo "  combination $V: gates ${G#:} pack $P; STAGE best $S" | tee -a $L ;;
  best)
    report --stage best || { echo "--- $(date +%F) §25.5 STAGE best: results missing, nothing chained" | tee -a $L; exit 0; }
    echo "--- $(date +%F) §25.5 STAGE best: $(tr -d '\n ' < $RUNS/geo/r25_stage_best.json)" | tee -a $L
    V=$(jq $RUNS/geo/r25_stage_best.json best_var); RUN=$(jq $RUNS/geo/r25_stage_best.json best_run)
    if [ -z "$V" ]; then echo "  nothing beats M on pooled validation: no seeds" | tee -a $L; exit 0; fi
    # `sel` seeds 43 / 44 (+ final report of r25_sel__ema999hr) were submitted on 2026-12-10 in parallel with the combination run
    if [ "$V" = sel ]; then echo "  selected $RUN: seeds 43 / 44 already submitted (round25_jobs.txt, 2026-12-10)" | tee -a $L; exit 0; fi
    seeds r25 $V $RUN ;;
  *) echo "STAGE?"; exit 1 ;;
esac
