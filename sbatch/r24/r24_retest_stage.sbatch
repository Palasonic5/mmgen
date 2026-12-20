#!/bin/bash
# §24.8 chaining stage (CPU; docs/MFD_REPORT.md §24.8): earlier P1a extensions re-tested at lr 2e-3 (A01 / C033 / E9k4, own settings).
#   STAGE=start   the screen runs (A01 / C033 / E9k4 at lr 2e-3 on Arts + Instruments seed 42) -> STAGE=screen after their evals
#   STAGE=screen  tools/r24_report.py --stage retest: a re-test qualifies when its POOLED Arts + Instruments seed-42 VALIDATION HR@10
#                 > M's (P1a lr 2e-3); qualifying ones -> Games seed 42 (gate, pack, eval + fdump) -> STAGE=seeds
#   STAGE=seeds   VS (qualifying methods) on seeds 43 / 44 for all three datasets (gates, packs, evals + fdumps) -> final report:
#                 tools/r24_report.py + per method the 3 x 3 table vs M and C (tools/r24_main.py --model r24_<VAR>_lr2e3)
# No promotion call. Job IDs -> logs/round24_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=48GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_r24_rstage
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
shopt -s inherit_errexit
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round24_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${STAGE:?}"
report() { singularity exec --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -u r24_report.py $*"; }
# gate per dataset -> packs (r21 family / r22 family, <= 4 runs each) -> eval + fdump per run; prints the ':'-joined job IDs
train_eval() {   # $1 = "D:VAR:SEED ..." with VAR without the _lr2e3 suffix
  local ALL="$1" G="" EV="" D V S P e f fam
  for D in $(for x in $ALL; do echo ${x%%:*}; done | sort -u); do
    local VS=$(for x in $ALL; do if [ ${x%%:*} = $D ]; then y=${x#*:}; echo ${y%%:*}; fi; done | sort -u | tr '\n' ' ')
    G="$G:$(sbatch --parsable --export=ALL,D=$D,VARS="$VS" $REPO/sbatch/r24/r24_retest_gate.sbatch)"
  done
  local PACKS=""
  for fam in r21 r22; do
    local L2=""; for x in $ALL; do IFS=: read D V S <<< "$x"; case $V in E*) f=r22 ;; *) f=r21 ;; esac; if [ $f = $fam ]; then L2="$L2 $D:${V}_lr2e3:$S"; fi; done
    set -- $L2
    while [ $# -gt 0 ]; do
      local GRP="$1 ${2:-} ${3:-} ${4:-}"; shift $(( $# < 4 ? $# : 4 ))
      P=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok$G --export=ALL,RUNS="$GRP" $REPO/sbatch/$fam/pack_${fam}_train.sbatch); PACKS="$PACKS $P"
      for x in $GRP; do IFS=: read D V S <<< "$x"
        e=$(sbatch --parsable --time=02:00:00 --kill-on-invalid-dep=yes --dependency=afterok:$P --export=ALL,D=$D,RUN=r24_$V,SEED=$S,STEP=eval $REPO/sbatch/r22/r22_run.sbatch)
        f=$(sbatch --parsable --time=00:30:00 --kill-on-invalid-dep=yes --dependency=afterok:$P --export=ALL,D=$D,RUN=r24_$V,SEED=$S,STEP=fdump $REPO/sbatch/r22/r22_run.sbatch)
        EV="$EV:$e:$f"
      done
    done
  done
  echo "  gates ${G#:} packs$PACKS evals+fdumps ${EV#:}" >> $L
  echo "${EV#:}"
}
case $STAGE in
  start)                                                        # the screen: A01 / C033 / E9k4 at lr 2e-3, Arts + Instruments seed 42
    E=""; for V in A01 C033 E9k4; do for D in Arts Instruments; do E="$E $D:$V:42"; done; done
    EV=$(train_eval "${E# }")
    S=$(sbatch --parsable --dependency=afterany:$EV --export=ALL,STAGE=screen $REPO/sbatch/r24/r24_retest_stage.sbatch)
    echo "--- $(date +%F) §24.8 STAGE start: screen runs submitted; STAGE screen $S" | tee -a $L ;;
  screen)
    report --stage retest
    Q=$(python3 -c "import json; print(' '.join(v[:-len('_lr2e3')] for v in json.load(open('$RUNS/geo/r24_stage_retest.json'))['qualifying']))")
    echo "--- $(date +%F) §24.8 STAGE screen: $(tr -d '\n ' < $RUNS/geo/r24_stage_retest.json)" | tee -a $L
    if [ -z "$Q" ]; then echo "  no re-test beats M on pooled Arts + Instruments validation: nothing chained" | tee -a $L; exit 0; fi
    E=""; for V in $Q; do E="$E Games:$V:42"; done
    EV=$(train_eval "${E# }")
    S=$(sbatch --parsable --dependency=afterany:$EV --export=ALL,STAGE=seeds,VS="$Q" $REPO/sbatch/r24/r24_retest_stage.sbatch)
    echo "  qualifying '$Q' -> Games seed 42; STAGE seeds $S" | tee -a $L ;;
  seeds)
    : "${VS:?}"
    E=""; for V in $VS; do for S in 43 44; do for D in Arts Instruments Games; do E="$E $D:$V:$S"; done; done; done
    EV=$(train_eval "${E# }")
    F1=$(sbatch --parsable --dependency=afterany:$EV --export=ALL,TOOL="r24_report.py" $REPO/sbatch/r21/r21_tool.sbatch); F=""
    for V in $VS; do F="$F $(sbatch --parsable --dependency=afterany:$EV --export=ALL,TOOL="r24_main.py --model r24_${V}_lr2e3" $REPO/sbatch/r21/r21_tool.sbatch)"; done
    echo "--- $(date +%F) §24.8 STAGE seeds: '$VS' seeds 43/44 on all datasets; final report $F1, 3x3 tables$F" | tee -a $L ;;
  *) echo "STAGE?"; exit 1 ;;
esac
