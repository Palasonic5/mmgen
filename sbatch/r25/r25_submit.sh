#!/bin/bash
# Round 25 submission (docs/MFD_REPORT.md §25): identity checks, gates (3 datasets), then train + eval packs (sbatch/r25/pack_r25.sbatch).
#   checks  r25_check.sbatch on an A100 and an H100 (merged evaluation == standalone H200 evaluation on M Arts s42; P1a-opt selection
#           metric == deployment path on the full validation set)
#   gates   r25_gate.sbatch per dataset (r25 tokens of T1/T4, T2, T3; r22 E9k4 lr variants)
#   packs   priority 1 (normal): T1 + T4 (sel, 24 h), E1 search (E9k4 lr 1e-3 / 3e-3 on Arts + Instruments; lr 1e-3 / 2e-3 / 3e-3 on Games)
#           priority 2 (--nice 100): T2 (cos100, cos100_wu05, bs2048_lr3e3, b2098) and T3 (dm256_lr1e3, l6_lr1e3) on all datasets
# The E1 / T screens and the combination / seed stages are chained separately (tools/r25_report.py; sbatch/r25/r25_stage.sbatch).
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round25_jobs.txt; cd $REPO
[ -z "$(git status --porcelain -- macrec sbatch)" ] || { echo "commit macrec/ and sbatch/ first"; exit 1; }
K=--kill-on-invalid-dep=yes
echo "=== $(date +%F) round 25 submit, commit $(git rev-parse --short HEAD)" | tee -a $L
C1=-; C2=-
if [ "${CHECKS:-1}" = 1 ]; then                       # CHECKS=0: resubmission without the identity checks
  C1=$(sbatch --parsable --gres=gpu:a100:1 --partition=a100_tandon --export=ALL,TAG=a100 sbatch/r25/r25_check.sbatch)
  C2=$(sbatch --parsable --gres=gpu:h100:1 --partition=h100_tandon --export=ALL,TAG=h100 sbatch/r25/r25_check.sbatch)
fi
T25="sel cos100 cos100_wu05 bs2048_lr3e3 b2098 dm256_lr1e3 l6_lr1e3"
G=""
for D in Arts Instruments Games; do
  R22="E9k4_lr1e3 E9k4_lr3e3"; [ $D = Games ] && R22="E9k4_lr1e3 E9k4_lr2e3 E9k4_lr3e3"
  G="$G:$(sbatch --parsable --export=ALL,D=$D,R25VARS="$T25",R22VARS="$R22" sbatch/r25/r25_gate.sbatch)"
done
echo "checks $C1 (A100) $C2 (H100) | gates ${G#:}" | tee -a $L
pack() { sbatch --parsable $K --dependency=afterok$G "$@" sbatch/r25/pack_r25.sbatch; }
P1=$(pack --time=24:00:00 --export=ALL,RUNS="r25:Arts:sel r25:Instruments:sel r25:Games:sel")
P2=$(pack --export=ALL,RUNS="r22:Arts:E9k4_lr1e3 r22:Arts:E9k4_lr3e3 r22:Instruments:E9k4_lr1e3 r22:Instruments:E9k4_lr3e3")
P3=$(pack --export=ALL,RUNS="r22:Games:E9k4_lr1e3 r22:Games:E9k4_lr2e3 r22:Games:E9k4_lr3e3")
echo "T1+T4 pack $P1 | E1 packs $P2 $P3" | tee -a $L
Q=""
for set in "r25:Arts:cos100 r25:Instruments:cos100 r25:Games:cos100 r25:Arts:b2098" \
           "r25:Arts:cos100_wu05 r25:Instruments:cos100_wu05 r25:Games:cos100_wu05 r25:Instruments:b2098" \
           "r25:Arts:bs2048_lr3e3 r25:Instruments:bs2048_lr3e3 r25:Games:bs2048_lr3e3 r25:Games:b2098" \
           "r25:Arts:dm256_lr1e3 r25:Instruments:dm256_lr1e3 r25:Games:dm256_lr1e3" \
           "r25:Arts:l6_lr1e3 r25:Instruments:l6_lr1e3 r25:Games:l6_lr1e3"; do
  Q="$Q $(pack --nice=100 --export=ALL,RUNS="$set")"
done
echo "T2 / T3 packs$Q" | tee -a $L
E=$(sbatch --parsable --dependency=afterany:$P2:$P3 --export=ALL,STAGE=e1 sbatch/r25/r25_stage.sbatch)
T=$(sbatch --parsable --dependency=afterany:$P1${Q// /:} --export=ALL,STAGE=t sbatch/r25/r25_stage.sbatch)
echo "stages: STAGE e1 $E, STAGE t $T" | tee -a $L
