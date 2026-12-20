#!/bin/bash
# §25.10 E-attn chaining (CPU; docs/MFD_REPORT.md).
#   STAGE=select (after the seed-42 evaluations): tools/eattn_report.py --stage -> lr on pooled seed-42 validation HR@10 (lr5e4 | lr1e3);
#     if the selected E-attn beats TIGER-text on pooled seed-42 validation HR@10: downstream gate for the selected TAG (all 3 datasets)
#     -> packs seeds 43 / 44 -> one evaluation per job -> STAGE=final; otherwise STAGE=final now. Stops (exit 2) on missing results.
#   STAGE=final: tools/eattn_report.py --final -> mmgen_runs/e_attn/report.json
# Job IDs -> logs/round25_jobs.txt.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 2
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --job-name=mmgen_eattn_stage
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; L=$RUNS/logs/round25_jobs.txt
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${STAGE:?}"
tool() { singularity exec --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
source /ext3/env.sh && conda activate py310 && cd $T && python -u eattn_report.py $*"; }
echo "job $SLURM_JOB_ID STAGE=$STAGE commit $(cd $REPO && git rev-parse --short HEAD)"
if [ "$STAGE" = final ]; then tool --final; echo "--- $(date +%F) §25.10 E-attn final report: $RUNS/e_attn/report.json" >> $L; exit 0; fi
[ "$STAGE" = select ] || { echo "STAGE?"; exit 1; }
OUT=$(tool --stage) || { echo "$OUT"; echo "stage stopped (missing results)"; exit 2; }
echo "$OUT"
SEL=$(echo "$OUT" | sed -n 's/^SELECTED=\([a-z0-9]*\) SEEDS=\([01]\)$/\1/p'); SEEDS=$(echo "$OUT" | sed -n 's/^SELECTED=[a-z0-9]* SEEDS=\([01]\)$/\1/p')
[ -n "$SEL" ] && [ -n "$SEEDS" ] || { echo "could not parse the decision"; exit 1; }
cd $REPO
if [ "$SEEDS" = 0 ]; then
  F=$(sbatch --parsable --export=ALL,STAGE=final sbatch/eattn/eattn_stage.sbatch)
  echo "--- $(date +%F) §25.10 E-attn stage: lr $SEL; does NOT beat TIGER-text on pooled seed-42 valid -> no seeds; final $F" | tee -a $L
  exit 0
fi
G=$(sbatch --parsable --export=ALL,RUNS="Arts:tiger_feattn:$SEL Instruments:tiger_feattn:$SEL Games:tiger_feattn:$SEL" sbatch/eattn/eattn_down_gate.sbatch)
P1=$(sbatch --parsable --time=20:00:00 --dependency=afterok:$G --export=ALL,RUNS="Arts:tiger_feattn:$SEL:43 Instruments:tiger_feattn:$SEL:43 Games:tiger_feattn:$SEL:43" sbatch/r24/r24_base_pack.sbatch)
P2=$(sbatch --parsable --time=20:00:00 --dependency=afterok:$G --export=ALL,RUNS="Arts:tiger_feattn:$SEL:44 Instruments:tiger_feattn:$SEL:44 Games:tiger_feattn:$SEL:44" sbatch/r24/r24_base_pack.sbatch)
EV=""
for S in 43 44; do P=$([ $S = 43 ] && echo $P1 || echo $P2)
  for D in Arts Instruments Games; do EV="$EV:$(sbatch --parsable --time=02:00:00 --dependency=afterok:$P --export=ALL,RUNS="$D:tiger_feattn:$SEL:$S" sbatch/r24/r24_base_eval.sbatch)"; done
done
F=$(sbatch --parsable --dependency=afterok$EV --export=ALL,STAGE=final sbatch/eattn/eattn_stage.sbatch)
echo "--- $(date +%F) §25.10 E-attn stage: lr $SEL beats TIGER-text on pooled seed-42 valid -> seeds 43/44: gate $G packs $P1 $P2 evals ${EV//:/ } final $F" | tee -a $L
