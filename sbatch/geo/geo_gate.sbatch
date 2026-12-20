#!/bin/bash
# Gate of the codebook-geometry runs (docs/MFD_REPORT.md §14): sanity checks 1-2 (macrec/geo_check.py) and the dry-run
# config diff against the controls (sanity 3, tools/geo_config_diff.py). No training. Frozen copy of the code.
#   KINDS="chain mfd" VARS="A C AB1 AB2" (defaults): dry runs of every <kind>:<var>; the controls' dry runs are made
#   when missing (chain: run_baseline.sh DRYRUN=1, MFD mfd122_mv: run_mfd_train.sh DRYRUN=1 AUG=1).
# Outputs: mmgen_runs/geo/<D>/geo_check.json, mmgen_runs/geo/gate/<D>/geo_config_diff.json, dry runs in geo/gate/dryrun/.
# Submit: sbatch sbatch/geo/geo_gate.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_geo_gate
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export WANDB_MODE=offline WANDB_DIR=$RUNS/wandb             # dry runs never train
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
D=${D:-Instruments}; KINDS=${KINDS:-"chain mfd"}; VARS=${VARS:-"A C AB1 AB2"}
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/; cp -r $REPO/macrec/cross_index $M/
RG=$TMPDIR/run_geo_train.sh; cp $REPO/sbatch/geo/run_geo_train.sh $RG
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB
RM=$TMPDIR/run_mfd_train.sh; cp $REPO/sbatch/mfd/run_mfd_train.sh $RM
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/geo_config_diff.py $REPO/sbatch/tools/plugin_config_diff.py $T/
mkdir -p $RUNS/geo/$D $RUNS/geo/gate/$D
echo "job $SLURM_JOB_ID on $(hostname) D=$D KINDS=$KINDS VARS=$VARS commit $(cd $REPO && git rev-parse --short HEAD)"
NAMES=""
for K in $KINDS; do for V in $VARS; do
  [ $K = chain ] && NAMES="$NAMES chain122_$V" || NAMES="$NAMES mfd122_mv_geo$V"
done; done
singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
cd $M
python -u geo_check.py --index $RUNS/data/$D/$D.index_md122_a05_ep500_reassign.json --v1_dir $RUNS/md/sids/v1/$D/1+2+2 \
  --out_file $RUNS/geo/$D/geo_check.json > $RUNS/geo/$D/geo_check.log 2>&1 || { tail -5 $RUNS/geo/$D/geo_check.log; echo 'GEO CHECK FAILED'; exit 1; }
tail -1 $RUNS/geo/$D/geo_check.log
[ -f $RUNS/plugin/dryrun/$D/md122_a05_ep500_reassign/seed42/dryrun.json ] || MACREC_DIR=$M D=$D B=md122_a05_ep500_reassign SEED=42 STAGE=train NW=2 DRYRUN=1 bash $RB
[ -f $RUNS/mfd/mt_gate/dryrun/$D/mfd122_mv/dryrun.json ] || M=$M D=$D CFG=122 AUG=1 SEED=42 DRYRUN=1 bash $RM   # MFD control dry run
for K in $KINDS; do for V in $VARS; do
  M=$M D=$D KIND=\$K VAR=\$V SEED=42 DRYRUN=1 bash $RG
done; done
if [ \"\${CGEO:-0}\" = 1 ]; then    # §17 Part 3: C + codebook init, dry run against C's own dry run
  TK=$RUNS/baselines/$D/tok
  [ -f $RUNS/plugin/dryrun/$D/mql/seed42/dryrun.json ] || MACREC_DIR=$M D=$D B=mql SEED=42 STAGE=train NW=2 DRYRUN=1 bash $RB
  MACREC_DIR=$M D=$D B=mql SEED=42 STAGE=train NW=2 DRYRUN=1 OUTROOT=$RUNS/geo/$D/c_geo \\
    GEOARGS=\"--geo codebook --geo_sid c --geo_ckpt \$TK/mql_text/best_collision_model.pth --geo_ckpt_image \$TK/mql_image/best_collision_model.pth\" bash $RB
  NAMES=\"$NAMES c_geo\"
fi
cd $T && python geo_config_diff.py $D \${NAMES:-$NAMES}
"
echo done
