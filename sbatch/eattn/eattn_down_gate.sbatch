#!/bin/bash
# §25.10 E-attn downstream gate (docs/MFD_REPORT.md) = sbatch/r24/r24_base_gate.sbatch (dry run vs the baseline's own settings, TAG ref,
# + 5 real optimizer steps of the exact command, tools/r24_base_diff.py) PLUS, per dataset, E-raw's dry run (B=tiger_fraw, TAG ref) and
# tools/eattn_down_diff.py: E-attn's TIGER command == E-raw's except the index file / SID vocabulary. Any failure fails the job.
# RUNS = "D:tiger_feattn:TAG ..." (TAG lr5e4 | lr1e3). Submit: sbatch --export=ALL,RUNS="Arts:tiger_feattn:lr5e4" sbatch/eattn/eattn_down_gate.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_eattn_dgate
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS_DIR=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export WANDB_MODE=offline WANDB_DIR=$RUNS_DIR/wandb             # gate runs: offline
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $RUNS_DIR/wandb; export TRITON_CACHE_DIR=$TMPDIR/triton
RB=$TMPDIR/run_baseline.sh; cp $REPO/sbatch/baselines/run_baseline.sh $RB; BB=$TMPDIR/r24_base.sh; cp $REPO/sbatch/r24/r24_base.sh $BB
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${RUNS:?}"
echo "job $SLURM_JOB_ID on $(hostname) RUNS=$RUNS commit $(cd $REPO && git rev-parse --short HEAD)"
SING="singularity exec --nv --bind $MMGEN_ROOT --overlay $OVERLAY:ro $SIF /bin/bash -c"
run() { $SING "source /ext3/env.sh && conda activate py310 && D=$1 B=$2 TAG=$3 SEED=42 MODE=$4 RB=$RB MACREC_DIR=$M bash $BB"; }
DONE=""
for R in $RUNS; do IFS=: read D B TAG <<< "$R"
  case " $DONE " in *" $D:$B "*) ;; *) run $D $B ref dry; run $D tiger_fraw ref dry
    $SING "source /ext3/env.sh && conda activate py310 && cd $T && python eattn_down_diff.py $D"; DONE="$DONE $D:$B" ;; esac
  run $D $B $TAG dry
  run $D $B $TAG smoke
  $SING "source /ext3/env.sh && conda activate py310 && cd $T && python r24_base_diff.py $D $B $TAG"
done
echo "ALL GATES OK"
