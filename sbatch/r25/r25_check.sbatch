#!/bin/bash
# §25.0 identity checks on M (Arts seed 42, mfd/Arts/r24_lr2e3/seed42), on a PACK GPU type (A100 / H100; submit once per type with
# --gres=gpu:a100:1 / gpu:h100:1): sbatch/r25/run_r25_eval.sh (the merged pipeline's evaluation) into r25_evalcheck_<GPU>/, then
# macrec/r25_check.py: (1) its ranks at <= 10 / metrics == the standalone H200 evaluation r21_eval/, (2) P1a-opt validation ranks (the per-epoch
# selection metric) == the deployment path's on the full validation set.
# Submit: sbatch --gres=gpu:a100:1 --export=ALL,TAG=a100 sbatch/r25/r25_check.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_r25_check
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"; export TRITON_CACHE_DIR=$TMPDIR/triton
M=$TMPDIR/macrec; mkdir -p $M; cp $REPO/macrec/*.py $M/; cp -r $REPO/macrec/config $M/
cp $REPO/sbatch/r25/run_r25_eval.sh $TMPDIR/
D=${D:-Arts}; RUN=${RUN:-r24_lr2e3}; TAG=${TAG:-gpu}; SUB=r25_evalcheck_$TAG; CK=$RUNS/mfd/$D/$RUN/seed42
IDX=.index_md122_a05_ep500_reassign.json
echo "job $SLURM_JOB_ID on $(hostname) $CK commit $(cd $REPO && git rev-parse --short HEAD)"
rm -rf $CK/$SUB
singularity exec --nv --bind $MMGEN_ROOT --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
M=$M D=$D RUN=$RUN SEED=42 OUTSUB=$SUB FDUMP=0 bash $TMPDIR/run_r25_eval.sh
source /ext3/env.sh && conda activate py310 && cd $M
python -u r25_check.py --ckpt_path $CK --data_path $RUNS/data --dataset $D --index_file $IDX --image_index_file $IDX --max_his_len 20 \
  --test_batch_size 64 --tasks seqrec_mv --prompt_num 4 --new_sub $SUB"
echo done
