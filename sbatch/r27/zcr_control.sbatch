#!/bin/bash
# Round 27 (Audit P0-A): Fair Zero-Collision Reassignment (ZCR) control for TIGER-text, TIGER-image, and Early-Fusion (tiger_fraw).
# Submit: sbatch --export=ALL,D=Instruments sbatch/r27/zcr_control.sbatch
#SBATCH --account=torch_pr_69_tandon_priority
#SBATCH --partition=a100_tandon,h100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=r27_zcr
#SBATCH --output=/scratch/%u/mmgen_runs/r27/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs/r27
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 WANDB_MODE=offline
export HF_HOME=$MMGEN_ROOT/hf_cache
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" "$RUNS/zcr_data/$D" "$RUNS/zcr_runs/$D" "$RUNS/logs"
SNAP=$TMPDIR/macrec; cp -r "$REPO/macrec" "$SNAP"
SEED=${SEED:-42}

# Symlink frozen .inter / .json / .npy data files into zcr_data/$D so we write ONLY new *_zcr.json index files
for f in /scratch/yw8866/mmgen_runs/data/$D/*; do
  bn=$(basename "$f")
  [ -e "$RUNS/zcr_data/$D/$bn" ] || ln -s "$f" "$RUNS/zcr_data/$D/$bn"
done

echo "job $SLURM_JOB_ID on $(hostname) D=$D SEED=$SEED commit $(cd $REPO && git rev-parse --short HEAD) $(date)"
singularity exec --nv --bind "$MMGEN_ROOT" --bind /scratch/yw8866:/scratch/yw8866:ro --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Step 1: Generate ZCR 3-token SIDs (no 4th collision token) from frozen RQ-VAE checkpoints
cd $SNAP/cross_index
for SPEC in \"tiger_text:text:lemb\" \"tiger_image:image:vitemb\" \"tiger_fraw:text:fraw\"; do
  IFS=: read TOK CONTENT TAG <<< \"\$SPEC\"
  CKPT=/scratch/yw8866/mmgen_runs/baselines/$D/tok/\$TOK/best_collision_model.pth
  IDX=$RUNS/zcr_data/$D/$D.index_\${TAG}_zcr.json
  if [ ! -f \"\$IDX\" ]; then
    echo \"== ZCR assign $D \$TOK ==\"
    python -u reassign_tiger_zcr.py --ckpt_path \"\$CKPT\" --output_file \"\$IDX\" --content \"\$CONTENT\" \
      --stats_file \"$RUNS/zcr_runs/$D/zcr_stats_\${TOK}.json\"
  fi
done

# Step 2: Train & evaluate T5 (exact TIGER recipe: PlainT5, lr 5e-4, cosine 200 ep, patience 10, 20-beam trie eval)
cd $SNAP
for SPEC in \"tiger_text:lemb\" \"tiger_image:vitemb\" \"tiger_fraw:fraw\"; do
  IFS=: read TOK TAG <<< \"\$SPEC\"
  IDX=.index_\${TAG}_zcr.json
  OUT=$RUNS/zcr_runs/$D/\${TOK}_zcr/seed$SEED
  mkdir -p \"\$OUT/eval/valid\" \"\$OUT/eval/test\"
  PORT=\$((20000 + RANDOM % 20000))
  if [ ! -f \"\$OUT/train_stats.json\" ]; then
    echo \"== Train $D \${TOK}_zcr (seed $SEED) ==\"; date
    torchrun --nproc_per_node=1 --master_port=\$PORT finetune_ext.py \
      --model_class plain --stats_file \"\$OUT/train_stats.json\" --dataloader_num_workers 2 \
      --seed $SEED --data_path \"$RUNS/zcr_data\" --dataset \"$D\" --output_dir \"\$OUT\" \
      --base_model \"$SNAP/config/ckpt\" \
      --per_device_batch_size 256 --gradient_accumulation_steps 4 \
      --learning_rate 5e-4 --epochs 200 --weight_decay 0.01 --warmup_ratio 0.01 \
      --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
      --index_file \"\$IDX\" --image_index_file \"\$IDX\" --tasks seqrec --valid_task seqrec > \"\$OUT/train.log\" 2>&1
  fi
  for SPLIT in valid test; do
    if [ ! -f \"\$OUT/eval/\$SPLIT/results_seqrec_20.json\" ]; then
      echo \"== Eval $D \${TOK}_zcr \$SPLIT ==\"; date
      torchrun --nproc_per_node=1 --master_port=\$((PORT + 1)) eval_split.py \
        --split \$SPLIT --ckpt_path \"\$OUT\" --data_path \"$RUNS/zcr_data\" --dataset \"$D\" \
        --test_batch_size 64 --num_beams 20 --index_file \"\$IDX\" --image_index_file \"\$IDX\" \
        --test_task seqrec --results_file \"\$OUT/eval/\$SPLIT/results_seqrec_20.json\" \
        --save_file \"\$OUT/eval/\$SPLIT/save_seqrec_20.json\" \
        --stats_file \"\$OUT/eval/\$SPLIT/cost_seqrec.json\" --filter_items > \"\$OUT/eval/\$SPLIT/eval_seqrec.log\" 2>&1
    fi
  done
  echo \"=== Results $D \${TOK}_zcr ===\"
  cat \"\$OUT/eval/test/results_seqrec_20.json\" || true
done
"
echo "[DONE] $(date)"
