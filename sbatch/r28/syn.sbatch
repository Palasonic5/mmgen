#!/bin/bash
# Round 28 Track 1 (Isolated Direction 1): MD-MFD-Syn
# s-Aware Saliency-Guided Dominant-Modality Masking + Tripartite Synergy InfoNCE on exact MD-MFD.
# Submit: sbatch --job-name=r28_syn_Inst --export=ALL,D=Instruments sbatch/r28/syn.sbatch
#SBATCH --account=torch_pr_69_tandon_priority
#SBATCH --partition=a100_tandon,h100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=r28_syn
#SBATCH --output=/scratch/%u/mmgen_runs/r28/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS=$MMGEN_ROOT/mmgen_runs/r28
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 WANDB_MODE=offline
export HF_HOME=$MMGEN_ROOT/hf_cache
export TRITON_CACHE_DIR=$MMGEN_ROOT/tmp/triton_$SLURM_JOB_ID
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RUNS/syn/$D" "$RUNS/logs"
SNAP=$TMPDIR/macrec; cp -r "$REPO/macrec" "$SNAP"
SEED=${SEED:-42}
VARS=${VARS:-"syn_a syn_b"}

TOKCK=/scratch/yw8866/mmgen_runs/md/$D/tok/a05_122/final.pth
IDX=.index_md122_a05_ep500_reassign.json

echo "job $SLURM_JOB_ID on $(hostname) D=$D VARS=\"$VARS\" SEED=$SEED commit $(cd $REPO && git rev-parse --short HEAD) $(date)"
singularity exec --nv --bind "$MMGEN_ROOT" --bind /scratch/yw8866:/scratch/yw8866:ro --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SNAP

echo \"== Gate check (R28 Direction 1: MD-MFD-Syn) ==\"
python -u - << \"PY\"
import tempfile, torch
from transformers import T5Config, T5Tokenizer
import enc_struct, geo_embed, mfd_data, mfd_eval, r28_mfd
from r23_p1aopt import P1aOpt
from r27_eval_audit import build_args

base_dir = \"$SNAP/config/ckpt\"
tok = T5Tokenizer.from_pretrained(base_dir)
a = build_args(\"$MMGEN_ROOT/mmgen_runs/data\", \"$D\", \"$IDX\")
ds, _ = mfd_data.load_mfd_datasets(a)
idx_map = mfd_data.load_index(a)
new_toks = sorted({t for v in idx_map.values() for t in v} | {\"<T>\", \"<I>\"})
tok.add_tokens(new_toks)
cfg = T5Config.from_pretrained(base_dir)
cfg.update(dict(dropout_rate=0.0, d_model=128, d_ff=1024, num_heads=6, d_kv=64, num_layers=4, num_decoder_layers=4))
GeoCls = geo_embed.make_geo_class(r28_mfd.R28ItemMFDT5)
m = GeoCls(cfg)
m.resize_token_embeddings(len(tok))
m.install_geometry(tok, \"$TOKCK\", \"codebook\", 0.0, 0, \"geometric\", None, 1.0, 0.0, \"md\", None)
m = m.cuda()
m.install_struct(tok, \"E2\")
cat = mfd_data.Catalog(a, tok, \"cuda\")

coll = mfd_data.MFDCollator(a, tok)
n_base = len(ds.datasets[0].inter_data)
# Include full, text, and image views in batch
batch = coll([ds.datasets[0][0], ds.datasets[0][1], ds.datasets[0][n_base], ds.datasets[0][2 * n_base]])
batch = {k: v.cuda() for k, v in batch.items()}

# 1. Zero-weight identity vs vanilla ItemMFDT5
m.install_r28(cat, tok, mode=\"syn\", syn_mask_ratio=0.30, syn_alpha_mask=0.0, syn_lambda=0.0, syn_tau=0.07)
m.train()
out_z = m(**batch)
m.install_r28(cat, tok, mode=\"none\")
out_ref = m(**batch)
assert (out_z.loss - out_ref.loss).abs().item() < 1e-5, f\"Zero-weight loss diff: {out_z.loss} vs {out_ref.loss}\"
assert (out_z.logits - out_ref.logits).abs().max().item() < 1e-5, \"Zero-weight logits diff\"

# 2. Active syn forward + backward + eval identity + bake + vanilla ItemMFDT5 reload
m.install_r28(cat, tok, mode=\"syn\", syn_mask_ratio=0.30, syn_alpha_mask=0.15, syn_lambda=0.02, syn_tau=0.07)
m.train()
out = m(**batch)
assert torch.isfinite(out.loss), f\"Non-finite syn loss: {out.loss}\"
out.loss.backward()
assert m.shared.delta.grad is not None and m.shared.delta.grad.abs().sum() > 0, \"No grad on GeoEmbedding.delta\"

m.eval()
with torch.no_grad():
    before = m(**batch)
    m.bake()
    after = m(**batch)
diff = (before.logits - after.logits).abs().max().item()
assert diff < 1e-4, f\"Bake diff {diff}\"
m.__class__ = r28_mfd.R28ItemMFDT5
with tempfile.TemporaryDirectory() as td:
    m.save_pretrained(td)
    tok.save_pretrained(td)
    m2 = mfd_eval.load_mfd_model(td).cuda().eval()
    T, I = tok.convert_tokens_to_ids([\"<T>\", \"<I>\"])
    popt = P1aOpt(m2, cat, T, I)
    u, it, sc = popt.infer(batch[\"input_ids\"][:2], batch[\"attention_mask\"][:2], 20, restrict=False)
    assert len(sc) > 0 and torch.isfinite(sc).all()
print(f\"[GATE PASSED: SYN] loss={out.loss.item():.4f} bake_diff={diff:.2e} candidates={len(sc)}\", flush=True)
PY

for VAR in $VARS; do
  NAME=r28_\${VAR}
  OUT=$RUNS/syn/$D/\$NAME/seed$SEED
  mkdir -p \"\$OUT\"
  BASE=\"\$OUT/base_model\"; rm -rf \"\$BASE\"; mkdir -p \"\$BASE\"; cp $SNAP/config/ckpt/* \"\$BASE/\"
  python - <<PY
import json
p = \"\$BASE/config.json\"; c = json.load(open(p))
c.update(dropout_rate=0.1, d_model=128, d_ff=1024, num_heads=6, d_kv=64, num_layers=4, num_decoder_layers=4)
json.dump(c, open(p, \"w\"), indent=2)
PY

  if [ \"\$VAR\" = \"syn_a\" ]; then
    VFLAGS=\"--r28_mode syn --syn_mask_ratio 0.30 --syn_alpha_mask 0.15 --syn_lambda 0.02 --syn_tau 0.07\"
  elif [ \"\$VAR\" = \"syn_b\" ]; then
    VFLAGS=\"--r28_mode syn --syn_mask_ratio 0.35 --syn_alpha_mask 0.25 --syn_lambda 0.05 --syn_tau 0.07\"
  else
    echo \"Unknown VAR=\$VAR\"; exit 1
  fi

  if [ ! -f \"\$OUT/train_stats.json\" ]; then
    echo \"== Train $D \$NAME (flags: \$VFLAGS) ==\"; date
    PORT=\$((20000 + RANDOM % 20000))
    torchrun --nproc_per_node=1 --master_port=\$PORT finetune_r28.py \$VFLAGS \
      --r25_select 2 --r25_ema 0.999 \
      --geo codebook --item_enc --mfd --geo_ckpt \"$TOKCK\" \
      --geo_report \"\$OUT/geo_init.json\" --model_class plain \
      --stats_file \"\$OUT/train_stats.json\" --dataloader_num_workers 2 \
      --seed $SEED --data_path \"$MMGEN_ROOT/mmgen_runs/data\" --dataset \"$D\" \
      --output_dir \"\$OUT\" --base_model \"\$BASE\" \
      --per_device_batch_size 256 --gradient_accumulation_steps 4 \
      --learning_rate 2e-3 --epochs 400 --weight_decay 0.01 --warmup_ratio 0.01 \
      --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
      --index_file \"$IDX\" --image_index_file \"$IDX\" --tasks seqrec_mv --valid_task seqrec > \"\$OUT/train.log\" 2>&1
    tail -n 20 \"\$OUT/train.log\" || true
  fi

  for RULE in ema999hr ema999loss; do
    BEST_CKPT=$RUNS/syn/$D/\${NAME}__\${RULE}/seed$SEED
    if [ -d \"\$BEST_CKPT\" ] && [ ! -f \"\$BEST_CKPT/r28_eval_test.json\" ]; then
      python -u r27_eval_v2.py \
        --ckpt \"\$BEST_CKPT\" \
        --data_path \"$MMGEN_ROOT/mmgen_runs/data\" \
        --dataset \"$D\" --seed $SEED \
        --ref_ckpt \"/scratch/yw8866/mmgen_runs/mfd/$D/r25_sel__ema999hr/seed$SEED\" \
        --out_json \"\$BEST_CKPT/r28_eval_test.json\"
    fi
  done
done
"
echo "[DONE] $(date)"
