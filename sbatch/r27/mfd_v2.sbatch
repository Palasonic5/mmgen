#!/bin/bash
# Round 27 (Core Method Iteration): MD-MFD-v2 (Level-Scoped 256-Way Softmax + Modality-Gated Item Encoder + Per-Item Modality Dropout).
# Runs 5-step smoke gate first, then trains VAR=lss and VAR=lss_mgate on dataset D (seed 42), then evaluates on test + latency.
# Submit: sbatch --export=ALL,D=Instruments sbatch/r27/mfd_v2.sbatch
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=r27_mfd_v2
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
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" "$RUNS/mfd_v2/$D" "$RUNS/logs"
SNAP=$TMPDIR/macrec; cp -r "$REPO/macrec" "$SNAP"
SEED=${SEED:-42}
VARS=${VARS:-"lss lss_mgate"}

V1=$MMGEN_ROOT/mmgen_runs/md/sids/v1/$D/1+2+2
TOKCK=$V1/tokenizer.pth
IDX=.index_md122_a05_ep500_reassign.json

echo "job $SLURM_JOB_ID on $(hostname) D=$D VARS=\"$VARS\" SEED=$SEED commit $(cd $REPO && git rev-parse --short HEAD) $(date)"
singularity exec --nv --bind "$MMGEN_ROOT" --bind /scratch/yw8866:/scratch/yw8866:ro --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SNAP

# Built-in quick gate: verify LSS + MGate forward, backward, bake(), reload, and P1aOpt(restrict=True)
echo \"== Gate check (LSS + MGate) ==\"
python -u - << \"PY\"
import argparse, tempfile, torch
from transformers import T5Config, T5Tokenizer
import enc_struct, geo_embed, mfd_data, r27_mfd_v2
from r23_p1aopt import P1aOpt

base_dir = \"$SNAP/config/ckpt\"
tok = T5Tokenizer.from_pretrained(base_dir)
a = argparse.Namespace(data_path=\"$MMGEN_ROOT/mmgen_runs/data\", dataset=\"$D\", index_file=\"$IDX\",
                       image_index_file=\"$IDX\", max_his_len=20, tasks=\"seqrec_mv\", prompt_num=4)
ds, _ = mfd_data.load_mfd_datasets(a)
# Add new tokens as finetune_mfd does
idx_map = mfd_data.load_index(a)
new_toks = sorted({t for v in idx_map.values() for t in v} | {\"<T>\", \"<I>\"})
tok.add_tokens(new_toks)
cfg = T5Config.from_pretrained(base_dir)
cfg.update(dropout_rate=0.1, d_model=128, d_ff=1024, num_heads=6, d_kv=64, num_layers=4, num_decoder_layers=4)
GeoCls = geo_embed.make_geo_class(r27_mfd_v2.LSSItemMFDT5)
m = GeoCls(cfg).cuda()
m.resize_token_embeddings(len(tok))
m.install_geometry(tok, \"$TOKCK\", \"codebook\", 0.0, 0, \"geometric\", None, 1.0, 0.0, \"md\", None)
m.r27_mgate = True; m.r27_mod_drop = 0.15
m.install_struct(tok, \"E2\")
cat = mfd_data.Catalog(a, tok, \"cuda\")
m.install_lss(cat, True, True, 0.15)
coll = mfd_data.MFDCollator(a, tok)
batch = coll([ds.datasets[0][i] for i in range(8)])
batch = {k: v.cuda() for k, v in batch.items()}
m.train()
out = m(**batch)
assert torch.isfinite(out.loss), f\"Non-finite loss: {out.loss}\"
out.loss.backward()
assert m.struct.mod_gate.weight.grad is not None and m.struct.mod_gate.weight.grad.abs().sum() > 0, \"No gate grad!\"
m.eval()
with torch.no_grad():
    before = m(input_ids=batch[\"input_ids\"], attention_mask=batch[\"attention_mask\"], decoder_input_ids=batch[\"decoder_input_ids\"]).logits
    m.bake()
    after = m(input_ids=batch[\"input_ids\"], attention_mask=batch[\"attention_mask\"], decoder_input_ids=batch[\"decoder_input_ids\"]).logits
diff = (before - after).abs().max().item()
assert diff < 1e-4, f\"Bake diff {diff}\"
m.__class__ = r27_mfd_v2.LSSItemMFDT5
with tempfile.TemporaryDirectory() as td:
    m.save_pretrained(td)
    tok.save_pretrained(td)
    m2 = r27_mfd_v2.LSSItemMFDT5.from_pretrained(td).cuda().eval()
    T, I = tok.convert_tokens_to_ids([\"<T>\", \"<I>\"])
    popt = P1aOpt(m2, cat, T, I)
    u, it, sc = popt.infer(batch[\"input_ids\"][:2], batch[\"attention_mask\"][:2], 20, restrict=True)
    assert len(sc) > 0 and torch.isfinite(sc).all()
print(f\"[GATE PASSED] loss={out.loss.item():.4f} bake_diff={diff:.2e} candidates={len(sc)}\", flush=True)
PY

for VAR in $VARS; do
  NAME=r27_\${VAR}
  OUT=$RUNS/mfd_v2/$D/\$NAME/seed$SEED
  mkdir -p \"\$OUT\"
  BASE=\"\$OUT/base_model\"; rm -rf \"\$BASE\"; mkdir -p \"\$BASE\"; cp $SNAP/config/ckpt/* \"\$BASE/\"
  python - <<PY
import json
p = \"\$BASE/config.json\"; c = json.load(open(p))
c.update(dropout_rate=0.1, d_model=128, d_ff=1024, num_heads=6, d_kv=64, num_layers=4, num_decoder_layers=4)
json.dump(c, open(p, \"w\"), indent=2)
PY

  VFLAGS=\"--r27_lss\"
  if [ \"\$VAR\" = \"lss_mgate\" ]; then
    VFLAGS=\"--r27_lss --r27_mgate --r27_mod_drop 0.15\"
  fi

  if [ ! -f \"\$OUT/train_stats.json\" ]; then
    echo \"== Train $D \$NAME (flags: \$VFLAGS) ==\"; date
    PORT=\$((20000 + RANDOM % 20000))
    torchrun --nproc_per_node=1 --master_port=\$PORT finetune_r27.py \$VFLAGS \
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

  # Evaluate the EMA-HR checkpoint (exact MD-MFD selection rule: __ema999hr) on valid + test + latency vs frozen MD-MFD
  BEST_CKPT=$RUNS/mfd_v2/$D/\${NAME}__ema999hr/seed$SEED
  if [ -d \"\$BEST_CKPT\" ]; then
    python -u r27_eval_v2.py \
      --ckpt \"\$BEST_CKPT\" \
      --data_path \"$MMGEN_ROOT/mmgen_runs/data\" \
      --dataset \"$D\" --seed $SEED \
      --ref_ckpt \"/scratch/yw8866/mmgen_runs/mfd/$D/r25_sel__ema999hr/seed$SEED\" \
      --out_json \"\$BEST_CKPT/r27_eval_test.json\"
  fi
done
"
echo "[DONE] $(date)"
