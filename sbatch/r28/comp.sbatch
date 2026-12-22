#!/bin/bash
# Round 28 Track 2 (Isolated Direction 2): MD-MFD-Comp
# Exposure-Bias-Free Composite-Score Hard-Negative Ranking on exact MD-MFD.
# Submit: sbatch --job-name=r28_comp_Inst --export=ALL,D=Instruments sbatch/r28/comp.sbatch
#SBATCH --account=torch_pr_69_tandon_priority
#SBATCH --partition=a100_tandon,h100_tandon,l40s_public
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=r28_comp
#SBATCH --output=/scratch/%u/mmgen_runs/r28/logs/%x_%j.out

set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen
RUNS="${R28_RUNS:-$MMGEN_ROOT/mmgen_runs/r28}"
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3
export USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 WANDB_MODE=offline
export HF_HOME=$MMGEN_ROOT/hf_cache
export TRITON_CACHE_DIR=$MMGEN_ROOT/tmp/triton_$SLURM_JOB_ID
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RUNS/comp/$D" "$RUNS/logs"
SNAP=$TMPDIR/macrec; cp -r "$REPO/macrec" "$SNAP"
SEED=${SEED:-42}
VARS=${VARS:-"comp_a comp_b"}

TOKCK=/scratch/yw8866/mmgen_runs/md/$D/tok/a05_122/final.pth
IDX=.index_md122_a05_ep500_reassign.json

echo "job $SLURM_JOB_ID on $(hostname) D=$D VARS=\"$VARS\" SEED=$SEED commit $(cd $REPO && git rev-parse --short HEAD) $(date)"
singularity exec --nv --bind "$MMGEN_ROOT" --bind /scratch/yw8866:/scratch/yw8866:ro --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/env.sh && conda activate py310
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $SNAP

echo \"== Gate check (R28 Direction 2: MD-MFD-Comp) ==\"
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
raw_ex = [ds.datasets[0][i] for i in range(6)]
batch = coll(raw_ex)
batch = {k: v.cuda() for k, v in batch.items()}

# 1. Verify O(log N) target item lookup recovers exact item IDs 100%
m.install_r28(cat, tok, mode=\"comp\", comp_m_cross=3, comp_m_sib=1, comp_lambda=0.0)
lab = batch[\"labels\"]
rec_items = m._lookup_gt_items(lab[:, 0, 0], lab[:, 0, 2], lab[:, 0, 3], lab[:, 1, 2], lab[:, 1, 3])
true_items = torch.tensor([x[\"labels\"] for x in raw_ex], device=\"cuda\")
assert torch.equal(rec_items, true_items), f\"Item lookup mismatch: {rec_items} vs {true_items}\"

# 2. Zero-weight identity vs vanilla ItemMFDT5
m.train()
out_z = m(**batch)
m.install_r28(cat, tok, mode=\"none\")
out_ref = m(**batch)
assert (out_z.loss - out_ref.loss).abs().item() < 1e-5, f\"Zero-weight loss diff: {out_z.loss} vs {out_ref.loss}\"

# 3. Active comp forward + backward + bake + exact P1aOpt score consistency check
m.install_r28(cat, tok, mode=\"comp\", comp_m_cross=3, comp_m_sib=1, comp_lambda=0.12, comp_margin=0.20, comp_tau=1.0)
m.train()
out = m(**batch)
assert torch.isfinite(out.loss) and out.loss.item() > out_ref.loss.item(), f\"Bad comp loss: {out.loss}\"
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
    # Check exact agreement between training S_pos formula and P1aOpt(K=nF, restrict=False)
    u, it, sc = popt.infer(batch[\"input_ids\"][:2], batch[\"attention_mask\"][:2], cat.nF, restrict=False)
    lg = after.logits[:2]
    lp0 = lg[:, 0, 0].float().log_softmax(-1)
    lpt0, lpt1 = lg[:, 0, 2].float().log_softmax(-1), lg[:, 0, 3].float().log_softmax(-1)
    lpv0, lpv1 = lg[:, 1, 2].float().log_softmax(-1), lg[:, 1, 3].float().log_softmax(-1)
    for b in range(2):
        s_tr = (lp0[b, lab[b, 0, 0]] + 0.5 * (lpt0[b, lab[b, 0, 2]] + lpt1[b, lab[b, 0, 3]])
                + 0.5 * (lpv0[b, lab[b, 1, 2]] + lpv1[b, lab[b, 1, 3]])).item()
        mask_hit = (u == b) & (it == true_items[b])
        assert mask_hit.sum().item() == 1
        s_inf = sc[mask_hit].item()
        assert abs(s_tr - s_inf) < 1e-4, f\"Composite score mismatch: {s_tr} vs {s_inf}\"
print(f\"[GATE PASSED: COMP] loss={out.loss.item():.4f} (ce={out_ref.loss.item():.4f}) bake_diff={diff:.2e} exact_s_match=OK\", flush=True)
PY

for VAR in $VARS; do
  NAME=r28_\${VAR}
  OUT=$RUNS/comp/$D/\$NAME/seed$SEED
  mkdir -p \"\$OUT\"
  BASE=\"\$OUT/base_model\"; rm -rf \"\$BASE\"; mkdir -p \"\$BASE\"; cp $SNAP/config/ckpt/* \"\$BASE/\"
  python - <<PY
import json
p = \"\$BASE/config.json\"; c = json.load(open(p))
c.update(dropout_rate=0.1, d_model=128, d_ff=1024, num_heads=6, d_kv=64, num_layers=4, num_decoder_layers=4)
json.dump(c, open(p, \"w\"), indent=2)
PY

  if [ \"\$VAR\" = \"comp_a\" ]; then
    VFLAGS=\"--r28_mode comp --comp_m_cross 3 --comp_m_sib 1 --comp_lambda 0.12 --comp_margin 0.20 --comp_tau 1.0\"
  elif [ \"\$VAR\" = \"comp_b\" ]; then
    VFLAGS=\"--r28_mode comp --comp_m_cross 5 --comp_m_sib 1 --comp_lambda 0.25 --comp_margin 0.30 --comp_tau 0.8\"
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
    BEST_CKPT=$RUNS/comp/$D/\${NAME}__\${RULE}/seed$SEED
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
