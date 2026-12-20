#!/bin/bash
# One round-25 training run (inside the container; docs/MFD_REPORT.md §25). Base = M exactly (§24.7: P1a at lr 2e-3 = run_r24_train.sh
# VAR=lr2e3: finetune_geo.py --mfd --geo codebook --item_enc, seqrec_mv, 256 x 4, lr 2e-3, wd 0.01, cosine, warmup_ratio 0.01, 400
# epochs, patience 10 on validation loss), run through macrec/finetune_r25.py (-> finetune_r24.py unchanged) with VAR = tokens joined by "_":
#   Mref     M's exact command (dry-run reference of the config diff; checked against round 24's r24_lr2e3 dry run)
#   sel      T1 + T4: --r25_select 2 --r25_ema 0.999:0.9999 (validation HR@10 every 2 epochs via P1a-opt, EMA weights, checkpoints
#            by validation loss / validation HR@10 for raw and EMA weights, avg5; training continues until every rule stopped)
#   cos100   T2a: cosine schedule over 100 epochs (--epochs 100; warmup_ratio stays 0.01 = 1 epoch, M: 4 epochs)
#   wu05     T2b part: warmup_ratio 0.05 (with cos100: 5 epochs of linear warmup)
#   bs2048   T2c part: gradient accumulation 8 (256 x 8 = 2,048 rows per optimizer step; M 256 x 4)
#   b2098    T2d: AdamW beta2 0.98 (--r25_adam_beta2; HF default 0.999)
#   lr1e3 lr3e3   learning rate 1e-3 / 3e-3 (M 2e-3)
#   dm256    d_model 256, d_ff 2048, 12 heads, d_kv 64 (M 128 / 1024 / 6 / 64)        l6   6 + 6 layers (M 4 + 4)
#   §25.7 ablations of F (= sel; F's rule ema999hr), each removes ONE component and keeps F's recipe (lr, EMA, rules, 400-epoch cosine):
#   noinit   no codebook init (--geo none --item_enc: standard embeddings, item-level input kept; = §24.6 noinit)
#   noitem   no item-level encoder input (--geo codebook, no --item_enc = V2-MFD; 400 epochs like F, NOT V2-MFD's own 200 cap)
#   nomv     no multi-view history (--tasks seqrec: full view only in training)
#   lr5e4    learning rate 5e-4 (the ablated models' own stable lr, §24.6; second row per ablation)
#   e.g. VAR=sel, VAR=cos100_wu05, VAR=bs2048_lr3e3, VAR=dm256_lr1e3, VAR=sel_cos100
# Env: D, VAR, SEED, M (frozen macrec/ copy), DRYRUN (0|1), SMOKE (0|1).
# -> mmgen_runs/mfd/<D>/r25_<VAR>/seed<S> (sel: also the per-rule checkpoint run dirs r25_<VAR>__<rule>/seed<S>).
# Gate: geo/gate/<D>/r25_config_diff.json runs.r25_<VAR>.ok + geo/gate/r25_smoke/<D>/r25_<VAR>/{smoke,smoke_r25}.json ok.
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
source /ext3/env.sh && conda activate py310
RUNS=$MMGEN_ROOT/mmgen_runs; REPO=$MMGEN_ROOT/mmgen; DRYRUN=${DRYRUN:-0}; SMOKE=${SMOKE:-0}
SID=1+2+2; IDX=.index_md122_a05_ep500_reassign.json
EPOCHS=400; LR=2e-3; WD=0.01; DROP=0.1; DM=128; DFF=1024; NH=6; NL=4; GA=4; WU=0.01; EXTRA=""
GEOARGS="--geo codebook --item_enc"; TASKS=seqrec_mv
for t in ${VAR//_/ }; do
  case $t in
    Mref) ;;
    sel)    EXTRA="$EXTRA --r25_select 2 --r25_ema 0.999:0.9999" ;;
    cos100) EPOCHS=100 ;;
    wu05)   WU=0.05 ;;
    bs2048) GA=8 ;;
    b2098)  EXTRA="$EXTRA --r25_adam_beta2 0.98" ;;
    lr1e3)  LR=1e-3 ;;  lr3e3) LR=3e-3 ;;  lr5e4) LR=5e-4 ;;
    noinit) GEOARGS="--geo none --item_enc" ;;
    noitem) GEOARGS="--geo codebook" ;;
    nomv)   TASKS=seqrec ;;
    dm256)  DM=256; DFF=2048; NH=12 ;;
    l6)     NL=6 ;;
    *) echo "unknown VAR token $t (VAR=$VAR)"; exit 1 ;;
  esac
done
V1=$RUNS/md/sids/v1/$D/$SID; TOKCK=$V1/tokenizer.pth
NAME=r25_$VAR; OUT=$RUNS/mfd/$D/$NAME/seed$SEED
[ "$DRYRUN" = 1 ] && { OUT=$RUNS/geo/gate/r25_dryrun/$D/$NAME; rm -rf $OUT; }
[ "$SMOKE" = 1 ] && { OUT=$RUNS/geo/gate/r25_smoke/$D/$NAME; rm -rf $OUT; }
mkdir -p $OUT
[ "$(sha256sum < $RUNS/data/$D/$D$IDX | cut -d' ' -f1)" = "$(cut -d' ' -f1 $V1/index.sha256)" ] || { echo "index != v1 ($SID)"; exit 1; }
BASE=$OUT/base_model; rm -rf $BASE; mkdir -p $BASE; cp $M/config/ckpt/* $BASE/
python - <<PY
import json
p = "$BASE/config.json"; c = json.load(open(p))
c.update(dropout_rate=$DROP, d_model=$DM, d_ff=$DFF, num_heads=$NH, d_kv=64, num_layers=$NL, num_decoder_layers=$NL)
json.dump(c, open(p, "w"), indent=2)
PY
PORT=$((20000 + RANDOM % 20000))
echo "r25 train D=$D VAR=$VAR SEED=$SEED lr=$LR epochs=$EPOCHS warmup=$WU accum=$GA d_model=$DM layers=$NL+$NL extra='$EXTRA' -> $OUT (commit $(cd $REPO && git rev-parse --short HEAD))"
if [ "$DRYRUN" != 1 ] && [ "$SMOKE" != 1 ]; then
  for f in smoke smoke_r25; do
    python -c "import json, sys; sys.exit(0 if json.load(open('$RUNS/geo/gate/r25_smoke/$D/$NAME/$f.json'))['ok'] else 1)" || { echo "R25 $f NOT PASSED ($NAME)"; exit 3; }
  done
  python -c "import json, sys; sys.exit(0 if json.load(open('$RUNS/geo/gate/$D/r25_config_diff.json'))['runs']['$NAME']['ok'] else 1)" \
    || { echo "R25 CONFIG DIFF NOT OK ($NAME)"; exit 3; }
fi
if [ ! -f $OUT/train_stats.json ]; then
cat > $OUT/run_config.json <<JSON
{"dataset":"$D","run":"$NAME","variant":"$VAR","base":"M = P1a at lr 2e-3 (§24.7)","r25_args":"$EXTRA","learning_rate":"$LR","weight_decay":$WD,
 "dropout_rate":$DROP,"d_model":$DM,"d_ff":$DFF,"num_heads":$NH,"num_layers":$NL,"sid":"$SID","geo_args":"$GEOARGS",
 "seed":$SEED,"index_file":"$IDX","v1_index_sha256":"$(cut -d' ' -f1 $V1/index.sha256)","tokenizer_ckpt":"$TOKCK",
 "entry":"finetune_r25.py","tasks":"$TASKS","per_device_batch_size":256,"gradient_accumulation_steps":$GA,"epochs":$EPOCHS,"patient":10,
 "lr_scheduler":"cosine","warmup_ratio":$WU,"max_his_len":20,"prompt_num":4,"control":"mfd/$D/r24_lr2e3/seed$SEED",
 "git_commit":"$(cd $REPO && git rev-parse HEAD)","job_id":"${SLURM_JOB_ID:-}"}
JSON
fi
cd $M
ENTRY="finetune_r25.py $EXTRA"; [ "$DRYRUN" = 1 ] && ENTRY="$ENTRY --dump_file $OUT/dryrun.json"
[ "$SMOKE" = 1 ] && ENTRY="$ENTRY --smoke_steps 5"
[ -f $OUT/train_stats.json ] || torchrun --nproc_per_node=1 --master_port=$PORT $ENTRY $GEOARGS --mfd --geo_ckpt $TOKCK \
  --geo_report $OUT/geo_init.json --model_class plain \
  --stats_file $OUT/train_stats.json --dataloader_num_workers 2 --run_config_file $OUT/run_config.json \
  --seed $SEED --data_path $RUNS/data --dataset $D --output_dir $OUT --base_model $BASE \
  --per_device_batch_size 256 --gradient_accumulation_steps $GA --learning_rate $LR --epochs $EPOCHS --weight_decay $WD \
  --warmup_ratio $WU --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
  --index_file $IDX --image_index_file $IDX --tasks $TASKS --valid_task seqrec > $OUT/train.log 2>&1
echo "done $OUT"
