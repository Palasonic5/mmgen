#!/bin/bash
# One baseline run (inside the container). Env: D (Instruments|Arts|Games), B (tiger_text|tiger_image|tiger_fnorm|tiger_fnormj|tiger_fnormj_ep500|tiger_fraw|tiger_feattn|mql|mqltext|mqlimage|mdmt122|mdmv122|md*|
# macrec|macrecpaper), SEED, STAGE (train|eval|all; default all), NW (dataloader workers; default 2). Fine-tune with MACRec's trainer, then evaluate valid+test with trie beam
# search (20 beams), single lists and (C/D) the MQL4GRec/MACRec merge (ensemble.py).
set -euo pipefail
source /ext3/env.sh && conda activate py310
REPO=/scratch/yw8866/mmgen; M=${MACREC_DIR:-$REPO/macrec}   # MACREC_DIR: a frozen copy of macrec/ made at job start
DATA=/scratch/yw8866/mmgen_runs/data/
# DRYRUN=1: the exact training command through macrec/config_dryrun.py, which stops before trainer.train() and dumps
# the resolved args, TrainingArguments and model config to $OUT/dryrun.json; $OUT is a scratch dir (the real run dir
# is never touched). Used for the config diff against C (docs/PLUGIN_REPORT.md §2).
DRYRUN=${DRYRUN:-0}
# GEOARGS + OUTROOT (docs/MFD_REPORT.md §17 Part 3): same run through finetune_geo.py (codebook-initialised code embeddings),
# run dir $OUTROOT/seed$SEED (dry run: $OUTROOT/dryrun); everything else unchanged.
GEOARGS=${GEOARGS:-}; OUTROOT=${OUTROOT:-}
if [ -n "$OUTROOT" ]; then
  OUT=$OUTROOT/seed$SEED; [ "$DRYRUN" = 1 ] && { OUT=$OUTROOT/dryrun; rm -rf $OUT; }; mkdir -p $OUT/eval/valid $OUT/eval/test
elif [ "$DRYRUN" = 1 ]; then OUT=/scratch/yw8866/mmgen_runs/plugin/dryrun/$D/$B/seed$SEED; rm -rf $OUT; mkdir -p $OUT
else OUT=/scratch/yw8866/mmgen_runs/baselines/$D/$B/seed$SEED; mkdir -p $OUT/eval/valid $OUT/eval/test; fi
PORT=$((20000 + RANDOM % 20000))
STAGE=${STAGE:-all}; NW=${NW:-2}

# Effective batch = per_device x 2 GPUs x grad_accum 2 in both repos' launchers (torchrun --nproc_per_node=2,
# utils.py default gradient_accumulation_steps=2). On 1 GPU we keep it with grad_accum 4.
case $B in
  tiger_text)  IDX=.index_lemb_tiger.json;   IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  tiger_image) IDX=.index_vitemb_tiger.json; IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  # E early-fusion TIGER: identical to A/B except the tokenizer input (concat of L2-normed / raw text+image)
  tiger_fnorm) IDX=.index_fnorm_tiger.json;  IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  # Controls (2026-10-30). C's tokenizer with seqrec only, TIGER settings (one SID per run):
  mqltext)     IDX=.index_lemb_mql.json;   IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  mqlimage)    IDX=.index_vitemb_mql.json; IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  # MD 1+2+2 v1 SID with C-style multi-task training (macrec/md_mt_data.py), one SID sequence, C's settings
  mdmt122)     IDX=.index_md122_a05_ep500_reassign.json; IIDX=$IDX
               TASKS=seqrec,mdshared,mdtext,mdimage,mdtrans; TESTS=seqrec; MC=plain; BS=256; LR=5e-4 ;;
  # MD 1+2+2 v1 SID + multi-view history augmentation (macrec/mv_aug_data.py; MFD report Part C), chain decoder
  mdmv122)     IDX=.index_md122_a05_ep500_reassign.json; IIDX=$IDX; TASKS=seqrec_mv; TESTS=seqrec; MC=plain; BS=256; LR=5e-4 ;;
  # MD-RQ-VAE + chain decoder (Part 3): SID [shared, text chain, image chain] as one sequence, TIGER settings
  md*)         IDX=.index_$B.json;          IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  tiger_fnormj) IDX=.index_fnormj_tiger.json; IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256; LR=5e-4 ;;
  tiger_fnormj_ep500) IDX=.index_fnormj_ep500_tiger.json; IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256; LR=5e-4 ;;
  tiger_fraw)  IDX=.index_fraw_tiger.json;   IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;
  tiger_feattn) IDX=.index_feattn_tiger.json; IIDX=$IDX; TASKS=seqrec; TESTS=seqrec; MC=plain; BS=256;  LR=5e-4 ;;   # §25.10 E-attn = E-raw's line, new index
  mql)         IDX=.index_lemb_mql.json; IIDX=.index_vitemb_mql.json
               TASKS=seqrec,seqimage,item2image,image2item,fusionseqrec; TESTS="seqrec seqimage"; MC=plain; BS=256; LR=5e-4 ;;
  # Plug-in (docs/PLUGIN_REPORT.md): MD v1 SID split into a text view [f t..] and an image view [f i..] used as C's two
  # modality SIDs (macrec/cross_index/plugin_views.py); everything else = mql. plug122/plug133 = main (f is <a_k> /
  # <A_k>), plug122s/plug133s = shared-f (<s_k> in both views).
  plug122|plug122s|plug133|plug133s) IDX=.index_${B}_text.json; IIDX=.index_${B}_image.json
               TASKS=seqrec,seqimage,item2image,image2item,fusionseqrec; TESTS="seqrec seqimage"; MC=plain; BS=256; LR=5e-4 ;;
  # Round 27 (MFD_REPORT §27): MusicRec-style tokenizer (content only, our reimplementation) in the plug-in setting = the plug-in's line, new index
  musicrec)    IDX=.index_musicrec_text.json; IIDX=.index_musicrec_image.json
               TASKS=seqrec,seqimage,item2image,image2item,fusionseqrec; TESTS="seqrec seqimage"; MC=plain; BS=256; LR=5e-4 ;;
  # Round 26 T1: SynGR (third_party/SynGR, target domain only), EVALUATION ONLY here (trained by sbatch/syngr/syngr_run.sh through
  # third_party/syngr_wrap/syngr_train.py); OUTROOT=mmgen_runs/syngr/<D>/<SETTING><TFV> (own rule) or .../seed<S>/snaps/ep<EEE> (snapshots).
  syngr)       IDX=.index_lemb_syngr.json; IIDX=.index_vitemb_syngr.json
               TASKS=seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg; TESTS="seqrec seqimage"; MC=plain; BS=2048; LR=5e-4
               [ "$STAGE" = eval ] || { echo "B=syngr: evaluation only (STAGE=eval); train with sbatch/syngr/syngr_run.sh"; exit 2; } ;;
  macrec|macrecpaper) IDX=.index_lemb_$B.json; IIDX=.index_vitemb_$B.json
               TASKS=seqrec,seqimage,item2image,image2item,seqimage2item,seqitem2image; TESTS="seqrec seqimage"
               MC=contrastive; BS=1024; LR=1e-3 ;;
esac
# §24 baseline tuning (docs/MFD_REPORT.md §24.4): LR_OVERRIDE / BS_OVERRIDE change only the learning rate / per-device batch, used with
# OUTROOT=mmgen_runs/baselines_tuned/... (the frozen baselines/ runs are never touched); unset = the baseline's own settings.
LR=${LR_OVERRIDE:-$LR}; BS=${BS_OVERRIDE:-$BS}
# §25.7 (chain under F's recipe): EPOCHS_OVERRIDE = length of the cosine schedule (F: 400); unset = 200 as always.
EPOCHS=${EPOCHS_OVERRIDE:-200}
# run_config.json: written BEFORE training; finetune_ext adds every resolved argument + the T5 config.
# (config.json in $OUT is the HF model config, overwritten on every save.) Eval stage: config_eval.json.
CFG=$OUT/run_config.json; [ "$STAGE" = eval ] && CFG=$OUT/config_eval.json
[ "$STAGE" != eval ] && [ -f $OUT/train_stats.json ] && CFG=$OUT/config_rerun.json   # never clobber a finished run's config
cat > $CFG <<EOF
{"dataset":"$D","baseline":"$B","seed":$SEED,"index_file":"$IDX","image_index_file":"$IIDX","tasks":"$TASKS",
 "test_tasks":"$TESTS","model_class":"$MC","per_device_batch_size":$BS,"gradient_accumulation_steps":4,
 "effective_batch":$((BS*4)),"learning_rate":"$LR","weight_decay":0.01,"epochs":$EPOCHS,"patient":10,
 "lr_scheduler":"cosine","warmup_ratio":0.01,"max_his_len":20,"prompt_num":4,"num_beams":20,
 "dataloader_num_workers":$NW,"tokenizer_dir":"/scratch/yw8866/mmgen_runs/baselines/$D/tok","git_commit":"$(cd $REPO && git rev-parse HEAD)","job_id":"${SLURM_JOB_ID:-}"}
EOF
cd $M
if [ "$STAGE" != eval ] && [ ! -f $OUT/train_stats.json ]; then
  echo "== train $D $B seed $SEED"; date
  ENTRY="finetune_ext.py"; [ "$DRYRUN" = 1 ] && ENTRY="config_dryrun.py --dump_file $OUT/dryrun.json"
  [ -n "${SMOKE_STEPS:-}" ] && ENTRY="baseline_smoke.py --smoke_steps $SMOKE_STEPS"   # gate: N real optimizer steps, then exit
  # §25.6 fairness control: CEMA_ARGS runs the SAME command through macrec/finetune_cema.py (EMA + rule checkpoints + EMA snapshots;
  # the baseline's training itself unchanged). Empty (default) = unchanged command.
  if [ -n "${CEMA_ARGS:-}" ]; then ENTRY="finetune_cema.py $CEMA_ARGS"; [ -n "${SMOKE_STEPS:-}" ] && ENTRY="$ENTRY --smoke_steps $SMOKE_STEPS"; fi
  if [ -n "$GEOARGS" ]; then
    ENTRY="finetune_geo.py"; [ "$DRYRUN" = 1 ] && ENTRY="geo_dryrun.py --dump_file $OUT/dryrun.json"
    ENTRY="$ENTRY $GEOARGS --geo_report $OUT/geo_init.json"
  fi
  torchrun --nproc_per_node=1 --master_port=$PORT $ENTRY --model_class $MC --stats_file $OUT/train_stats.json --dataloader_num_workers $NW \
    --run_config_file $CFG \
    --seed $SEED --data_path $DATA --dataset $D --output_dir $OUT --base_model ./config/ckpt \
    --per_device_batch_size $BS --gradient_accumulation_steps 4 --learning_rate $LR --epochs $EPOCHS --weight_decay 0.01 \
    --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
    --index_file $IDX --image_index_file $IIDX --tasks $TASKS --valid_task seqrec > $OUT/train.log 2>&1
fi
[ "$STAGE" = train ] || [ "$DRYRUN" = 1 ] && exit 0
for SPLIT in ${SPLITS:-valid test}; do   # SPLITS (§25.6): e.g. "valid" for EMA snapshots; default unchanged
  for T in $TESTS; do
    if [ ! -f $OUT/eval/$SPLIT/results_${T}_20.json ]; then
      echo "== eval $SPLIT $T"; date
      torchrun --nproc_per_node=1 --master_port=$((PORT+1)) eval_split.py --split $SPLIT --ckpt_path $OUT \
        --data_path $DATA --dataset $D --test_batch_size 64 --num_beams 20 --index_file $IDX --image_index_file $IIDX \
        --test_task $T --results_file $OUT/eval/$SPLIT/results_${T}_20.json --save_file $OUT/eval/$SPLIT/save_${T}_20.json \
        --stats_file $OUT/eval/$SPLIT/cost_${T}.json --filter_items > $OUT/eval/$SPLIT/eval_${T}.log 2>&1
    fi
  done
  if [ "$TESTS" = "seqrec seqimage" ]; then
    S=$(python -c "import time; print(time.time())")
    python ensemble.py --output_dir $OUT/eval/$SPLIT --dataset $D --data_path $DATA --index_file $IDX \
      --image_index_file $IIDX --num_beams 20 > $OUT/eval/$SPLIT/ensemble.log 2>&1
    python -c "import time, json; json.dump({'merge_seconds': time.time() - $S}, open('$OUT/eval/$SPLIT/cost_merge.json', 'w'))"
  fi
done
[ "${NO_SUMMARY:-0}" = 1 ] || python $REPO/sbatch/tools/summarize_run.py $OUT
