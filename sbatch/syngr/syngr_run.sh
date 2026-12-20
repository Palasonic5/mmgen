#!/bin/bash
# Round 26 T1: one SynGR fine-tuning run (inside the container), target domain only = SynGR's script/finetune.sh WITHOUT
# --load_model_name (no pre-trained checkpoint, no source-domain stage). Everything else as shipped: tasks, lr 5e-4, 200 epochs,
# wd 0.01, per-device batch 2048, early stopping patience 10 on validation (seqrec) loss, prompt_num 4, max_his_len 20, fp16, alpha 0.1,
# mask_ratio 0.3, temperature 0.07. Shipped launch = torchrun 2 GPUs x 2048 x grad-accum 2 (utils.py default) = 8,192 per step;
# here 1 GPU x 2048 x grad-accum 4 = 8,192 (transformers 4.45 averages over accumulation steps, so the update is the same).
# 2026-12-17 (user): two settings, both target domain only, code-level behaviour (pad-as-mask, pooling, loss scope) NOT changed:
#   SETTING=code   the shipped script: per-device 2048 x accum 4 (= 2 GPUs x 2048 x 2 = 8,192 per step), alpha 0.1
#   SETTING=paper  what the paper states: batch 1,024 (256 x accum 4, our baselines' 1-GPU convention), lambda (alpha) 0.003 (its best value,
#                  reported on Games); the rest is the code's (lr 5e-4 and wd 0.01 inside its grids, warmup 0.01, mask ratio 0.3 in its best
#                  range, tau 0.07 fixed, 200 epochs, early stopping), as the paper gives no other chosen value
#   TFV=447 (default) our transformers 4.47 (fair comparison with our baselines); TFV=445 SynGR's README pin
# Run dir mmgen_runs/syngr/<D>/<SETTING><TFV>/seed<S>. Env: D, SEED, SG (snapshot of third_party/SynGR), W (snapshot of
# third_party/syngr_wrap), SMOKE (0 = full run; N = N steps, gate).
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
: "${D:?}" "${SEED:?}" "${SG:?}" "${W:?}"
DATA=$MMGEN_ROOT/mmgen_runs/data
SETTING=${SETTING:-code}; TFV=${TFV:-447}; RUN=$SETTING$TFV
case $SETTING in code) BS=2048; ALPHA=0.1; SPLIT=4 ;; paper) BS=256; ALPHA=0.003; SPLIT=1 ;; *) echo "SETTING code|paper"; exit 2 ;; esac
if [ "$TFV" = 445 ]; then export PYTHONPATH=$MMGEN_ROOT/envs/syngr_tf445 SYNGR_TF_EXPECT=4.45.0   # README pin, before the overlay's 4.47
else export SYNGR_TF_EXPECT=4.47.0; fi
export SYNGR_SPLIT=$SPLIT     # code setting: 2,048 per pass needs > 80 GB; 4 chunks with the same summed gradient (syngr_train.py training_step)
SMOKE=${SMOKE:-0}
if [ "$SMOKE" != 0 ]; then OUT=$MMGEN_ROOT/mmgen_runs/syngr/gate/$RUN/$D; rm -rf $OUT; EXTRA="--smoke_steps $SMOKE"
else OUT=$MMGEN_ROOT/mmgen_runs/syngr/$D/$RUN/seed$SEED; EXTRA=""; fi
mkdir -p $OUT
# resume only from COMPLETE checkpoints (wrap_state.pt is written last); newest = highest step
RESUME=""
LAST=$(for c in $OUT/checkpoint-*/wrap_state.pt; do if [ -f "$c" ]; then d=${c%/wrap_state.pt}; echo "${d##*-} $d"; fi; done | sort -n | tail -1 | cut -d' ' -f2-)
if [ "$SMOKE" = 0 ] && [ -f $OUT/model.safetensors ] && [ -f $OUT/trainer_state.json ]; then echo "$D seed $SEED already trained"; exit 0; fi
if [ "$SMOKE" = 0 ] && [ -n "$LAST" ]; then RESUME="--resume_from_checkpoint $LAST"; echo "resume from $LAST"; fi
cat > $OUT/run_cmd.json <<J
{"dataset":"$D","seed":$SEED,"setting":"$SETTING","transformers_pin":"$TFV","per_device_batch":$BS,"grad_accum":4,"split":$SPLIT,"alpha":$ALPHA,"syngr_commit":"$(cat $SG/SYNGR_COMMIT)","wrapper":"third_party/syngr_wrap/syngr_train.py","job":"${SLURM_JOB_ID:-}",
 "repo_commit":"$(cd $MMGEN_ROOT/mmgen && git rev-parse HEAD)","pythonpath":"${PYTHONPATH:-}","resume":"$RESUME"}
J
cd $SG
RC=0
python -u $W/syngr_train.py $EXTRA --snap_every ${SNAP_EVERY:-2} --seed $SEED --data_path $DATA --dataset $D --output_dir $OUT \
  --per_device_batch_size $BS --gradient_accumulation_steps 4 --learning_rate 5e-4 --epochs 200 --weight_decay 0.01 \
  --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
  --index_file .index_lemb_syngr.json --image_index_file .index_vitemb_syngr.json \
  --tasks seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg --fp16 --alpha $ALPHA --mask_ratio 0.3 --temperature 0.07 \
  --valid_task seqrec $RESUME >> $OUT/train.log 2>&1 || RC=$?
if [ $RC = 75 ]; then echo "PARTIAL $D seed $SEED: clean stop before the time limit, the next part resumes"; exit 0; fi
[ $RC = 0 ] || exit $RC
if [ "$SMOKE" != 0 ] && [ "${RESUME_TEST:-1}" = 1 ]; then   # on the real GPU with fp16; reported, never blocks the training
  python -u $W/resume_test.py --sg $SG --wrap $W --out $OUT/resume_test --data $DATA --dataset $D --fp16 > $OUT/resume_test.log 2>&1 || true
  tail -1 $OUT/resume_test.log
fi
echo "done $D seed $SEED"
