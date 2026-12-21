#!/bin/bash
# Round 26b Step 2 (docs/MFD_REPORT.md §26.6): ONE SynGR paper-setting variant run, alone on its GPU. Same wrapper, SynGR snapshot and command line as
# syngr_run.sh SETTING=paper (existing run 27067763); only these differ, by flag / environment:
#   ALPHA  --alpha (existing 0.003)          TFV  447 | 445 (445: /scratch/yw8866/envs/syngr_tf445 first on PYTHONPATH)
# Env: D SEED SET ALPHA TFV -> run dir syngr/<D>/<SET><TFV>/seed<SEED>. 5-step gate first (alpha and version asserted). Resumes from the last complete
# checkpoint when resubmitted.
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 8
#SBATCH --mem=96GB
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_syngr
#SBATCH --output=/scratch/yw8866/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
: "${D:?}" "${SEED:?}" "${SET:?}" "${ALPHA:?}" "${TFV:?}"
REPO=/scratch/yw8866/mmgen; R=/scratch/yw8866/mmgen_runs; RUN=$SET$TFV
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3   # always :ro
SECRETS=$HOME/.config/mmgen/secrets.sh
if [ -f "$SECRETS" ]; then source "$SECRETS"; fi
if [ -z "${WANDB_API_KEY:-}" ] && [ ! -f "$HOME/.netrc" ]; then export WANDB_MODE=offline; fi
export WANDB_PROJECT=mmgen-syngr WANDB_DIR=$R/wandb HF_HOME=/scratch/yw8866/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=/scratch/yw8866/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR" $WANDB_DIR
SG=$TMPDIR/SynGR; cp -r $REPO/third_party/SynGR $SG; cp $REPO/third_party/SynGR.COMMIT $SG/SYNGR_COMMIT
W=$TMPDIR/syngr_wrap; cp -r $REPO/third_party/syngr_wrap $W
case $TFV in 445) export SYNGR_PP=/scratch/yw8866/envs/syngr_tf445 SYNGR_TF_EXPECT=4.45.0 ;; 447) export SYNGR_PP="" SYNGR_TF_EXPECT=4.47.0 ;; *) exit 2 ;; esac
export SYNGR_SPLIT=1
LOGD=$R/logs/syngr_$SLURM_JOB_ID; mkdir -p $LOGD
echo "job $SLURM_JOB_ID on $(hostname) RUNS=$D:$SEED:$SET:$TFV ALPHA=$ALPHA commit $(cd $REPO && git rev-parse --short HEAD) syngr $(cat $SG/SYNGR_COMMIT)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > $LOGD/gpu_util.csv &
train() {   # out, extra flags
  singularity exec --nv --bind /scratch/yw8866 --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "
  source /ext3/env.sh && conda activate py310 && export PYTHONPATH=$SYNGR_PP && cd $SG && python -u $W/syngr_train.py $2 --snap_every 2 --seed $SEED --data_path $R/data --dataset $D --output_dir $1 \
    --per_device_batch_size 256 --gradient_accumulation_steps 4 --learning_rate 5e-4 --epochs 200 --weight_decay 0.01 \
    --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
    --index_file .index_lemb_syngr.json --image_index_file .index_vitemb_syngr.json \
    --tasks seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg --fp16 --alpha $ALPHA --mask_ratio 0.3 --temperature 0.07 --valid_task seqrec" >> $1/train.log 2>&1
}
OUT=$R/syngr/$D/$RUN/seed$SEED; G=$R/syngr/gate/$RUN/$D
if [ -f $OUT/model.safetensors ] && [ -f $OUT/trainer_state.json ]; then echo "already trained"; exit 0; fi
mkdir -p $OUT $G
LAST=$(for c in $OUT/checkpoint-*/wrap_state.pt; do if [ -f "$c" ]; then d=${c%/wrap_state.pt}; echo "${d##*-} $d"; fi; done | sort -n | tail -1 | cut -d' ' -f2-)
if [ -z "$LAST" ]; then
  train $G "--smoke_steps 5" || true
  python3 -c "
import json; r=json.load(open('$G/smoke.json')); print('gate', {k:r[k] for k in ('ok','transformers','alpha','effective_batch','mask_ratio','unimodal_present','sec_per_step','losses')})
assert r['ok'] and r['transformers']=='$SYNGR_TF_EXPECT' and float(r['alpha'])==float('$ALPHA') and r['effective_batch']==1024"
  RES=""
else RES="--resume_from_checkpoint $LAST"; echo "resume from $LAST"; fi
printf '{"dataset":"%s","seed":%s,"setting":"%s","transformers":"%s","per_device_batch":256,"grad_accum":4,"alpha":%s,"job":"%s","repo_commit":"%s","resume":"%s"}\n' \
  $D $SEED $SET $SYNGR_TF_EXPECT $ALPHA $SLURM_JOB_ID "$(cd $REPO && git rev-parse HEAD)" "$RES" > $OUT/run_cmd.json
RC=0; train $OUT "$RES" || RC=$?
if [ $RC = 75 ]; then echo "PARTIAL: resubmit to resume"; exit 0; fi
echo "exit $RC"; exit $RC
