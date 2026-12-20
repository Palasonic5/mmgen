#!/bin/bash
# §25.10 E-attn tokenizer (docs/MFD_REPORT.md): E's tokenizer command (sbatch/baselines/tokenizers.sh, E block: main_single.py 3 x 256,
# sk 0, batch 2048, 500 epochs, eval_step 2, best_collision_model.pth, generate_indices_tiger.py) with main_eattn.py / the E-attn model.
# Input = E-raw's file <D>.emb-fused-raw.npy (concat of raw LLaMA-7B text + CLIP ViT-L/14 image); --text_dim from the LLaMA file.
#   MODE=gate  D="Arts Instruments Games": 5 real optimizer steps (main_eattn.py --smoke_steps 5) + tools/eattn_tok_diff.py vs E-raw per
#              dataset -> mmgen_runs/e_attn/gate/<D>/; exit 1 unless every dataset passes
#   MODE=train D=...: trainings concurrently (one GPU), each refuses to start unless its gate passed; then SIDs ->
#              $DATA/<D>/<D>.index_feattn_tiger.json (index file read by run_baseline.sh B=tiger_feattn) and a frozen copy
#              mmgen_runs/e_attn/<D>/index.json + index.sha256 + sid_stats.json; then tools/eattn_diag.py (diagnostics)
# Frozen copy of macrec/cross_index at job start. MODE=train D=<subset> retrains only those; diagnostics always on all 3 (DIAG_D).
#SBATCH --account=torch_pr_69_tandon_advanced
#SBATCH --partition=a100_tandon,h100_tandon,h200_tandon
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 12
#SBATCH --mem=96GB
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --job-name=mmgen_eattn_tok
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
module purge
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
REPO=$MMGEN_ROOT/mmgen; RUNS=$MMGEN_ROOT/mmgen_runs; DATA=$RUNS/data
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVERLAY=$MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3   # always :ro in jobs
export HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$MMGEN_ROOT/tmp/slurm_$SLURM_JOB_ID; mkdir -p "$TMPDIR"
CI=$TMPDIR/cross_index; cp -r $REPO/macrec/cross_index $CI; rm -rf $CI/__pycache__ $CI/models/__pycache__
T=$TMPDIR/tools; mkdir -p $T; cp $REPO/sbatch/tools/*.py $T/
: "${MODE:?}"; D=${D:-"Arts Instruments Games"}
echo "job $SLURM_JOB_ID on $(hostname) MODE=$MODE D=$D commit $(cd $REPO && git rev-parse --short HEAD)"
SING="singularity exec --nv --bind $MMGEN_ROOT --overlay $OVERLAY:ro $SIF /bin/bash -c"
PY="source /ext3/env.sh && conda activate py310"
tdim() { $SING "$PY && python -c \"import numpy as np; print(np.load('$DATA/$1/$1.emb-llama-td.npy', mmap_mode='r').shape[1])\"" | tail -1; }
COMMON="--num_emb_list 256 256 256 --sk_epsilons 0.0 0.0 0.0 --device cuda:0 --eval_step 2 --batch_size 2048 --epochs 500"
FAIL=0
if [ "$MODE" = gate ]; then
  for DD in $D; do
    G=$RUNS/e_attn/gate/$DD; rm -rf $G/smoke; mkdir -p $G/smoke
    TD=$(tdim $DD)
    $SING "$PY && cd $CI && python -u main_eattn.py $COMMON --data_path $DATA/$DD/$DD.emb-fused-raw.npy --text_dim $TD \
           --ckpt_dir $G/smoke --smoke_steps 5" > $G/smoke/smoke.log 2>&1 || { echo "$DD smoke FAILED"; tail -30 $G/smoke/smoke.log; FAIL=1; }
    $SING "$PY && cd $T && python eattn_tok_diff.py $DD" || FAIL=1
  done
  [ $FAIL = 0 ] && echo "ALL E-ATTN TOKENIZER GATES OK"; exit $FAIL
fi
if [ "$MODE" = debug ]; then   # NaN localisation (tools/eattn_nan_debug.py): replay of the exact training run, checks from epoch START
  for DD in $D; do O=$RUNS/e_attn/debug/$DD; mkdir -p $O; TD=$(tdim $DD)
    $SING "$PY && cd $CI && cp $T/eattn_nan_debug.py . && python -u eattn_nan_debug.py $COMMON --data_path $DATA/$DD/$DD.emb-fused-raw.npy \
           --text_dim $TD --ckpt_dir $O --debug_start=${START:-55} --debug_out=$O" 2>&1 | grep -E "nan_debug|Error|error" | cut -c1-4000
  done; exit 0
fi
[ "$MODE" = train ] || { echo "MODE?"; exit 1; }
PIDS=()
for DD in $D; do
  python3 -c "import json, sys; sys.exit(0 if json.load(open('$RUNS/e_attn/gate/$DD/tok_diff.json'))['ok'] else 1)" \
    || { echo "E-ATTN GATE NOT PASSED ($DD)"; exit 3; }
  O=$RUNS/e_attn/$DD/tok; mkdir -p $O; TD=$(tdim $DD)
  # the run is deterministic (seed 2023): a retry repeats a NaN exactly (26709853), so there is none; v1 model = projection pre-norm
  ( $SING "$PY && cd $CI && rm -f $O/*.pth && python -u main_eattn.py $COMMON --data_path $DATA/$DD/$DD.emb-fused-raw.npy \
           --text_dim $TD --ckpt_dir $O > $O/train.log 2>&1 && python -u generate_indices_eattn.py --ckpt_path $O/best_collision_model.pth --content text \
           --output_file $DATA/$DD/$DD.index_feattn_tiger.json --stats_file $O/sid_stats.json" \
    && cp $DATA/$DD/$DD.index_feattn_tiger.json $RUNS/e_attn/$DD/index.json && cp $O/sid_stats.json $RUNS/e_attn/$DD/ \
    && (cd $RUNS/e_attn/$DD && sha256sum index.json > index.sha256 && cat index.sha256) ) > $RUNS/logs/eattn_tok_${SLURM_JOB_ID}_$DD.log 2>&1 &
  PIDS+=($!); sleep 5
done
for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
[ $FAIL = 0 ] || { echo "a tokenizer failed"; for DD in $D; do tail -5 $RUNS/logs/eattn_tok_${SLURM_JOB_ID}_$DD.log; done; exit 1; }
for DD in $D; do cat $RUNS/e_attn/$DD/sid_stats.json; echo; done
$SING "$PY && cd $T && EATTN_CI=$CI python eattn_diag.py ${DIAG_D:-Arts Instruments Games}"   # all datasets (a partial retrain keeps the others)
