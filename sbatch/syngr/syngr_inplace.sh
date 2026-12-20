#!/bin/bash
# Round 26 (2026-12-19): continue a running SynGR job with newer wrapper code WITHOUT giving up its GPU (used when queued jobs cannot start).
#   JOB=<id> R=<D>:<SEED>:<SETTING>:<TFV> bash syngr_inplace.sh      (on the login node; keeps an srun client alive, start it with setsid nohup)
# Freezes the old training process (the batch script keeps waiting on it, so the allocation stays), runs syngr_run.sh from the current repo in an
# overlapping step (resumes from the last complete checkpoint, clean stop before the job's end time), then ends the job: its afterany driver goes on.
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
: "${JOB:?}" "${R:?}"
REPO=$MMGEN_ROOT/mmgen; W0=$MMGEN_ROOT/tmp/inplace/${JOB}_$(date +%m%d%H%M%S)
OLD=$(ls -d $MMGEN_ROOT/tmp/inplace/$JOB $MMGEN_ROOT/tmp/inplace/${JOB}_* 2>/dev/null | tr '\n' ' ' || true); mkdir -p $W0
cp -r $REPO/third_party/SynGR $W0/SynGR; cp $REPO/third_party/SynGR.COMMIT $W0/SynGR/SYNGR_COMMIT; cp -r $REPO/third_party/syngr_wrap $W0/syngr_wrap
cp $REPO/sbatch/syngr/syngr_run.sh $W0/
IFS=: read D S ST TV <<< "$R"
END=$(date -d "$(squeue -j $JOB -h -o %e)" +%s)
cat > $W0/step.sh <<J
#!/bin/bash
for o in $OLD; do pkill -KILL -f "\$o/step.sh" || true; pkill -KILL -f "\$o/syngr_wrap/syngr_train.py" || true; done   # earlier in-place step: shell first, so it cannot scancel the job
pkill -STOP -f "slurm_$JOB/syngr_wrap/syngr_train.py" || true
sleep 3; echo "frozen: \$(pgrep -fc "slurm_$JOB/syngr_wrap/syngr_train.py") processes on \$(hostname)"
source \$HOME/.config/mmgen/secrets.sh 2>/dev/null || true
[ -n "\${WANDB_API_KEY:-}" ] || export WANDB_MODE=offline
export WANDB_PROJECT=mmgen-syngr WANDB_DIR=$MMGEN_ROOT/mmgen_runs/wandb HF_HOME=$MMGEN_ROOT/hf_cache USE_TF=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TMPDIR=$W0/tmp SLURM_JOB_END_TIME=$END SLURM_JOB_ID=$JOB; mkdir -p \$TMPDIR
singularity exec --nv --bind $MMGEN_ROOT --overlay $MMGEN_ROOT/envs/macrec/overlay-25GB-500K.ext3:ro \\
  /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif /bin/bash -c \\
  "source /ext3/env.sh && conda activate py310 && D=$D SEED=$S SG=$W0/SynGR W=$W0/syngr_wrap SMOKE=0 SETTING=$ST TFV=$TV bash $W0/syngr_run.sh"
echo "step rc=\$?"; scancel $JOB
J
exec srun --jobid=$JOB --overlap --ntasks=1 -c 8 --gres=gpu:1 bash $W0/step.sh
