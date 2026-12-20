#!/bin/bash
# Round 26 T1: driver between the parts of ONE SynGR training (CPU, read + submit only). Submitted with --dependency=afterany:<part job>:
#   R="<D>:<SEED>:<SETTING>:<TFV>" PART=<n> sbatch --dependency=afterany:<job> --export=ALL sbatch/syngr/syngr_next.sbatch
#   trained (final model + trainer_state.json)  -> code447: latency job (T3: SynGR + MD-MFD + MQL4GRec together, H200 or A100); all 3 datasets of the run trained -> syngr_stage (once)
#   complete checkpoint further than at the last part -> next part (syngr_pack, resumes) + the next driver
#   no progress                                  -> stop with exit 1 (a real failure; syngr_watch.py reports it), nothing is resubmitted
# The end state of the part does not matter (clean stop, TIMEOUT, cancelled for low GPU use, node failure): only its checkpoints do.
#SBATCH --account=torch_pr_69_general
#SBATCH --partition=cs,cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -c 1
#SBATCH --mem=4GB
#SBATCH --time=00:15:00
#SBATCH --job-name=mmgen_syngr_next
#SBATCH --output=/scratch/%u/mmgen_runs/logs/%x_%j.out
set -euo pipefail
[ -f "$HOME/.config/mmgen/paths.sh" ] && source "$HOME/.config/mmgen/paths.sh"
export MMGEN_ROOT="${MMGEN_ROOT:-/scratch/${USER}}"
cd $MMGEN_ROOT/mmgen
: "${R:?}" "${PART:?}"
R=$R PART=$PART python3 - <<'PY'
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import glob, json, os, subprocess, sys, time
RUNS, REPO = _MMGEN_ROOT + "/mmgen_runs", _MMGEN_ROOT + "/mmgen"
R, PART = os.environ["R"], int(os.environ["PART"])
D, S, ST, TV = R.split(":")
RUN, d = ST + TV, f"{RUNS}/syngr/{D}/{ST}{TV}/seed{S}"
DRY = os.environ.get("DRY") == "1"
def log(m):
    print(m, flush=True)
    if not DRY:
        open(f"{RUNS}/logs/round26_jobs.txt", "a").write(f"--- {time.strftime('%F %T')} {m}\n")
def sub(*a, **env):
    if DRY:
        print("DRY sbatch", *a, env); return "0"
    e = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_"))}
    return subprocess.run(["sbatch", "--parsable", "--export=ALL", *a], env={**e, **env}, check=True, capture_output=True, text=True).stdout.strip()
def trained(D_):
    x = f"{RUNS}/syngr/{D_}/{RUN}/seed{S}"
    return os.path.exists(f"{x}/model.safetensors") and os.path.exists(f"{x}/trainer_state.json")
steps = [int(c.split("checkpoint-")[1].split("/")[0]) for c in glob.glob(f"{d}/checkpoint-*/wrap_state.pt")]
now = max(steps, default=0)
f = f"{d}/parts.json"
hist = json.load(open(f)) if os.path.exists(f) else []
prev = max([h["step"] for h in hist], default=0)
if trained(D):
    log(f"SynGR {R}: TRAINED after part {PART}")
    if RUN == "code447" and S == "42":
        j = sub("--partition=h200_tandon,a100_tandon", "--gres=gpu:1", f"{REPO}/sbatch/r23/r23_job.sbatch", D=D, STEP="time26", CODE=f"{RUNS}/timing/r23/code_4edb785",
                METHODS="opt@r25_sel__ema999hr:50,Cfast,SynGRfast", TAG="mdmfd_cfast_syngrfast", DTYPES="fp32 fp16", OUT26="r26_syngr", B64="6400",
                REPEATS="auto", SYNGR_RUN=RUN)       # one job, same user subsets as the main H200 table (user, 2026-12-19); SynGRfast = the GPU-side trie MQL4GRec is timed with (2026-12-20)
        log(f"T3 latency joint {D} MD-MFD + MQL4GRec + SynGRfast (timing/r26_syngr): {j}")
    if all(trained(x) for x in ("Arts", "Instruments", "Games")):
        try:
            if not DRY:
                os.mkdir(f"{RUNS}/syngr/stage_{RUN}_s{S}.submitted")            # atomic: exactly one driver submits the stage
            log(f"SynGR {RUN} seed {S}: all datasets trained, evaluation stage {sub(f'{REPO}/sbatch/syngr/syngr_stage.sbatch', SEEDS=S, RUN=RUN, ROUND='1')}")
        except FileExistsError:
            pass
    sys.exit(0)
if now <= prev:
    log(f"SynGR {R}: NO PROGRESS in part {PART} (checkpoint step {now}, before {prev}): stopped, not resubmitted")
    sys.exit(1)
if PART >= 15:
    log(f"SynGR {R}: 15 parts done, stopped"); sys.exit(1)
if not DRY:
    json.dump(hist + [{"part": PART, "step": now, "time": time.strftime("%F %T")}], open(f, "w"), indent=1)
j = sub("-c", "8", "--mem=96GB", f"{REPO}/sbatch/syngr/syngr_pack.sbatch", RUNS=R, GATE_FIRST="0", SMOKE="0")
k = sub(f"--dependency=afterany:{j}", f"{REPO}/sbatch/syngr/syngr_next.sbatch", R=R, PART=str(PART + 1))
log(f"SynGR {R}: part {PART} ended at step {now}; part {PART + 1} = {j}, driver {k}")
PY
