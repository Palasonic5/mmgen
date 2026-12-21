"""Rounds 26 + 27 watcher: SynGR chain, SynGR ablation, T3 latency, round 27 (§27) (login node, stdlib only, read-only: never submits or cancels).

  python3 syngr_watch.py [--once] [--interval 180]
Follows every job named mmgen_syngr / mmgen_syngr_eval / mmgen_syngr_stage since 2026-12-18 09:00 (so jobs submitted by the stages are
picked up by themselves) and the T3 jobs T3. Prints the new events and EXITS when there is at least one (restart it to go on watching).
State = mmgen_runs/logs/syngr_watch_state.json (an event is reported once, also across sessions), log = logs/syngr_watch.log.
Events: START, DONE (outputs checked), FAILED (any bad end state incl. TIMEOUT / CANCELLED / OOM), EMPTY (finished without its outputs),
STUCK (running, but no log growth for 30 min), TIME (>= 85% of the time limit used), LOWUTIL (mean GPU use < 60% over the last hour: the
cluster may cancel after 2 h), NEVER (dependency can never be met), SPEED (first epochs of a training: hours / epoch),
RESUME-TEST (interrupted = uninterrupted on the job's GPU, resume_test.py). A training part that stopped cleanly counts as DONE (one part).
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

R = "/scratch/yw8866/mmgen_runs"
ST, LOG = f"{R}/logs/syngr_watch_state.json", f"{R}/logs/syngr_watch.log"
R27 = {"mmgen_r27_tok": "tokenizer", "mmgen_r27_pack": "training pack", "mmgen_r27_eval": "evaluation", "mmgen_r27_report": "report"}
NAMES = {"mmgen_syngr", "mmgen_syngr_eval", "mmgen_syngr_stage", "mmgen_syngr_next", "mmgen_syngr_varst"} | set(R27)
T3 = {"26994964": ("Arts", "mdmfd_cfast", "r26"), "26994966": ("Instruments", "mdmfd_cfast", "r26"), "26994968": ("Games", "mdmfd_cfast", "r26")}
for _m in re.finditer(r"T3 latency joint (\w+) MD-MFD \+ MQL4GRec \+ SynGR(fast)? \S+: (\d+)", open(f"{R}/logs/round26_jobs.txt").read()):   # submitted by the drivers
    T3[_m[3]] = (_m[1], "mdmfd_cfast_syngr" + (_m[2] or ""), "r26_syngr")
TRAIN = {"27067754": ("Games", "code447"), "27067755": ("Games", "paper447"), "27067756": ("Arts", "code447"),
         "27067757": ("Arts", "paper447"), "27067758": ("Instruments", "code447"), "27067763": ("Instruments", "paper447"),
         "27205744": ("Games", "code447")}        # 27205744 replaces 27067754 (gate OOM on 80 GB, 2026-12-19)
LIVE = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "SUSPENDED"}


def sh(*c):
    p = subprocess.run(c, capture_output=True, text=True, timeout=120)
    if p.returncode:
        raise RuntimeError(f"{c[0]}: {p.stderr.strip()[:200]}")
    return p.stdout


def secs(t):
    d, _, h = t.rpartition("-")
    x = [int(v) for v in h.split(":")]
    while len(x) < 3:
        x.insert(0, 0)
    return int(d or 0) * 86400 + x[0] * 3600 + x[1] * 60 + x[2]


def full(f):
    return os.path.isfile(f) and os.path.getsize(f) > 0


def text(f):
    return open(f, errors="replace").read() if os.path.exists(f) else ""


def train_of(j, out):
    """(dataset, run) of a training job: the known table, else its log's RUNS=<D>:<S>:<SETTING>:<TFV>; + seed"""
    m = re.search(r"RUNS=(\w+):(\d+):(\w+):(\d+)", out)
    if m:
        return m[1], m[3] + m[4], m[2]
    return (*TRAIN[j], "42") if j in TRAIN else None


def label(j, name, out):
    if j in T3:
        return f"T3 latency {T3[j][2]} {T3[j][0]} {T3[j][1]}"
    if name in R27:
        m = re.search(r" ((?:D|RUNS|EVALS)=.*?) commit", out)
        return f"Round 27 {R27[name]}" + (f" [{m[1]}]" if m else "")
    if name == "mmgen_syngr_varst":
        return "SynGR ablation stage"
    if name == "mmgen_syngr":
        t = train_of(j, out)
        return f"SynGR training {t[0]} {t[1]} s{t[2]}" if t else "SynGR training"
    if name == "mmgen_syngr_next":
        m = re.search(r"SynGR (\S+): (.*)", out)
        return f"SynGR driver [{m[0]}]" if m else "SynGR driver"
    return {"mmgen_syngr_eval": "SynGR evaluation", "mmgen_syngr_stage": "SynGR stage"}[name]


def missing(j, name, out):
    """expected outputs of a COMPLETED job that are absent or empty"""
    if j in T3:
        D, tag, root = T3[j]
        return [f for dt in ("fp32", "fp16") for f in [f"{R}/timing/{root}/{D}/time_{tag}_{dt}.json"] if not full(f)]
    if name in R27:                                             # the job lists its outputs itself
        return [f for f in re.findall(r"^EXPECT (\S+)", out, re.M) if not full(f)]
    if name == "mmgen_syngr":
        t = train_of(j, out)
        if not t:
            return ["RUNS line in the job log"]
        d = f"{R}/syngr/{t[0]}/{t[1]}/seed{t[2]}"
        if not full(f"{d}/model.safetensors") and glob.glob(f"{d}/checkpoint-*/wrap_state.pt"):
            return []                                           # clean stop of one part; the driver submits the next one
        miss = [f for f in (f"{d}/model.safetensors", f"{d}/trainer_state.json", f"{d}/syngr_evals.jsonl") if not full(f)]
        return miss + ([] if glob.glob(f"{d}/snaps/ep*/seed*/model.safetensors") else [f"{d}/snaps/*"])
    if name == "mmgen_syngr_eval":
        m = re.search(r"EVALS=(.*?) commit ", out)
        if not m:
            return ["EVALS line in the job log"]
        fs = []
        for e in m[1].split():
            D, S, o, sp = e.split(":")
            fs += [f"{o}/seed{S}/eval/{x}/results_ensemble_20.json" for x in sp.split("+")]
        return [f for f in fs if not full(f)]
    if name == "mmgen_syngr_next":
        return [] if re.search(r"TRAINED|part \d+ = \d+", out) else ["driver decision"]
    if not re.search(r"next round \d+|all results in", out):
        return ["neither a next round nor a report in the stage log"]
    m = re.search(r"geo/r26_syngr_report_\S+\.txt", out)
    return [f"{R}/{m[0]}"] if m and not full(f"{R}/{m[0]}") else []


def activity(j, name, out):
    fs = glob.glob(f"{R}/logs/*_{j}.out") + [f for f in glob.glob(f"{R}/logs/syngr*_{j}/*") if not f.endswith("gpu_util.csv")]
    for g in [f"{R}/logs/r27_{j}/*.log"] + re.findall(r"^ACTIVITY (\S+)", out, re.M):
        fs += glob.glob(g)
    t = train_of(j, out) if name == "mmgen_syngr" else None
    if t:
        fs += glob.glob(f"{R}/syngr/{t[0]}/{t[1]}/seed{t[2]}/*") + glob.glob(f"{R}/syngr/gate/{t[1]}/{t[0]}/*")
    if name == "mmgen_syngr_eval":
        for e in re.findall(r"\w+:\d+:(\S+?):(?:valid|test)", out):
            fs += glob.glob(f"{e}/seed*/eval/*/*")
    return max([os.path.getmtime(f) for f in fs if os.path.exists(f)] or [0])


def scan(old):
    """-> [(key, message)] of all conditions that hold now"""
    # by ID: `sacct -u` omits jobs still waiting on a dependency. IDs = known + the live queue + every job seen before (state file)
    q = [x.split("|") for x in sh("squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%r").splitlines()]
    why = {i: r for i, _, r in q}
    recent = [x.split("|") for x in sh("sacct", "-u", os.environ["USER"], "-S", "2026-12-18T09:00", "-X", "-n", "-P", "-o", "JobID,JobName").splitlines()]
    ids = set(T3) | set(TRAIN) | set(old.get("_seen", []))
    ids |= {i for i, n, *_ in q + recent if n in NAMES and int(i) >= 27067754}
    old["_seen"] = sorted(ids)
    rows = sh("sacct", "-j", ",".join(sorted(ids)), "-X", "-n", "-P", "-o", "JobID,JobName,State,ElapsedRaw,Timelimit,ExitCode").splitlines()
    lost = ids - {x.split("|")[0] for x in rows}
    if lost:
        raise RuntimeError(f"no accounting record for {sorted(lost)}")
    ev, live = [], 0
    for j, (name, state, el, lim, code) in {x.split("|")[0]: x.split("|")[1:] for x in rows}.items():
        out = text(next(iter(glob.glob(f"{R}/logs/*_{j}.out")), ""))
        s, lab, el = state.split()[0], f"{label(j, name, out)} ({j})", int(el or 0)
        live += s in LIVE
        if s == "PENDING":
            if "NeverSatisfied" in why.get(j, ""):
                ev.append((f"{j}:NEVER", f"NEVER {lab}: its dependency failed, it can never start"))
        elif s == "RUNNING":
            ev.append((f"{j}:START", f"START {lab}"))
            if el > 2700 and time.time() - activity(j, name, out) > 1800:
                ev.append((f"{j}:STUCK", f"STUCK {lab}: no output for 30 min after {el / 3600:.1f} h"))
            if el >= 0.85 * secs(lim):
                ev.append((f"{j}:TIME", f"TIME {lab}: {el / 3600:.1f} h of {secs(lim) / 3600:.1f} h used"))
            u = [int(m) for m in re.findall(r"^[^,\n]+, (\d+), \d+$", (text(f"{R}/logs/syngr_{j}/gpu_util.csv") or text(f"{R}/logs/r27_{j}/gpu_util.csv")), re.M)]   # every 10 s
            if name in ("mmgen_syngr", "mmgen_r27_pack") and len(u) >= 360 and sum(u[-360:]) / 360 < 60:
                ev.append((f"{j}:LOWUTIL", f"LOWUTIL {lab}: mean GPU use {sum(u[-360:]) / 360:.0f}% over the last hour (risk of cancellation)"))
            t = train_of(j, out) if name == "mmgen_syngr" else None
            if t:
                e = [json.loads(x) for x in text(f"{R}/syngr/{t[0]}/{t[1]}/seed{t[2]}/syngr_evals.jsonl").splitlines() if x.endswith("}")]
                e = [x for x in e if str(x.get("job")) == j]
                if len(e) >= 2 and e[-1]["epoch"] >= 8:            # latest epoch (a run can be switched in place, which restarts wall_s)
                    h = min(x["train_s"] for x in e[-3:]) / 3600
                    ev.append((f"{j}:SPEED", f"SPEED {lab}: {h:.2f} h per epoch -> {47 / max(h, 1e-3):.0f} epochs per 47 h part; 100 / 150 / 200 epochs = "
                                             f"{100 * h / 24:.1f} / {150 * h / 24:.1f} / {200 * h / 24:.1f} days of GPU"))
                rt = f"{R}/syngr/gate/{t[1]}/{t[0]}/resume_test/result.json"
                if full(rt) and os.path.getmtime(rt) > time.time() - el - 60:
                    r_ = json.load(open(rt))
                    ev.append((f"{j}:RESUME", f"RESUME-TEST {'ok' if r_['ok'] else 'FAILED'} {lab}: max loss diff {r_.get('max_loss_diff')}, max weight diff {r_.get('max_weight_diff')}, on {r_['device']}"))
        elif s == "COMPLETED":
            miss = missing(j, name, out)
            if miss and f"{j}:END" not in old:                  # new files can show up late on /scratch: look again before raising EMPTY
                time.sleep(45)
                miss = missing(j, name, text(next(iter(glob.glob(f"{R}/logs/*_{j}.out")), "")))
            t = train_of(j, out) if name == "mmgen_syngr" else None
            if t and not miss and not full(f"{R}/syngr/{t[0]}/{t[1]}/seed{t[2]}/model.safetensors"):
                lab = "(one part, to be resumed) " + lab
            ev.append((f"{j}:END", f"EMPTY {lab}: finished, but missing or empty: {miss[:3]}" if miss else f"DONE {lab}: {el / 3600:.1f} h, outputs present"))
        elif s not in LIVE:
            ev.append((f"{j}:END", f"FAILED {lab}: {state} exit {code} after {el / 3600:.1f} h"))
    return ev, live


def main():
    gap = int(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 180
    bad = 0
    while True:
        old = json.load(open(ST)) if os.path.exists(ST) else {}
        try:
            ev, live = scan(old)
            bad = 0
        except Exception as e:                                  # a Slurm hiccup is retried; a lasting one is reported
            bad += 1
            if bad >= 5 or "--once" in sys.argv:
                print(f"WATCHER ERROR ({bad}x): {type(e).__name__}: {e}")
                sys.exit(1)
            time.sleep(gap)
            continue
        new = [(k, m) for k, m in ev if k not in old]
        for k, m in new:
            old[k] = time.strftime("%F %T")
            print(m, flush=True)
            with open(LOG, "a") as f:
                f.write(f"{old[k]} {m}\n")
        json.dump(old, open(ST + ".tmp", "w"), indent=1)
        os.replace(ST + ".tmp", ST)
        if new or "--once" in sys.argv or not live:
            print(f"[{time.strftime('%F %T')}] {live} watched jobs still queued or running")
            return
        time.sleep(gap)


if __name__ == "__main__":
    main()
