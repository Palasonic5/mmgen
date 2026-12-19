"""fast_mask == SynGR's own loop? (1) masks on real training batches, train mode, fp16 autocast, same RNG; (2) N real optimizer steps with each
version: identical weights. Run on a GPU, cwd = SynGR copy. python fast_mask_test.py --wrap W --out O --data DATA --dataset D"""
import argparse
import json
import os
import subprocess
import sys

p = argparse.ArgumentParser()
for k in ("wrap", "out", "data", "dataset"):
    p.add_argument("--" + k, required=True)
p.add_argument("--steps", default="12")
p.add_argument("--bs", default="256")
p.add_argument("--masks_only", type=int, default=0)
a = p.parse_args()


def run(fast, steps, extra_env):
    o = f"{a.out}/{a.dataset}_fast{fast}"
    c = [sys.executable, "-u", f"{a.wrap}/syngr_train.py", "--snap_every", "2", "--smoke_steps", steps, "--seed", "42", "--data_path", a.data, "--dataset", a.dataset,
         "--output_dir", o, "--per_device_batch_size", a.bs, "--gradient_accumulation_steps", "4", "--learning_rate", "5e-4", "--epochs", "200",
         "--weight_decay", "0.01", "--save_and_eval_strategy", "epoch", "--logging_step", "1", "--max_his_len", "20", "--prompt_num", "4", "--patient", "10",
         "--index_file", ".index_lemb_syngr.json", "--image_index_file", ".index_vitemb_syngr.json", "--tasks",
         "seqrec,seqimage,seqitem2image,seqimage2item,masktext,maskimg", "--alpha", "0.1", "--mask_ratio", "0.3", "--temperature", "0.07", "--valid_task", "seqrec", "--fp16"]
    env = {**os.environ, "WANDB_MODE": "disabled", "SYNGR_TF_EXPECT": "4.47.0", "SYNGR_FAST_MASK": str(fast), **extra_env}
    r = subprocess.run(c, env=env, capture_output=True, text=True)
    open(f"{o}.log", "w").write(r.stdout + r.stderr)
    return o, r


os.makedirs(a.out, exist_ok=True)
o, r = run(2, a.steps, {})                          # 2 = train with the original, compare the fast mask on every micro-batch
cmpl = [json.loads(l.split(" ", 1)[1]) for l in r.stdout.splitlines() if l.startswith("[maskcmp]")]
res = {"micro_batches": len(cmpl), "examples": sum(c["n"] for c in cmpl), "examples_differ": sum(c["diff"] for c in cmpl),
       "masked_tokens": sum(c["masked"] for c in cmpl)}
if not a.masks_only:
    import torch
    from safetensors.torch import load_file
    outs = {}
    for f, pre in ((0, "0"), (1, "0"), (1, "5")):
        o, r = run(f, a.steps, {"SYNGR_PREFETCH": pre})
        s = json.load(open(f"{o}/smoke.json"))
        f = (f, pre)
        outs[f] = (load_file(f"{o}/smoke_snap/seed42/model.safetensors"), s["losses"], s["sec_per_step"])
    ref = outs[(0, "0")]
    for f, x in outs.items():
        res["/".join(map(str, f))] = {"max_weight_diff": max(float((ref[0][k].float() - x[0][k].float()).abs().max()) for k in x[0]),
                                      "losses_equal": ref[1] == x[1], "sec_per_step": x[2]}
    res["losses"] = ref[1]
    res["ok"] = res["examples"] > 0 and res["examples_differ"] == 0 and all(v["max_weight_diff"] == 0 and v["losses_equal"] for v in res.values() if isinstance(v, dict))
print("[fast_mask_test]", "OK" if res.get("ok") else "CHECK", json.dumps(res), flush=True)
