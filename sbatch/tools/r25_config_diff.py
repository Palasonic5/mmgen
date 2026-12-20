"""§25 config gate (docs/MFD_REPORT.md §25.0), dry run vs dry run, one dataset.
  --r25 VARS  sbatch/r25/run_r25_train.sh runs: r25 Mref (M's command through finetune_r25.py) vs round 24's r24_lr2e3 dry run (M's own
              command through finetune_r24.py): nothing but run paths / volatile fields / the base-model path may differ; then every
              r25_<VAR> vs r25 Mref with the fields its tokens change:
                sel     nothing (callbacks only; checked on the smoke run)     cos100  epochs (100)          wu05   warmup_ratio (0.05)
                bs2048  gradient_accumulation_steps (8)                         b2098   adam_beta2 (TrainingArguments wrapper -> smoke run)
                lr1e3 / lr3e3  learning_rate                                    dm256   d_model, d_ff, num_heads, n_params      l6  layers, n_params
              §25.7 ablations: noinit n_params (standard embeddings) | noitem model_class, struct_mode, n_params | nomv tasks + the
                example counts that follow from it (train_examples_per_task.* / per_epoch) | lr5e4 learning_rate
              -> geo/gate/<D>/r25_config_diff.json runs.r25_<VAR>
  --r22 VARS  sbatch/r22/run_r22_train.sh lr variants (E9k4_lr1e3 / _lr2e3 / _lr3e3) vs the method's own command (lr 5e-4): only the
              learning rate may differ, 5e-4 -> the suffix's lr -> geo/gate/<D>/r22_config_diff.json runs.<NAME> (what run_r22_train.sh
              checks; NAME r24_ for _lr2e3, r25_ otherwise). Dry runs of both made by r25_gate.sbatch in geo/gate/r25_dryrun.
Usage: python r25_config_diff.py <D> --r25 sel cos100 ... --r22 E9k4_lr1e3 ..."""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import sys

from r24_config_diff import ALWAYS, LR, classify

RUNS = _MMGEN_ROOT + "/mmgen_runs"
DRY = f"{RUNS}/geo/gate/r25_dryrun"
OK = {"Mref": set(), "sel": set(), "cos100": {"resolved_args.epochs", "training_args.num_train_epochs"},
      "wu05": {"resolved_args.warmup_ratio", "training_args.warmup_ratio"},
      "bs2048": {"resolved_args.gradient_accumulation_steps", "training_args.gradient_accumulation_steps"},
      "b2098": {"training_args.adam_beta2"}, "lr1e3": LR, "lr3e3": LR,
      "dm256": {"model_config.d_model", "model_config.d_ff", "model_config.num_heads", "n_params"},
      "l6": {"model_config.num_layers", "model_config.num_decoder_layers", "n_params"},
      "lr5e4": LR, "noinit": {"n_params"}, "noitem": {"model_class", "model_config.struct_mode", "n_params"},
      "nomv": {"resolved_args.tasks", "train_examples_per_epoch"}}
PREFIX_OK = {"nomv": ("train_examples_per_task",)}            # flattened per-task keys (seqrec_mv -> seqrec)
NOT_IN_DRY = {"n_params", "training_args.adam_beta2"}          # wrapper fields / derived: checked on the smoke run
SUFFIX_LR = {"lr1e3": 1e-3, "lr2e3": 2e-3, "lr3e3": 3e-3}


def merge(path, key, entry):
    try:
        out = json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        out = {"runs": {}}
    out.setdefault("runs", {})[key] = entry
    json.dump(out, open(path, "w"), indent=1)


def main():
    D = sys.argv[1]
    a = sys.argv[2:]
    r25 = a[a.index("--r25") + 1:] if "--r25" in a else []
    r25 = r25[:r25.index("--r22")] if "--r22" in r25 else r25
    r22 = a[a.index("--r22") + 1:] if "--r22" in a else []
    r22 = r22[:r22.index("--r25")] if "--r25" in r22 else r22
    allok = True
    if r25:
        ref = json.load(open(f"{DRY}/{D}/r25_Mref/dryrun.json"))
        m24 = json.load(open(f"{RUNS}/geo/gate/r24_dryrun/{D}/r24_lr2e3/dryrun.json"))
        c = classify(m24, ref, set())
        ok = not c["UNINTENDED"]
        allok &= ok
        merge(f"{RUNS}/geo/gate/{D}/r25_config_diff.json", "r25_Mref_vs_r24_lr2e3", {"ok": ok, **c})
        print("r25 Mref vs r24 lr2e3 (M):", "OK" if ok else "NOT OK", json.dumps(c["UNINTENDED"]))
        for V in r25:
            toks = V.split("_")
            okset = set().union(*(OK[t] for t in toks))
            cls = classify(ref, json.load(open(f"{DRY}/{D}/r25_{V}/dryrun.json")), okset)
            pre = tuple(x for t in toks for x in PREFIX_OK.get(t, ()))
            for k in [k for k in cls["UNINTENDED"] if pre and k.startswith(pre)]:
                cls["allowed"][k] = cls["UNINTENDED"].pop(k)
            if "nomv" in toks and "resolved_args.soft_prompts" in cls["UNINTENDED"]:
                a, b = cls["UNINTENDED"]["resolved_args.soft_prompts"]      # same prompt, key = task name (seqrec_mv -> seqrec)
                if isinstance(a, dict) and isinstance(b, dict) and sorted(a.values()) == sorted(b.values()) \
                        and {k.replace("seqrec_mv", "seqrec") for k in a} == set(b):
                    cls["allowed"]["resolved_args.soft_prompts"] = cls["UNINTENDED"].pop("resolved_args.soft_prompts")
            missing = sorted(k for k in okset - NOT_IN_DRY if not any(k == x or x.startswith(k) for x in cls["allowed"]))
            ok = not cls["UNINTENDED"] and not missing
            allok &= ok
            merge(f"{RUNS}/geo/gate/{D}/r25_config_diff.json", f"r25_{V}", {"ok": ok, "expected_but_unchanged": missing, **cls})
            print(f"r25_{V}: {'OK' if ok else 'NOT OK'} unintended {json.dumps(cls['UNINTENDED'])} allowed {json.dumps(cls['allowed'])[:300]} missing {missing}")
    for V in r22:
        base_v, suf = V.rsplit("_", 1)
        name = ("r24_" if suf == "lr2e3" else "r25_") + V
        base = f"{DRY}/{D}/r22_{base_v}/dryrun.json"
        cls = classify(json.load(open(base)), json.load(open(f"{DRY}/{D}/{name}/dryrun.json")), LR)
        lr = {k: v for k, v in cls["allowed"].items() if k in LR}
        lr_ok = set(lr) == LR and all(float(v[0]) == 5e-4 and float(v[1]) == SUFFIX_LR[suf] for v in lr.values())
        ok = not cls["UNINTENDED"] and lr_ok
        allok &= ok
        merge(f"{RUNS}/geo/gate/{D}/r22_config_diff.json", name, {"ok": ok, "reference": base, "lr_changed": lr_ok, "gate": "r25", **cls})
        print(f"{name} vs r22_{base_v}: {'OK' if ok else 'NOT OK'} unintended {json.dumps(cls['UNINTENDED'])} allowed {json.dumps(cls['allowed'])}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
