"""Config diff of the codebook-geometry runs against their controls (docs/MFD_REPORT.md §14, sanity check 3).
Run inside the env, next to a copy of plugin_config_diff.py (flat / diff helpers).

Reference (recorded, informational): the chain control's dry run (run_baseline.sh DRYRUN=1 B=md122_a05_ep500_reassign)
  vs its REAL seed-42 run (printed args, training_args.bin, config.json).
Runs: each geometry dry run (run_geo_train.sh DRYRUN=1) vs its control's dry run, dry vs dry:
  chain122_<VAR>     vs the chain control (plugin/dryrun/<D>/md122_a05_ep500_reassign/seed42)
  mfd122_mv_geo<VAR> vs mfd122_mv (mfd/mt_gate/dryrun/<D>/mfd122_mv); P1* vs V2-MFD (geo/gate/dryrun/<D>/mfd122_mv_geoV2):
  only the listed change differs (P1a: + the item encoder, 400 epochs; P1b-e: nothing in the config, the loss term is
  checked in geo_init.json)
  c_geo (§17 Part 3) vs C's dry run (plugin/dryrun/<D>/mql/seed42): dry run in geo/<D>/c_geo/dryrun
  (resolved args, TrainingArguments, model config incl. vocab, examples, tokenizer size). Allowed: run-dir paths and
  the embedding construction itself (model_class Geo*, n_params = + P_level + delta). The f loss is not an argument;
  geo_init.json of the dry run must state the intended construction (geo, eps, tied head, codebook tensor).
  Anything else is UNINTENDED -> not ok.
Usage: python geo_config_diff.py <D> run [run ...] -> mmgen_runs/geo/gate/<D>/geo_config_diff.json (merged with runs
recorded earlier); exit status = the run checks.
"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import ast
import json
import sys

import torch

from plugin_config_diff import diff

RUNS = _MMGEN_ROOT + "/mmgen_runs"
PATHS = {"output_dir", "logging_dir", "run_name", "stats_file", "run_config_file"}
GEOMETRY = {"model_class", "n_params"}
VOLATILE = {"_n_gpu", "local_rank", "deepspeed_plugin", "accelerator_config", "hub_token", "push_to_hub_token",
            "torch_compile_backend", "torch_compile_mode"}
WANT = {"A": ("codebook", 0.0), "C": ("shuffled", 0.0), "AB1": ("codebook", 0.1), "AB2": ("codebook", 0.2),
        "V1": ("shuffled", 0.2), "V2": ("codebook", 0.0), "V3": ("none", 0.2), "V4": ("codebook", 0.2)}
WANT.update({"P1a": ("codebook", 0.0), "P1b": ("codebook", 0.0), "P1c": ("codebook", 0.0), "P1d": ("codebook", 0.0), "P1e": ("codebook", 0.0)})
WANT.update({"V2s": ("codebook", 0.0), "P1a200": ("codebook", 0.0), "P2a": ("codebook", 0.0), "P2b": ("codebook", 0.0)})
TRAIN = {"V2s": (1.0, 0.0), "P1a200": (1.0, 0.0), "P1b": (2.0, 0.0), "P1c": (3.0, 0.0), "P1d": (1.0, 1e-3), "P1e": (1.0, 1e-2), "P1a": (1.0, 0.0), "P2a": (1.0, 0.0), "P2b": (1.0, 0.0)}   # (f_weight, offset_lambda)
P1A_LISTED = {"resolved_args.epochs", "training_args.num_train_epochs", "model_config.struct_mode"}
P2_LISTED = {"model_config.dense_head", "model_config.dense_lambda", "model_config.dense_n_items"}   # vs P1a
DENSE = {"P2a": 0.1, "P2b": 0.5}
LISTED = {"P2a": P2_LISTED, "P2b": P2_LISTED, "P1a": P1A_LISTED, "P1a200": {"model_config.struct_mode"}, "V2s": {"resolved_args.epochs", "training_args.num_train_epochs"}}
ITEM_VARS = ("P1a", "P1a200", "P2a", "P2b")
SOFT = {"V3": ("uniform", None), "V4": ("geometric", 0.7), "AB1": ("geometric", None), "AB2": ("geometric", None),
        "V1": ("geometric", None)}               # (soft-label mode, share of eps mass on the 10 nearest f)


def classify(d):
    out = {"geometry": {}, "paths": {}, "volatile": {}, "UNINTENDED": {}}
    for k, v in d.items():
        parts = k.split(".")
        cat = ("geometry" if parts[0] in GEOMETRY else "paths" if parts[-1] in PATHS
               else "volatile" if parts[-1] in VOLATILE else "UNINTENDED")
        out[cat][k] = [str(v[0]), str(v[1])]
    return out


def comparable(dump):
    return {k: dump[k] for k in ("resolved_args", "training_args", "model_config", "model_class", "n_params",
                                 "train_examples_per_task", "train_examples_per_epoch", "valid_examples", "tokenizer_len")}


def args_line(path):
    return ast.literal_eval(next(l for l in open(path) if l.startswith("{'seed'")).strip())


def main():
    D, runs = sys.argv[1], sys.argv[2:]
    G = f"{RUNS}/geo/gate"
    chain_dry = f"{RUNS}/plugin/dryrun/{D}/md122_a05_ep500_reassign/seed42"
    real = f"{RUNS}/baselines/{D}/md122_a05_ep500_reassign/seed42"
    cd = json.load(open(f"{chain_dry}/dryrun.json"))
    real_cfg = json.load(open(f"{real}/config.json"))
    keys = set(real_cfg) - {"architectures", "transformers_version", "torch_dtype", "_name_or_path"}
    ref = {"args": classify(diff(args_line(f"{real}/train.log"), args_line(f"{chain_dry}/train.log"))),
           "training_args": classify(diff(torch.load(f"{real}/training_args.bin", weights_only=False).to_dict(), cd["training_args"])),
           "model_config": classify(diff({k: real_cfg[k] for k in keys}, {k: cd["model_config"].get(k) for k in keys}))}
    res = {"dataset": D, "reference": ref | {"chain_dry_reproduces_real_control": not any(ref[x]["UNINTENDED"] for x in ref)},
           "runs": {}}
    print(f"== {D}: chain control dry run vs its real seed-42 run: {'OK' if res['reference']['chain_dry_reproduces_real_control'] else 'MISMATCH'}")
    for x in ref:
        for k, v in ref[x]["UNINTENDED"].items():
            print(f"   [{x}] {k}: real={v[0]}  dry={v[1]}")
    for r in runs:
        ctl = cd if r.startswith("chain122_") else json.load(open(f"{RUNS}/mfd/mt_gate/dryrun/{D}/mfd122_mv/dryrun.json"))
        if "_geoP1" in r or r.endswith("_geoV2s"):
            ctl = json.load(open(f"{G}/dryrun/{D}/mfd122_mv_geoV2/dryrun.json"))
        if "_geoP2" in r:                                   # §20 Task 2: P1a + dense head, control = P1a's dry run
            ctl = json.load(open(f"{G}/dryrun/{D}/mfd122_mv_geoP1a/dryrun.json"))
        dd = f"{RUNS}/geo/{D}/c_geo/dryrun" if r == "c_geo" else f"{G}/dryrun/{D}/{r}"
        p = json.load(open(f"{dd}/dryrun.json"))
        gi = json.load(open(f"{dd}/geo_init.json"))
        if r == "c_geo":
            ctl = json.load(open(f"{RUNS}/plugin/dryrun/{D}/mql/seed42/dryrun.json"))
            cl = classify(diff(comparable(ctl), comparable(p)))
            ok = not cl["UNINTENDED"] and gi["geo"] == "codebook" and gi["sid"] == "c" and gi["tied_head"] and bool(gi["image_ckpt"])
            res["runs"][r] = cl | {"ok": ok, "geo_init": gi, "control": "C seed 42 dry run"}
            print(f"== c_geo vs C: {'OK' if ok else 'NOT OK'}  code tokens {gi['code_tokens']}, levels {gi['levels']}")
            for cat in ("geometry", "UNINTENDED"):
                for k, v in cl[cat].items():
                    print(f"   [{cat}] {k}: control={v[0][:120]}  c_geo={v[1][:120]}")
            continue
        var = r.split("_")[1] if r.startswith("chain122_") else r.split("_geo")[1]
        geo, eps = WANT[var]
        sf = gi.get("soft_f", {})
        geo_ok = (gi["geo"] == geo and sf.get("eps", 0.0) == eps and gi["tied_head"]
                  and gi["codebook_tensor"] == "<chain>_rq.vq_layers.<l>.embedding.weight"
                  and (var not in SOFT or (sf.get("mode", "geometric"), sf.get("nn_target")) == SOFT[var]))
        if var in TRAIN:
            geo_ok = geo_ok and (gi["f_weight"], gi["offset_lambda"]) == TRAIN[var] and (("item_enc" in gi) == (var in ITEM_VARS))
        geo_ok = geo_ok and (gi.get("dense", {}).get("dense_lambda") == DENSE.get(var))
        cl = classify(diff(comparable(ctl), comparable(p)))
        if var in LISTED:
            for k in [k for k in cl["UNINTENDED"] if k in LISTED[var]]:
                cl["geometry"][k] = cl["UNINTENDED"].pop(k)
        ok = not cl["UNINTENDED"] and geo_ok
        res["runs"][r] = cl | {"ok": ok, "geo_init_as_intended": geo_ok, "geo_init": gi,
                               "control": "chain md122_a05_ep500_reassign" if r.startswith("chain122_") else ("P1a" if "_geoP2" in r else "V2-MFD" if "_geoP1" in r or r.endswith("_geoV2s") else "mfd122_mv")}
        print(f"== {r} vs its control: {'OK' if ok else 'NOT OK'}  (geo={gi['geo']}, eps={gi.get('soft_f', {}).get('eps', 0.0)}, "
              f"intended: {geo_ok})")
        for cat in ("geometry", "UNINTENDED"):
            for k, v in cl[cat].items():
                print(f"   [{cat}] {k}: control={v[0][:120]}  {r}={v[1][:120]}")
        print(f"   (paths differing: {len(cl['paths'])}, volatile: {sorted(cl['volatile'])})")
    out = f"{G}/{D}/geo_config_diff.json"
    try:
        old = json.load(open(out))
        res["runs"] = {k: v for k, v in old.get("runs", {}).items() if k not in res["runs"]} | res["runs"]
    except FileNotFoundError:
        pass
    res["all_ok"] = all(v["ok"] for v in res["runs"].values())
    json.dump(res, open(out, "w"), indent=1)
    print("ALL RUNS OK" if res["all_ok"] else "SOME RUNS NOT OK")
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
