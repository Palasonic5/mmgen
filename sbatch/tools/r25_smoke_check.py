"""§25 gate: the 5-step smoke run of the exact training command must have built what its VAR says (docs/MFD_REPORT.md §25.0).
  r25 runs: smoke.json ok (finetune_r24) and smoke_r25.json ok (finetune_r25: optimizer betas, selection checks), and the values
            the tokens set, read from the live Trainer / optimizer / model: learning rate, epochs, warmup ratio, accumulation, AdamW
            beta2 (actual optimizer betas), T5 sizes, selection + EMA options.
  r22 runs: smoke.json ok and learning rate = the suffix's.
Writes nothing; exit 1 when anything is off. Usage: python r25_smoke_check.py <D> r25|r22 VAR"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import sys

RUNS = _MMGEN_ROOT + "/mmgen_runs"


def main():
    D, fam, V = sys.argv[1:4]
    if fam == "r22":
        suf = V.rsplit("_", 1)[1]
        name = ("r24_" if suf == "lr2e3" else "r25_") + V
        s = json.load(open(f"{RUNS}/geo/gate/r22_smoke/{D}/{name}/smoke.json"))
        lr = {"lr1e3": 1e-3, "lr2e3": 2e-3, "lr3e3": 3e-3}[suf]
        ok = bool(s["ok"]) and abs(s["learning_rate"] - lr) < 1e-12
        print(f"smoke {name}: {'OK' if ok else 'NOT OK'} lr {s['learning_rate']} steps {s['steps']} losses {[round(x, 4) for x in s['losses']]}")
        sys.exit(0 if ok else 1)
    t = V.split("_")
    d = f"{RUNS}/geo/gate/r25_smoke/{D}/r25_{V}"
    s, r = json.load(open(f"{d}/smoke.json")), json.load(open(f"{d}/smoke_r25.json"))
    t5 = s["info"]["t5"]
    exp = {"learning_rate": 1e-3 if "lr1e3" in t else 3e-3 if "lr3e3" in t else 5e-4 if "lr5e4" in t else 2e-3,
           "num_train_epochs": 100 if "cos100" in t else 400, "warmup_ratio": 0.05 if "wu05" in t else 0.01,
           "gradient_accumulation_steps": 8 if "bs2048" in t else 4, "adam_beta2": 0.98 if "b2098" in t else 0.999,
           "r25_select": 2 if "sel" in t else 0, "r25_ema": [0.999, 0.9999] if "sel" in t else [],
           "d_model": 256 if "dm256" in t else 128, "d_ff": 2048 if "dm256" in t else 1024, "num_heads": 12 if "dm256" in t else 6,
           "num_layers": 6 if "l6" in t else 4, "num_decoder_layers": 6 if "l6" in t else 4, "dropout_rate": 0.1,
           "per_device_train_batch_size": 256, "max_grad_norm": 1.0, "prediction_loss_only": False, "geo_installed": "noinit" not in t, "item_enc": "noitem" not in t}
    got = {"learning_rate": r["learning_rate"], "num_train_epochs": r["num_train_epochs"], "warmup_ratio": r["warmup_ratio"],
           "gradient_accumulation_steps": r["gradient_accumulation_steps"], "adam_beta2": r["adam_betas"][0][1],
           "r25_select": r["r25_select"], "r25_ema": r["r25_ema"], **{k: t5[k] for k in ("d_model", "d_ff", "num_heads", "num_layers",
           "num_decoder_layers", "dropout_rate")}, "per_device_train_batch_size": r["per_device_train_batch_size"],
           "max_grad_norm": r["max_grad_norm"], "prediction_loss_only": r["prediction_loss_only"], "geo_installed": s["info"]["geo_installed"], "item_enc": bool(s["info"]["item_enc"])}
    bad = {k: (exp[k], got[k]) for k in exp if (abs(exp[k] - got[k]) > 1e-12 if isinstance(exp[k], float) else exp[k] != got[k])}
    ok = bool(s["ok"]) and bool(r["ok"]) and not bad
    print(f"smoke r25_{V}: {'OK' if ok else 'NOT OK'} smoke.ok {s['ok']} smoke_r25.ok {r['ok']} mismatches {bad}")
    print(f"  warmup_steps {r['warmup_steps']} / max_steps {r['max_steps']}, lr after 5 steps {r['lr_now']:.3e}, betas {r['adam_betas']},"
          f" callbacks {r['early_stopping']}, losses {[round(x, 4) for x in s['losses']]}, grad norms {[round(x, 2) for x in s['grad_norms']]}")
    if "select" in r:
        x = r["select"]
        print(f"  select: loss hf {x['loss_hf']:.6f} own {x['loss_own']:.6f} (diff {x['loss_abs_diff']:.2e}); P1a-opt vs deploy same rank "
              f"{x['opt_vs_deploy_same_rank_share']:.4f} (in tie {x.get('opt_vs_deploy_in_tie_share', float('nan')):.4f}); reload same rank "
              f"{x['reload_same_rank_share']:.4f} (in tie {x.get('reload_in_tie_share', float('nan')):.4f}); target tied {x.get('target_tied_share', float('nan')):.3f}; EMA max|ema - raw| "
              f"{x['ema_max_abs_diff_vs_raw']}; pass seconds {x['pass']['seconds']:.1f} on {x['users']} users; classes {x['class_baked']} / {x['class_reloaded']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
