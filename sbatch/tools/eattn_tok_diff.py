"""§25.10 tokenizer gate: E-attn (smoke run of main_eattn.py) vs E-raw (baselines/<D>/tok/tiger_fraw/best_collision_model.pth).
(1) training arguments: every main_single.py argument must be equal except the output dir; the only new ones are text_dim /
    fusion_heads / smoke_steps;
(2) model: parameter shapes module by module. Allowed differences = the fusion (per-modality projections text_encoder /
    image_encoder in place of E's encoder; t2i / i2t / ln_t / ln_i / ln_f / fuse = MD-RQ-VAE v1's module); the quantizer (rq.*)
    and decoder (decoder.*) must have IDENTICAL shapes (the two reconstruction heads are E's last decoder layer split by rows,
    so the decoder is unchanged as a module; the split is in the loss: mse_text + mse_image instead of one mse over the concat);
(3) the projections' first layers together have exactly the shape of E's first encoder layer ([2048, 4096] + [2048, 768] = [2048, 4864]);
(4) the 5-step smoke checks (main_eattn.py) passed.
-> mmgen_runs/e_attn/gate/<D>/tok_diff.json; exit 1 unless ok. Usage (container): python eattn_tok_diff.py D"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import os
import sys

import torch

D = sys.argv[1]
R = _MMGEN_ROOT + "/mmgen_runs"
G = f"{R}/e_attn/gate/{D}"
ref = torch.load(f"{R}/baselines/{D}/tok/tiger_fraw/best_collision_model.pth", map_location="cpu", weights_only=False)
new = torch.load(f"{G}/smoke/smoke.pth", map_location="cpu", weights_only=False)
sm = json.load(open(f"{G}/smoke/smoke.json"))
ra, na = vars(ref["args"]), vars(new["args"])
NEW_OK, PATH = {"text_dim", "fusion_heads", "smoke_steps", "pre_ln"}, {"ckpt_dir"}   # pre_ln: projection pre-norm (models/eattn.py)
arg_diff = {k: [ra.get(k, "<absent>"), na.get(k, "<absent>")] for k in sorted(set(ra) | set(na)) if ra.get(k, "<absent>") != na.get(k, "<absent>")}
args_unintended = {k: v for k, v in arg_diff.items() if k not in NEW_OK | PATH}
rs = {k: tuple(v.shape) for k, v in ref["state_dict"].items()}
ns = {k: tuple(v.shape) for k, v in new["state_dict"].items()}
FUSION = ("text_encoder.", "image_encoder.", "ln_zt.", "ln_zi.", "t2i.", "i2t.", "ln_t.", "ln_i.", "ln_f.", "fuse.")
shape_unintended = {}
for k in sorted(set(rs) | set(ns)):
    a, b = rs.get(k), ns.get(k)
    if a == b:
        continue
    if (b is None and k.startswith("encoder.")) or (a is None and k.startswith(FUSION)):
        continue                                     # E's encoder -> projections + fusion
    shape_unintended[k] = [a, b]
first_ref = rs["encoder.mlp_layers.1.weight"]
first_new = (ns["text_encoder.mlp_layers.1.weight"], ns["image_encoder.mlp_layers.1.weight"])
first_ok = first_new[0][0] == first_new[1][0] == first_ref[0] and first_new[0][1] + first_new[1][1] == first_ref[1]
groups = lambda s: {g: sum(int(torch.tensor(v).prod()) for k, v in s.items() if k.split(".")[0] == g) for g in sorted({k.split(".")[0] for k in s})}
out = {"ok": not args_unintended and not shape_unintended and first_ok and sm["ok"] and na["text_dim"] == first_new[0][1],
       "args_diff": arg_diff, "args_UNINTENDED": args_unintended, "shape_UNINTENDED": shape_unintended,
       "first_layer": {"E_raw": first_ref, "E_attn_text_image": first_new, "ok": first_ok},
       "params_E_raw": groups(rs), "params_E_attn": groups(ns),
       "smoke": {k: sm[k] for k in ("ok", "losses", "rec_text_image", "fusion_max_abs_diff_vs_mdrqvae", "reload_same_codes", "collision_rate",
                                    "total_params", "mdrqvae_v1_fusion_params", "module_params")}}
os.makedirs(G, exist_ok=True)
json.dump(out, open(f"{G}/tok_diff.json", "w"), indent=1, default=str)
print(f"{D} E-attn vs E-raw: {'OK' if out['ok'] else 'NOT OK'}; args diff {arg_diff}; shape UNINTENDED {shape_unintended}; "
      f"params E-raw {out['params_E_raw']} E-attn {out['params_E_attn']}; smoke ok {sm['ok']} losses {[round(x, 4) for x in sm['losses']]} "
      f"fusion diff {sm['fusion_max_abs_diff_vs_mdrqvae']:.2e}")
sys.exit(0 if out["ok"] else 1)
