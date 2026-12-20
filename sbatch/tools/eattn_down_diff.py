"""§25.10 downstream gate: the E-attn recommender's dry run (run_baseline.sh B=tiger_feattn, TAG ref) vs E-raw's (B=tiger_fraw, TAG ref):
the exact same TIGER command; allowed differences = the index file and what follows from the SID vocabulary (TIGER's appended
collision index needs max_group tokens, so the number of added tokens / embedding rows can differ). Anything else is UNINTENDED.
-> geo/gate/r24_base/<D>/diff_tiger_feattn_vs_fraw.json; exit 1 unless ok. Usage: python eattn_down_diff.py D"""
import os as _os; _MMGEN_ROOT = _os.environ.get("MMGEN_ROOT", f"/scratch/{_os.environ.get('USER', '')}")
import json
import sys

from plugin_config_diff import diff
from r21_config_diff import PATHS, VOLATILE, comparable

D = sys.argv[1]
G = f"{_MMGEN_ROOT}/mmgen_runs/geo/gate/r24_base/{D}"
ref = json.load(open(f"{G}/tiger_fraw_ref/dryrun/dryrun.json"))
new = json.load(open(f"{G}/tiger_feattn_ref/dryrun/dryrun.json"))
OK = {"resolved_args.index_file", "resolved_args.image_index_file", "tokenizer_len", "n_params", "model_config.vocab_size"}
cls = {"allowed": {}, "paths": {}, "volatile": {}, "UNINTENDED": {}}
for k, v in diff(comparable(ref), comparable(new)).items():
    last = k.split(".")[-1]
    cls["paths" if last in PATHS else "volatile" if last in VOLATILE else "allowed" if k in OK else "UNINTENDED"][k] = v
idx_ok = new["resolved_args"]["index_file"] == ".index_feattn_tiger.json" and ref["resolved_args"]["index_file"] == ".index_fraw_tiger.json"
out = {"ok": not cls["UNINTENDED"] and idx_ok, "index_files": [ref["resolved_args"]["index_file"], new["resolved_args"]["index_file"]], **cls}
json.dump(out, open(f"{G}/diff_tiger_feattn_vs_fraw.json", "w"), indent=1)
print(f"{D} tiger_feattn vs tiger_fraw: {'OK' if out['ok'] else 'NOT OK'} allowed {json.dumps(cls['allowed'])} UNINTENDED {json.dumps(cls['UNINTENDED'])}")
sys.exit(0 if out["ok"] else 1)
