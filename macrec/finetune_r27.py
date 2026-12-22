"""Round 27 training entrypoint: wraps finetune_r25.py (exact MD-MFD recipe: EMA 0.999 + val HR@10 selection +
codebook init + multi-view + lr 2e-3) with MD-MFD-v2 flags:
  --r27_lss            Enable Level-Scoped 256-Way Softmax (train + exact restrict=True val/test inference)
  --r27_mgate          Enable zero-initialized Modality-Gated Item-Level Encoder
  --r27_mod_drop P     Per-item stochastic modality dropout probability during training (e.g. 0.15)
"""
import argparse
import os
import runpy
import sys


def pop_flag(name):
    if name in sys.argv:
        sys.argv.remove(name)
        return True
    return False


def pop_val(name, default=None):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    v = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    return v


USE_LSS = pop_flag("--r27_lss")
USE_MGATE = pop_flag("--r27_mgate")
MOD_DROP = float(pop_val("--r27_mod_drop", "0.0"))

if __name__ == "__main__":
    import transformers
    import enc_struct
    import mfd_data
    import r23_p1aopt
    import r27_mfd_v2

    # Swap ItemMFDT5 -> LSSItemMFDT5 before finetune_geo / finetune_r24 / finetune_r25 import it
    enc_struct.ItemMFDT5 = r27_mfd_v2.LSSItemMFDT5

    # Ensure install_struct also installs LSS buffers using Catalog(args, tok, dev)
    _orig_install = r27_mfd_v2.LSSItemMFDT5.install_struct

    def _install_with_lss(self, tokenizer, mode):
        self.r27_mgate = USE_MGATE
        self.r27_mod_drop = MOD_DROP
        info = _orig_install(self, tokenizer, mode)
        data_ns = argparse.Namespace(**{
            k: sys.argv[sys.argv.index("--" + k) + 1]
            for k in ("data_path", "dataset", "index_file")
        })
        dev = next(self.parameters()).device
        cat = mfd_data.Catalog(data_ns, tokenizer, dev)
        lss_info = self.install_lss(cat, USE_LSS, USE_MGATE, MOD_DROP)
        info.update(lss_info)
        return info

    r27_mfd_v2.LSSItemMFDT5.install_struct = _install_with_lss

    # When LSS is enabled:
    # (1) P1aOpt(restrict=True) is 100% mathematically ranking-exact with training.
    # (2) Force prediction_loss_only=True in HF Trainer so eval loop never expects 32k logits.
    if USE_LSS:
        _orig_infer = r23_p1aopt.P1aOpt.infer

        def _infer_restricted(self, ids, mask, K, w_t=0.5, w_i=0.5, restrict=False, enc=None, st=None, counts=None):
            return _orig_infer(self, ids, mask, K, w_t=w_t, w_i=w_i, restrict=True, enc=enc, st=st, counts=counts)

        r23_p1aopt.P1aOpt.infer = _infer_restricted

        _orig_ta_init = transformers.TrainingArguments.__init__

        def _ta_init_lss(self, *a, **k):
            k["prediction_loss_only"] = True
            return _orig_ta_init(self, *a, **k)

        transformers.TrainingArguments.__init__ = _ta_init_lss

    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetune_r25.py"), run_name="__main__")
