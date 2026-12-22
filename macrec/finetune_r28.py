"""Round 28 training entrypoint: wraps finetune_r25.py (exact MD-MFD recipe: EMA 0.999 + val HR@10 selection +
codebook init + multi-view + lr 2e-3 + full-vocabulary exact P1aOpt) with strictly isolated Mode 1 or Mode 2:

  --r28_mode {syn,comp}
  Direction 1 (syn):
    --syn_mask_ratio R     (default 0.30)
    --syn_alpha_mask A     (default 0.15)
    --syn_lambda L         (default 0.02)
    --syn_tau T            (default 0.07)
    --syn_keep_s           (optional flag: keep e_s on masked items instead of dropping e_s + e_dom)
  Direction 2 (comp):
    --comp_m_cross M       (default 3)
    --comp_m_sib S         (default 1)
    --comp_lambda L        (default 0.12)
    --comp_margin D        (default 0.20)
    --comp_tau T           (default 1.0)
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


R28_MODE = pop_val("--r28_mode", "none")
SYN_MASK_RATIO = float(pop_val("--syn_mask_ratio", "0.30"))
SYN_ALPHA_MASK = float(pop_val("--syn_alpha_mask", "0.15"))
SYN_LAMBDA = float(pop_val("--syn_lambda", "0.02"))
SYN_TAU = float(pop_val("--syn_tau", "0.07"))
SYN_DROP_S = not pop_flag("--syn_keep_s")

COMP_M_CROSS = int(pop_val("--comp_m_cross", "3"))
COMP_M_SIB = int(pop_val("--comp_m_sib", "1"))
COMP_LAMBDA = float(pop_val("--comp_lambda", "0.12"))
COMP_MARGIN = float(pop_val("--comp_margin", "0.20"))
COMP_TAU = float(pop_val("--comp_tau", "1.0"))

if __name__ == "__main__":
    assert R28_MODE in ("none", "syn", "comp"), f"Invalid --r28_mode {R28_MODE}"
    import enc_struct
    import mfd_data
    import r28_mfd

    enc_struct.ItemMFDT5 = r28_mfd.R28ItemMFDT5
    _orig_install = r28_mfd.R28ItemMFDT5.install_struct

    def _install_with_r28(self, tokenizer, mode):
        info = _orig_install(self, tokenizer, mode)
        data_ns = argparse.Namespace(**{
            k: sys.argv[sys.argv.index("--" + k) + 1]
            for k in ("data_path", "dataset", "index_file")
        })
        dev = next(self.parameters()).device
        cat = mfd_data.Catalog(data_ns, tokenizer, dev)
        r28_info = self.install_r28(
            cat, tokenizer, mode=R28_MODE,
            syn_mask_ratio=SYN_MASK_RATIO, syn_alpha_mask=SYN_ALPHA_MASK,
            syn_lambda=SYN_LAMBDA, syn_tau=SYN_TAU, syn_drop_s=SYN_DROP_S,
            comp_m_cross=COMP_M_CROSS, comp_m_sib=COMP_M_SIB,
            comp_lambda=COMP_LAMBDA, comp_margin=COMP_MARGIN, comp_tau=COMP_TAU,
        )
        info.update(r28_info)
        return info

    r28_mfd.R28ItemMFDT5.install_struct = _install_with_r28
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetune_r25.py"), run_name="__main__")
