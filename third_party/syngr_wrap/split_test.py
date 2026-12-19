"""Round 26: SYNGR_SPLIT chunks give the same loss and gradient as the whole micro-batch (dropout off, fp32). Same CLI as syngr_train.py; stops
where training would start. Last line "[split_test] OK|FAIL {...}"."""
import json
import os
import sys

import torch

import syngr_train as st


def check(self, *a, **k):
    for m in self.model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(m.dropout, float):
            m.dropout = 0.0
    n = len(self.train_dataset)
    B = int(os.environ.get("TEST_BS", "96"))
    res = []
    for seed in (0, 1):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n, generator=g)[:B - 3 * seed].tolist()        # second batch: size not divisible by the chunks
        batch = self.data_collator([self.train_dataset[i] for i in idx])
        out = {}
        for s in (1, 2, 4):
            st.SPLIT = s
            self.model.zero_grad(set_to_none=True)
            loss = float(self.training_step(self.model, {k_: (v.clone() if torch.is_tensor(v) else v) for k_, v in batch.items()}))
            out[s] = (loss, torch.cat([p.grad.flatten().double() for p in self.model.parameters() if p.grad is not None]))
        l1, g1 = out[1]
        for s in (2, 4):
            res.append({"batch": len(idx), "split": s, "loss": l1, "loss_diff": abs(out[s][0] - l1), "grad_norm": float(g1.norm()),
                        "grad_rel_diff": float((out[s][1] - g1).norm() / g1.norm()), "unimodal": batch.get("unimodal_input_ids") is not None})
    ok = all(r["loss_diff"] < 1e-4 and r["grad_rel_diff"] < 1e-4 and r["unimodal"] for r in res)
    print("[split_test]", "OK" if ok else "FAIL", json.dumps(res), flush=True)
    os._exit(0 if ok else 1)


st.WrappedTrainer.train = check
if __name__ == "__main__":
    st.main()
