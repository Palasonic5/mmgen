"""Round 26 T1 (docs/MFD_REPORT.md §26): SynGR fine-tuning, target domain only, through SynGR's OWN code unchanged.

Run with cwd = a snapshot copy of third_party/SynGR (its imports are relative: models.model, utils, collator, data) and
transformers 4.47.0 (our overlay, all our baselines; default since 2026-12-17) or 4.45.0 (SynGR's README pin, /scratch/yw8866/envs/syngr_tf445
first on PYTHONPATH); SYNGR_TF_EXPECT = the version the smoke check expects.

This file only
  * calls finetune_mask.train(args) with the args parsed by SynGR's own parsers (same CLI as its script/finetune.sh);
  * swaps transformers.Trainer for a subclass that appends ONE callback (nothing else changes: model, data, loss,
    optimiser, schedule, early stopping on validation loss, load_best_model_at_end, save_total_limit all as shipped):
      - after every evaluation (= every epoch, its own evaluation points) logs eval_loss + epoch + step to
        <output_dir>/syngr_evals.jsonl;
      - every --snap_every epochs saves the current weights + tokenizer to <output_dir>/snaps/ep<EEE>/seed<S>/ (a run dir
        that sbatch/baselines/run_baseline.sh OUTROOT=<output_dir>/snaps/ep<EEE> evaluates with our shared path);
  * exact resume (2026-12-19): checkpoints at every epoch end get wrap_state.pt; a clean stop (exit code 75, no final model) when the next
    epoch may not fit before SLURM_JOB_END_TIME; tested by resume_test.py (interrupted = uninterrupted);
  * --smoke_steps N: stop after N optimizer steps and write <output_dir>/smoke.json (gate: versions, effective batch, train
    examples per task, step times, peak memory, a collated masked batch, save -> reload with the eval loader = same params).
Selection rules: (a) SynGR's own = the model saved at the end (best validation loss, early stopping patience 10);
(b) ours = best validation HR@10 over the snapshots (evaluated afterwards, tools/syngr_report.py).
"""
import json
import os
import sys
import time

WRAP = {}
for k, default in (("--snap_every", "2"), ("--smoke_steps", "0"), ("--stop_at_epochs", "")):
    if k in sys.argv:
        i = sys.argv.index(k)
        WRAP[k] = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    else:
        WRAP[k] = default
SNAP = int(WRAP["--snap_every"])
SMOKE = int(WRAP["--smoke_steps"])
STOP_AT = {int(x) for x in WRAP["--stop_at_epochs"].split("+") if x}      # resume test only: clean stop after these epochs
SPLIT = int(os.environ.get("SYNGR_SPLIT", "1"))                          # chunks per micro-batch (memory only, same update; see training_step)
RC_PARTIAL = 75                                                          # exit code of a clean stop before the job's time limit
EXTRA_STATE = "wrap_state.pt"                                            # written LAST into a checkpoint = its completeness marker

import argparse  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

sys.path.insert(0, os.getcwd())
import finetune_mask  # noqa: E402  (SynGR, unchanged)
from utils import parse_dataset_args, parse_global_args, parse_train_args  # noqa: E402  (SynGR)

from models.model import SynergisticT5  # noqa: E402  (SynGR)
import fast_mask  # noqa: E402
import prefetch  # noqa: E402

HELPERS = int(os.environ.get("SYNGR_PREFETCH", "5"))                     # tokenisation helper processes (same batches), 0 = off

FAST = os.environ.get("SYNGR_FAST_MASK", "1")                            # 1 = batched masking (identical result), 0 = SynGR's loop, 2 = loop + compare
_orig_mask = SynergisticT5._get_dominant_mask


def _compare_mask(self, input_ids, attention_mask):
    st = torch.cuda.get_rng_state() if torch.cuda.is_available() else torch.get_rng_state()
    y = fast_mask.dominant_mask(self, input_ids, attention_mask)
    (torch.cuda.set_rng_state if torch.cuda.is_available() else torch.set_rng_state)(st)
    x = _orig_mask(self, input_ids, attention_mask)
    print("[maskcmp]", json.dumps({"n": len(x), "diff": int((x != y).any(1).sum()), "masked": int((x != input_ids).sum())}), flush=True)
    return x


if FAST != "0":
    SynergisticT5._get_dominant_mask = _compare_mask if FAST == "2" else fast_mask.dominant_mask
_Trainer = transformers.Trainer


class EpochStep(int):
    """global_step of a checkpoint written at an epoch end. The Trainer derives the epoch to resume from as global_step // floor(steps per
    epoch), which drifts when an epoch has one more update than the floor; here // gives the true epoch and % gives 0 (nothing to skip).
    Any arithmetic (+= 1) returns a plain int."""
    epoch = 0

    def __floordiv__(self, other):
        return self.epoch

    def __mod__(self, other):
        return 0


class SnapCallback(TrainerCallback):
    """Snapshots + eval log, and an exact resume at epoch boundaries. Besides what the Trainer saves (weights, optimizer, scheduler, RNG,
    trainer state) a checkpoint gets wrap_state.pt: GradScaler, the gradients left over from an incomplete accumulation group at the epoch
    end (4.47 carries them into the next epoch) and the early-stopping counter (4.47 restarts it at 0 on resume)."""

    def __init__(self, trainer):
        self.tr = trainer
        self.t0 = time.time()
        self.step_t = []
        self.t_epoch, self.epoch_s = time.time(), []
        end = os.environ.get("SLURM_JOB_END_TIME", "")
        self.deadline = float(end) if end.isdigit() else None

    def _stopper(self):
        return next(c for c in self.tr.callback_handler.callbacks if isinstance(c, transformers.EarlyStoppingCallback))

    def _raw(self):
        return self.tr.accelerator.unwrap_model(self.tr.model)

    def on_train_begin(self, args, state, control, **kw):
        self.t_epoch = time.time()
        ck = args.resume_from_checkpoint or RESUME["path"]
        if ck:
            w = torch.load(os.path.join(ck, EXTRA_STATE), map_location="cpu", weights_only=False)
            assert w["global_step"] == int(state.global_step), (w["global_step"], state.global_step)
            self._stopper().early_stopping_patience_counter = w["patience_counter"]
            if w["scaler"] is not None:
                self.tr.accelerator.scaler.load_state_dict(w["scaler"])
            for n, p_ in self._raw().named_parameters():
                if n in w["grads"]:
                    p_.grad = w["grads"][n].to(p_.device)
            print(f"[resume] {ck}: epoch {w['epoch']}, step {w['global_step']}, best {state.best_metric}, patience {w['patience_counter']}, "
                  f"scaler {w['scaler'] and w['scaler'].get('scale')}, left-over grads {len(w['grads'])}", flush=True)

    def on_save(self, args, state, control, **kw):
        if SMOKE or args.local_rank not in (-1, 0):
            return
        ck, ep = os.path.join(args.output_dir, f"checkpoint-{int(state.global_step)}"), int(round(state.epoch))
        sc = self.tr.accelerator.scaler
        w = {"global_step": int(state.global_step), "epoch": ep, "patience_counter": self._stopper().early_stopping_patience_counter,
             "scaler": sc.state_dict() if sc is not None else None,
             "grads": {n: p_.grad.detach().cpu().clone() for n, p_ in self._raw().named_parameters() if p_.grad is not None}}
        torch.save(w, os.path.join(ck, EXTRA_STATE + ".tmp"))
        os.replace(os.path.join(ck, EXTRA_STATE + ".tmp"), os.path.join(ck, EXTRA_STATE))
        now = time.time()
        self.epoch_s.append(now - self.t_epoch)
        self.t_epoch = now
        if control.should_training_stop or int(state.global_step) >= state.max_steps:
            return                                                       # finished: the Trainer loads the best model and saves it
        need = 1.25 * max(self.epoch_s[-3:]) + 900
        if ep in STOP_AT or (self.deadline and now + need > self.deadline):
            print(f"[partial] clean stop after epoch {ep} (epoch {self.epoch_s[-1] / 3600:.2f} h): resume from {ck}", flush=True)
            sys.stdout.flush()
            prefetch.stop()
            os._exit(RC_PARTIAL)                                         # no final save: the run dir must not look trained

    def _save(self, d):
        os.makedirs(d, exist_ok=True)
        m = self.tr.model
        m = m.module if hasattr(m, "module") else m
        m.save_pretrained(d, safe_serialization=True)
        self.tr.tokenizer.save_pretrained(d)

    def on_step_end(self, args, state, control, **kw):
        self.step_t.append(time.time())
        if SMOKE and state.global_step >= SMOKE:
            control.should_training_stop = True
            control.should_evaluate = False
            control.should_save = False
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        ep = int(round(state.epoch or 0))
        rec = {"epoch": ep, "epoch_float": state.epoch, "step": state.global_step, "eval_loss": (metrics or {}).get("eval_loss"),
               "best_metric": state.best_metric, "wall_s": time.time() - self.t0, "train_s": time.time() - self.t_epoch, "job": os.environ.get("SLURM_JOB_ID")}
        snap = SNAP > 0 and ep > 0 and ep % SNAP == 0
        if snap and args.local_rank in (-1, 0):
            self._save(os.path.join(args.output_dir, "snaps", f"ep{ep:03d}", f"seed{args.seed}"))
            rec["snapshot"] = True
        if args.local_rank in (-1, 0):
            with open(os.path.join(args.output_dir, "syngr_evals.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return control


RESUME = {"path": None}
_load_state = transformers.trainer_callback.TrainerState.load_from_json.__func__


def _load_json(cls, path):
    st = _load_state(cls, path)
    if RESUME["path"] and os.path.dirname(os.path.abspath(path)) == os.path.abspath(RESUME["path"]):
        g = EpochStep(st.global_step)
        g.epoch = int(round(st.epoch))
        st.global_step = g
    return st


transformers.trainer_callback.TrainerState.load_from_json = classmethod(_load_json)


class WrappedTrainer(_Trainer):
    _w = None

    def get_train_dataloader(self):
        if HELPERS <= 0:
            return super().get_train_dataloader()
        prefetch.start(self.data_collator, HELPERS)
        keep, self.data_collator = self.data_collator, prefetch.submit
        try:
            dl = super().get_train_dataloader()
        finally:
            self.data_collator = keep
        return prefetch.Lookahead(dl, 2 * HELPERS)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """SYNGR_SPLIT = n (2026-12-19): the shipped micro-batch of 2,048 needs > 80 GB; run it as n chunks, each loss weighted by its share of
        the examples. SynGR's losses are per-example means (2-way contrast with the example's own variants, no in-batch negatives; all labels
        have the same length) and padding is done for the whole micro-batch before, so the summed gradient is the same; batch size, accumulation
        and update count are untouched. Only the dropout draws differ. Checked by split_test.py."""
        n = inputs["input_ids"].shape[0]
        if SPLIT <= 1 or n < SPLIT:
            return super().training_step(model, inputs, *(() if num_items_in_batch is None else (num_items_in_batch,)))
        size, total = -(-n // SPLIT), 0.0
        lens = (inputs["labels"] != -100).sum(1)
        assert bool((lens == lens[0]).all()), "labels of different lengths: chunk weights would not be exact"
        try:
            for i in range(0, n, size):
                sub = {k: (v[i:i + size] if torch.is_tensor(v) and v.shape[:1] == (n,) else v) for k, v in inputs.items()}
                self._w = sub["input_ids"].shape[0] / n
                total = total + super().training_step(model, sub, *(() if num_items_in_batch is None else (num_items_in_batch,)))
        finally:
            self._w = None
        return total

    def compute_loss(self, model, inputs, *a, **k):
        out = super().compute_loss(model, inputs, *a, **k)
        if self._w is None:
            return out
        return (out[0] * self._w, *out[1:]) if isinstance(out, tuple) else out * self._w

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # transformers >= 4.46 passes num_items_in_batch into any forward with **kwargs (SynergisticT5 has one); SynGR forwards it to
        # T5ForConditionalGeneration.forward, which rejects it. Off = exactly how 4.47 trains a plain T5 (all our baselines). 4.45: no attribute.
        if hasattr(self, "model_accepts_loss_kwargs"):
            self.model_accepts_loss_kwargs = False
        self.snap_cb = SnapCallback(self)
        self.add_callback(self.snap_cb)
        if SMOKE:
            self.smoke_meta()

    def smoke_meta(self):
        """Gate facts recorded before training (written to smoke.json at the end)."""
        a = self.args
        ds = self.train_dataset.datasets
        per_task = {}
        for d in ds:
            per_task[getattr(d, "task", type(d).__name__)] = len(d)
        batch = self.data_collator([self.train_dataset[i] for i in range(len(self.train_dataset) - 8, len(self.train_dataset))])
        self._smoke = {
            "transformers": transformers.__version__, "torch": torch.__version__,
            "model_accepts_loss_kwargs": getattr(self, "model_accepts_loss_kwargs", "n/a (<4.46)"),
            "per_device_batch": a.per_device_train_batch_size, "grad_accum": a.gradient_accumulation_steps,
            "split": SPLIT, "fast_mask": FAST, "prefetch": HELPERS, "world_size": a.world_size, "effective_batch": a.per_device_train_batch_size * a.gradient_accumulation_steps * a.world_size,
            "lr": a.learning_rate, "epochs": a.num_train_epochs, "warmup_ratio": a.warmup_ratio, "weight_decay": a.weight_decay,
            "lr_scheduler": str(a.lr_scheduler_type), "fp16": a.fp16, "max_grad_norm": a.max_grad_norm, "seed": a.seed,
            "metric_for_best_model": a.metric_for_best_model, "load_best_model_at_end": a.load_best_model_at_end,
            "save_total_limit": a.save_total_limit, "eval_strategy": str(a.eval_strategy), "dataloader_num_workers": a.dataloader_num_workers,
            "train_examples_per_task": per_task, "train_examples": len(self.train_dataset), "valid_examples": len(self.eval_dataset),
            "callbacks": [type(c).__name__ for c in self.callback_handler.callbacks],
            "model_class": type(self.model).__name__, "alpha": self.model.alpha, "mask_ratio": self.model.mask_ratio,
            "temperature_used": self.model.temperature, "prompt_len": self.model.prompt_len,
            "last_examples_batch": {"keys": sorted(batch.keys()), "input_ids": list(batch["input_ids"].shape),
                                    "unimodal_input_ids": None if batch.get("unimodal_input_ids") is None else list(batch["unimodal_input_ids"].shape),
                                    "decoded_input_0": self.tokenizer.decode(batch["input_ids"][0][:40]),
                                    "decoded_unimodal_0": None if batch.get("unimodal_input_ids") is None else self.tokenizer.decode(batch["unimodal_input_ids"][0][:40]),
                                    "decoded_label_0": self.tokenizer.decode(batch["labels"][0][batch["labels"][0] >= 0])},
        }


def main():
    parser = argparse.ArgumentParser(description="LLMRec")       # = finetune_mask.py's __main__
    parser = parse_global_args(parser)
    parser = parse_train_args(parser)
    parser = parse_dataset_args(parser)
    args = parser.parse_args()
    RESUME["path"] = args.resume_from_checkpoint
    transformers.Trainer = WrappedTrainer
    finetune_mask.transformers.Trainer = WrappedTrainer
    created = {}
    orig_init = WrappedTrainer.__init__

    def keep(self, *a, **k):
        orig_init(self, *a, **k)
        created["tr"] = self
    WrappedTrainer.__init__ = keep
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    finetune_mask.train(args)
    if SMOKE:
        tr = created["tr"]
        res = dict(tr._smoke)
        st = tr.state
        res["steps_done"] = st.global_step
        res["losses"] = [h.get("loss") for h in st.log_history if "loss" in h]
        ts = tr.snap_cb.step_t
        res["sec_per_step"] = (ts[-1] - ts[0]) / (len(ts) - 1) if len(ts) > 1 else None
        res["wall_s"] = time.time() - t0
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        # save -> reload with the evaluation loader (test_ddp_save: T5ForConditionalGeneration.from_pretrained) -> same params
        d = os.path.join(args.output_dir, "smoke_snap", f"seed{args.seed}")
        tr.snap_cb._save(d)
        ref = {k: v.detach().float().cpu() for k, v in (tr.model.module if hasattr(tr.model, "module") else tr.model).state_dict().items()}
        m2 = transformers.T5ForConditionalGeneration.from_pretrained(d)
        sd2 = m2.state_dict()
        res["reload_same_params"] = bool(set(ref) == set(sd2) and all(torch.equal(ref[k], sd2[k].float()) for k in ref))
        res["reload_class"] = type(m2).__name__
        nan = any(l is not None and l != l for l in res["losses"])
        masks = any(t in args.tasks.split(",") for t in ("masktext", "maskimg"))
        res["unimodal_present"] = res["last_examples_batch"]["unimodal_input_ids"] is not None
        res["ok"] = bool(res["steps_done"] >= SMOKE and res["reload_same_params"] and not nan and res["transformers"] == os.environ.get("SYNGR_TF_EXPECT", "4.45.0")
                         and (res["unimodal_present"] or not masks))
        json.dump(res, open(os.path.join(args.output_dir, "smoke.json"), "w"), indent=1, default=str)
        print("[smoke]", json.dumps(res, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
