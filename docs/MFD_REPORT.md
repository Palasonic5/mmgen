# MFD stage 1 on Instruments: report

> **Parts A–C (1+3+3, wider search, multi-view augmentation, Arts) are §7–§12; summary in §7. MQL4GRec task mix on MFD: §13. Codebook-geometry-aware training: §14; what produced the Arts gain: §15; item-level encoder structure: §16; V2-MFD single changes, Instruments/Games, C + codebook init: §17; top-10 diversity and the LR-schedule check: §18; main method P1a, reproduction and results summary: §19; error decomposition, test-time view ensemble, dense head, seeds: §20; training-side view methods: §21; round-22 explorations: §22.**

Two-branch decoder (MFD) vs the MD chain-decoder control, same SID and training recipe.
Instruments, MD-RQ-VAE 1+2+2 v1 SID, seed 42. Written 2026-10-31.

Runs:
- MFD: `mmgen_runs/mfd/Instruments/mfd122_stage1/seed42/`
  - training job 21515330, which runs the sanity checks on an untrained model first;
  - evaluation job 21515331 → `eval_kf20/`;
  - paired analysis job 21528838 → `eval_kf20/paired_{valid,test}.json`.
- Control: `mmgen_runs/baselines/Instruments/md122_a05_ep500_reassign/seed42/`.
- Code: `macrec/mfd_model.py`, `mfd_data.py`, `finetune_mfd.py`, `mfd_eval.py`, `sbatch/mfd/*.sbatch`,
  `sbatch/tools/mfd_table.py`, `mfd_paired.py`.
- Commits: 15b6002, 4c30cb2, and the commit adding this report.

**Short answer.** MFD matches the chain decoder; it does not beat it.

| | test HR@10 / NDCG@10 | valid HR@10 / NDCG@10 | decode ms/user (H200) |
|---|---|---|---|
| MFD (c) merge | 0.1183 / 0.0926 | 0.1483 / 0.1138 | 6.7 |
| MFD (d) joint | 0.1177 / 0.0923 | 0.1460 / 0.1132 | 6.7 |
| MD chain decoder | 0.1181 / 0.0932 | 0.1476 / 0.1132 | 25.3 |

- MFD needs 3 decoder passes per user instead of 6, and decodes about 3.8× faster.
- Every MFD-vs-chain difference is inside the paired 95% CI (§3).
- The two models predict the shared code f equally well. In both, the target's f is outside the
  top 20 for about 65% of test users.
- **Coverage is the limiting factor (§5).**

---

## 1. Implementation as built

### 1.1 Model and training
- **SID.** `Instruments.index_md122_a05_ep500_reassign.json`, the locked v1 set. Each item is
  `[f; t1 t2; i1 i2]`, 5 tokens.
  - `train_mfd.sbatch` checks the data-dir copy against the v1 sha256 before training.
  - Nothing was regenerated.
- **Encoder input.** The same as the control: MACRec's `SeqRecDataset` (task `seqrec`, the same
  leave-one-out splits). The history is up to 20 items, as full SID token strings, tokenized by the
  same T5 tokenizer. The encoder runs once per example.
- **Decoder.** One T5 decoder (the control's config and checkpoint: d_model 128, 4+4 layers,
  6 heads) runs two sequences per example as two rows of one batched call:

  | branch | decoder input | targets |
  |---|---|---|
  | text | `[start, f, <T>, t1]` | `[f, –, t1, t2]` |
  | image | `[start, f, <I>, i1]` | `[–, –, i1, i2]` |

  - `start` = T5's `decoder_start_token_id`; `–` = ignored (−100).
  - `<T>` and `<I>` are two new vocabulary tokens. The hidden state at `<T>` predicts t1, and the
    one at `<I>` predicts i1.
  - The encoder output is repeated for the two rows. Each row uses T5's standard causal mask, so
    neither branch can see the other's codes.
- **Loss.** Mean token cross-entropy over the 5 targets per example (f, t1, t2, i1, i2).
  - f is a target only in the text row, so it is counted once.
  - The image row gets the same ground-truth f as input.
  - Output head: T5's tied LM head with a full-vocabulary softmax, as in the chain decoder.
- **Training path.** `finetune_mfd.py` calls the control's exact entry point:
  `finetune_ext.main()` → MACRec `finetune_contrastive.train()` → HF Trainer, with the control's
  arguments. Only three things are swapped in: the model class (`MFDT5`), the dataset (the target
  is the item id) and the collator (it builds the two sequences).
  - Identical to the control: AdamW, LR 5e-4, cosine schedule, warmup 0.01, weight decay 0.01,
    batch 256 × grad-accum 4, 200 epochs, early stopping with patience 10 on validation loss,
    best checkpoint by validation loss, seqrec only.
  - The resolved config is in `run_config.json`, written before training (git commit 4c30cb2,
    v1 sha256).
  - The job ran a frozen copy of `macrec/*.py`.
- **One evaluation-only setting.** `prediction_loss_only=True`, so validation keeps the loss
  without accumulating (B, 2, 4, V) logits. Training and checkpoint selection are unaffected.

### 1.2 Inference: three batched decoder passes per user, K_f = 20
- **Pass 1** `[start]` → log P(f). Only the 256 shared codes used in the catalog are considered;
  keep the top 20.
- **Pass 2** `[start, f, <T>]` and `[start, f, <I>]` for each kept f (40 sequences)
  → log P(t1 | f) and log P(i1 | f).
- **Pass 3** `[start, f, <T>, t1]` for every (f, t1) prefix in the catalog under a kept f, and
  likewise for (f, i1) → log P(t2 | f, t1) and log P(i2 | f, i1).
  - On test that is 585 text and 569 image prefixes per user on average.
- **Exact scoring.** Every catalog item whose f is kept is scored exactly; nothing is truncated
  before ranking:
  ```
  score = log P(f) + w_t·[log P(t1|f) + log P(t2|f,t1)] + w_i·[log P(i1|f) + log P(i2|f,i1)],   w_t = w_i = 1
  ```
  - All log-probabilities are full-vocabulary log-softmax values, as in the chain decoder's beam
    scores.
  - The scoring is vectorized with CSR prefix tables (`mfd_data.Catalog`).
- **Modes:**
  - (a) text only: `w_i = 0`.
  - (b) image only: `w_t = 0`.
  - (c) the top-20 lists of (a) and (b), merged with MQL4GRec's rule. The function is MACRec's own
    `ensemble.get_topk_results_ensemble`: an item in both lists scores (s_a + s_b)/2 + 1.
  - (d) joint: `w_t = w_i = 1`.
- **Ties** are broken by item id: sort by id, then a stable descending sort by score.
- **Metrics** come from MACRec's `evaluate.get_metrics_results`, the same function the baselines
  use.

### 1.3 Differences from `docs/MFD.md` (the Tmall MFD)

| # | Tmall MFD (`docs/MFD.md`) | stage 1 as built | why |
|---|---|---|---|
| 1 | behavior token `b`, `behavior_mlp`, CE(b), `w_b·logP(b)` | none | GOAL; Amazon has one behavior |
| 2 | PMQ / Query-f: learnable `q_f`, `q_t`, `q_i` slots plus a zero-init `decoder_slot_type_emb`; f read from `h(q_f)` | branch tokens `<T>` / `<I>` are ordinary vocabulary tokens; f is read from `h(start)`; no slot-type embedding | GOAL block layout `[BOS, f, <T>, t1, t2]` |
| 3 | one code per branch (3-level SID f / t / i), so one modality forward per root | **two codes per branch** (t1 t2, i1 i2): a 2-step chain *inside* each branch, so a third pass is needed | v1 SID is 1+2+2 |
| 4 | per-level `Linear` heads over that level's codebook | T5 tied LM head, full-vocabulary log-softmax; catalog restriction only at selection | same head and scoring convention as the chain control |
| 5 | encoder fed `inputs_embeds` of a stride-3/4 code stream | MACRec text-token history (SID token strings), identical to the control | GOAL; same encoder input as the control |
| 6 | dense `K_f × K_t × K_i` grid, or the G5 wide pool (audit path only), then `topk(K_pool)` | the G5 idea in the main path: every catalog item under the kept f is scored exactly; **no K_t, K_i or K_pool**; the ranked list is cut only at 20 | `MFD.md` §4b–4c: the wide pool was recommended, and K_pool was the binding cut on Tmall |
| 7 | τ (inference sweep), learned fusion | τ = 1, w = 1 fixed; no fusion | GOAL: nothing tuned, nothing chosen on test |
| 8 | Run-C warm-started from the plain MFD checkpoint | trained from scratch with the control's recipe | GOAL: same recipe as the control |
| 9 | loss CE(b) + CE(f) + CE(t\|f) + CE(i\|f) (sum of per-level means) | mean over the 5 target tokens, f counted once (f weight 1/5 of the loss) | GOAL: CE on f once + t1, t2 + i1, i2 |
| 10 | no history forcing on Amazon (Tmall-only) | none | GOAL |
| 11 | state accounting `(1 + K_f)`, or `(1 + 2K_f)` short passes under PMQ | 3 passes; 1 + 2·K_f + #prefixes sequences per user (1,195 on test); no KV cache (each pass re-runs its ≤4-token sequences) | follows from #3 and #6 |
| 12 | single-branch ablation `w_t, w_i ∈ {0, 1}` | the same, as modes (a) / (b); plus the new (c) C-style merge | GOAL |

**Note on (c).** MQL4GRec merges HF beam scores, which are length-normalized (sum / length). The
MFD (a)/(b) scores are raw sums over 3 tokens (f + two branch codes).
- So the "+1 if in both lists" bonus is about 3× smaller relative to the score spread than in C.
- The rule is applied as specified, untuned.

---

## 2. Sanity checks

All checks passed, both before training (on an untrained model) and after training (on the
trained model). Files: `sanity_untrained/sanity.json` and `eval_kf20/sanity.json`.

| check | untrained | trained |
|---|---|---|
| **1. Branch independence, text → image.** 8 test users; replace the text branch's t1 input with a random catalog t1 code; compare every image-branch logit (all positions, full vocabulary) | identical (max abs diff 0.0); text-branch logits changed | identical (0.0); changed |
| **1. Branch independence, image → text.** The same, replacing i1 | identical (0.0); changed | identical (0.0); changed |
| **2. Vectorized score = manual.** For 4 users, 5 random candidates plus the target if scored: joint score from `score_batch` (3-pass inference) vs a manual sum of 5 log-softmax values from one training-style forward of the item's two sequences | 20 pairs, max abs diff 7.6e-6 (tol 1e-4) | 22 pairs, 7.6e-6 |
| **3. f loss counted once.** 5 targets per example; the image row's f label is ignored; text f target = image f input; model loss = manual mean over the 5 targets | 10.871969 vs 10.871970 (diff 9.5e-7) | 1.6439203 vs 1.6439205 (diff 2.4e-7) |

**First attempt failed check 1; reported, not worked around.**
- In the first submission (jobs 21513722 / 21513777, commit 15b6002), the untrained-model
  independence check returned:
  - `other_branch_identical: true`;
  - but also `modified_branch_changed: false`, so the check itself had no power.
- **Cause.** HF `resize_token_embeddings` (mean-resizing) gives every added token (all 1,280 SID
  codes plus `<T>` and `<I>`) the same embedding row. An untrained model therefore cannot tell
  one code from another, and replacing a code changes nothing.
  - A CPU debug run confirmed the decoder is not at fault: with distinct embeddings, changing the
    text t1 input changes the text logits at that position. Earlier positions and every
    image-branch logit stay bit-identical.
- **Fix (commit 4c30cb2).** Only the untrained *sanity copy* (`mfd_eval.py --random_init`) gets
  distinct random rows for the added tokens.
  - Training and the model are unchanged.
  - The chain control starts from the same identical new-token rows, so both models start alike.
  - `modified_branch_changed` remains a required condition of the check.
- Chain after the fix: dry run 21515329 → training 21515330 → evaluation 21515331, all
  successful.

---

## 3. Results

Instruments, seed 42, test with validation next to it. Generated by `sbatch/tools/mfd_table.py`;
the table is also saved as `eval_kf20/mfd_table.json`.
- Every row is a seed-42 run.
- C/D "best single list" is chosen by **validation** HR@10 (image for both).
- ms/user is GPU time inside decoding, measured on an H200.

| method | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | valid HR@10 / NDCG@10 | decoder passes / user | ms / user |
|---|---|---|---|---|---|---|---|---|
| MFD (a) text only | 0.0729 | 0.0991 | 0.1170 | 0.0862 | 0.0919 | 0.1456 / 0.1130 | 3 | 6.7 |
| MFD (b) image only | 0.0732 | 0.0981 | 0.1169 | 0.0858 | 0.0919 | 0.1448 / 0.1119 | 3 | 6.7 |
| MFD (c) C-style merge of (a)+(b) | 0.0732 | 0.0994 | 0.1183 | 0.0865 | 0.0926 | 0.1483 / 0.1138 | 3 | 6.7 (+0.3 CPU merge) |
| **MFD (d) joint** | 0.0730 | 0.0986 | 0.1177 | 0.0862 | 0.0923 | 0.1460 / 0.1132 | 3 | 6.7 |
| MD 1+2+2 chain decoder | 0.0751 | 0.0984 | 0.1181 | 0.0869 | 0.0932 | 0.1476 / 0.1132 | 6 | 25.3 |
| A TIGER-text | 0.0655 | 0.0929 | 0.1131 | 0.0794 | 0.0859 | 0.1419 / 0.1080 | 5 | 21.7 |
| B TIGER-image | 0.0689 | 0.0915 | 0.1120 | 0.0801 | 0.0867 | 0.1383 / 0.1065 | 5 | 22.3 |
| E-raw | 0.0676 | 0.0928 | 0.1132 | 0.0805 | 0.0870 | 0.1401 / 0.1074 | 5 | 20.7 |
| E-norm | 0.0651 | 0.0877 | 0.1055 | 0.0765 | 0.0822 | 0.1352 / 0.1035 | 5 | 21.5 |
| C MQL4GRec, best single list (image) | 0.0781 | 0.1036 | 0.1271 | 0.0908 | 0.0984 | 0.1581 / 0.1203 | 5 | 21.6 |
| C MQL4GRec, merged | 0.0780 | 0.1064 | 0.1301 | 0.0921 | 0.0998 | 0.1598 / 0.1206 | 2 × 5 | 43.3 |
| D MACRec, best single list (image) | 0.0788 | 0.1068 | 0.1302 | 0.0930 | 0.1006 | 0.1591 / 0.1202 | 5 | 21.7 |
| D MACRec, merged | 0.0799 | 0.1090 | 0.1321 | 0.0947 | 0.1021 | 0.1589 / 0.1207 | 2 × 5 | 43.2 |

**How to read the rows.**
- All MFD modes come from the same three passes. The ms/user is measured for (d); (a) and (b) are
  sub-sums of the same scores.
- The chain and the baselines decode with 20 beams. For the chain, 6 passes means 6 steps
  × 20 beams = 120 hypothesis evaluations per user.
- MFD's 3 passes evaluate 1 + 40 + about 1,154 short sequences per user (one batched call per
  pass). Peak GPU memory is 10.9 GB at 64 users per batch.
- E-norm on Instruments is the byte-identical final-epoch rerun (`tiger_fnormj_ep500`).
- C/D rows are multi-task models. Per the C/D-gap controls (`docs/MDRQVAE_REPORT.md` §5.2), their
  lead comes from the training recipe, not from decoding.

**Paired comparison with the chain decoder** (same 17,112 test users; 2,000 bootstrap resamples;
`eval_kf20/paired_test.json`):

| MFD mode − chain | test ΔHR@10 [95% CI] | test ΔNDCG@10 [95% CI] | test users won / lost at HR@10 | valid ΔHR@10 [95% CI] | valid ΔNDCG@10 [95% CI] |
|---|---|---|---|---|---|
| (a) text | −0.0011 [−0.0043, +0.0018] | −0.0013 [−0.0032, +0.0004] | 354 / 373 | −0.0020 [−0.0054, +0.0011] | −0.0002 [−0.0020, +0.0016] |
| (b) image | −0.0012 [−0.0043, +0.0019] | −0.0013 [−0.0032, +0.0004] | 366 / 386 | −0.0028 [−0.0060, +0.0004] | −0.0013 [−0.0031, +0.0005] |
| (d) joint | −0.0004 [−0.0036, +0.0026] | −0.0009 [−0.0028, +0.0008] | 368 / 375 | −0.0016 [−0.0049, +0.0016] | −0.0001 [−0.0020, +0.0019] |

- Every interval contains 0. On this seed MFD and the chain decoder are statistically
  indistinguishable.
- The two models also hit largely different users: about 370 users each way of roughly 2,000
  hits.
- Mode (c) is not in the paired table: its merged lists are rebuilt inside `mfd_eval.py` and not
  saved per user. Its test HR@10 is +0.0002 versus the chain, so it falls inside the same range.

**Coverage and ranking given coverage**, per MFD mode. Coverage = the target item's f is among the
20 kept shared codes; it is the same for all modes because they share pass 1.

| mode | test coverage | test HR@10 given coverage | valid coverage | valid HR@10 given coverage |
|---|---|---|---|---|
| (a) text | 0.3461 | 0.3380 | 0.3815 | 0.3816 |
| (b) image | 0.3461 | 0.3378 | 0.3815 | 0.3794 |
| (c) merge | 0.3461 | 0.3419 | 0.3815 | 0.3886 |
| (d) joint | 0.3461 | 0.3400 | 0.3815 | 0.3827 |

- For every mode, HR@10 = coverage × HR@10 given coverage exactly, since a user whose target f is
  not kept can never hit.
- **Ties in the single-branch modes.** Test users with equal scores among ranks 1–11:
  - (a) text: 3,399 of 17,112 (19.9%);
  - (b) image: 6,360 (37.2%).
  - Validation: 3,338 and 5,992.
  - Cause: items that share (f, t1, t2) in mode (a), or (f, i1, i2) in mode (b), get identical
    scores, and ranking falls back to item id.
  - Those items are distinguished only by the other branch's codes, which the single-branch mode
    ignores.
  - Mode (c) inherits these ties; mode (d) uses all five codes, which are unique per item.

**f prediction, MFD vs chain decoder** (the chain's f = its first decoding step, restricted to
catalog f codes; same users):

| | test f top-1 | test f top-20 | valid f top-1 | valid f top-20 |
|---|---|---|---|---|
| MFD pass 1 | 0.0952 | 0.3461 | 0.1121 | 0.3815 |
| chain decoder, step 1 | 0.0992 | 0.3515 | 0.1143 | 0.3874 |
| chain decoder: target f among the f's of its 20 final beams | — | 0.2795 | — | 0.3184 |

- The chain's beams keep fewer distinct f than 20, so its effective coverage is 0.2795.
- The chain's HR@10 given that coverage is 0.4226 on test and 0.4635 on validation.
- The two "given coverage" numbers are on **different user sets**. The same-user comparison is
  §5.
- **Bug found and fixed in the paired script, no published number affected.**
  - The chain's `save_seqrec_20.json` stores users in sampler order, so `all_users[k]` = dataset
    index. The first `mfd_paired.py` run (job 21521214) stopped on its own order assertion.
  - The fix aligns users by `all_users` and checks every target. A second run (21523062) had a
    shadowed loop variable in the beam-f coverage check; it reported 0.026 instead of 0.2795.
  - The final run is 21528838.
  - `mfd_eval.py`'s own chain diagnostic reads each user's beams with that user's target, so it
    never depended on order.

---

## 4. Training cost vs the chain-decoder control

| | MFD stage 1 | MD chain control |
|---|---|---|
| training examples per epoch | 84,890 | 84,890 |
| decoder sequences per epoch | 169,780 (2 per example, 4 positions each = 8 decoder positions) | 84,890 (1 per example, 6 positions: 5 SID tokens + EOS) |
| optimizer steps | 16,102 (194 epochs; early stop, patience 10) | 16,019 (193 epochs; early stop) |
| best checkpoint | epoch 184 (step 15,272) | epoch 183 (step 15,189) |
| training wall-clock (`train_runtime`) | 5,264 s on an H200 (job 21515330, alone on the GPU) | 4,256 s on an H100, sharing the GPU with packed runs |
| steps / s | 3.15 | 3.90 |

- Both runs used the same number of epochs and examples, and early-stopped within one epoch of
  each other.
- MFD processes 2× the decoder sequences, and about 1.33× the decoder positions (8 vs 6), per
  example. The encoder runs once in both.
- The wall-clock times come from different GPUs and contention levels, so they are **not
  comparable**. The per-step cost is roughly 1.2–1.3× the chain's: steps/s is 19% lower even on
  the faster GPU.
- The decoder is a small part of a 13M-parameter T5 step, so the training cost is of the same
  order.
- The job's total of 1 h 30 min includes the untrained sanity checks (about 1 min) and loading.

---

## 5. What limits the result: coverage

**Verdict.** The binding constraint is **coverage, set by how well the shared code f is
predicted**, and it binds equally hard for both decoders.
- Ranking given coverage is at the chain's level: slightly behind on the same users, but too
  little to decide the outcome.
- All numbers below are test; validation shows the same pattern (`paired_valid.json`).
- Source: `eval_kf20/paired_test.json`. In this file the target-f rank comes from each model's own
  first step (MFD pass 1; chain decoding step 1).

**1. Most users are lost at f, and both models lose them.**

| target f rank (own model) | MFD users | MFD (d) HR@10 | chain users | chain HR@10 |
|---|---|---|---|---|
| 1 | 1,629 | 0.749 | 1,697 | 0.768 |
| 2–5 | 1,381 | 0.226 | 1,366 | 0.240 |
| 6–20 | 2,913 | 0.165 | 2,952 | 0.132 |
| > 20 | **11,189 (65.4%)** | **0** | **11,097 (64.9%)** | **0** |

- For 65% of test users the target's shared code is not among either model's top 20, and neither
  model ever recovers those users. The chain gets only 1.6% HR@10 on users MFD does not cover.
- MFD's coverage of 0.346 caps its HR@10 at 0.346. It reaches 0.118.
- The f head is equally good in both models:

  | | f top-1 | f top-20 |
  |---|---|---|
  | MFD | 0.095 | 0.346 |
  | chain | 0.099 | 0.352 |

  The target f is in both models' top 20 for 27.9% of users.

**2. Raising K_f is not the fix.**
- HR@10 falls steeply with the target f's rank: 0.75 at rank 1, 0.23 at ranks 2–5, 0.17 at
  ranks 6–20.
- Users whose f would only enter at ranks beyond 20 carry an even lower log P(f), so they would
  rarely reach the top 10. More K_f mostly buys pool size, not hits.
- The constraint is the f prediction itself: top-1 accuracy is only 0.095 over 256 codes.

**3. Ranking given coverage, on the same users.** Users whose target f is in MFD's top 20
**and** among the f's of the chain's 20 final beams: 3,989 test users (4,682 valid).

| | chain | MFD (a) text | MFD (b) image | MFD (d) joint |
|---|---|---|---|---|
| test HR@10, same users | 0.463 | 0.455 | 0.453 | 0.450 |
| valid HR@10, same users | 0.505 | 0.494 | 0.492 | 0.488 |

- On identical users, MFD's ranking is 0.008–0.017 behind the chain.
- MFD makes this up by **covering more users**: 5,923 users vs the chain's 4,782 (target f among
  its beams). The chain's beam search drops f codes that MFD keeps and scores exactly.
- On the users MFD covers, MFD's HR@10 is 0.340 against the chain's 0.312.
- The two effects cancel to the null result in §3.

**What this implies for the next stage.**
- Better f prediction or a better ranker (fusion, calibration) moves both models alike.
- What separates MFD from the chain is a small within-coverage ranking deficit, against a cost
  that is about 3.8× lower at decode time.

---

## 6. Open items
- One seed. MFD vs chain needs 3 seeds (42/43/44) and the paired CI per seed, per the seed
  policy (`AGENTS.md` §1).
- K_f = 20 was fixed by the GOAL. Done: the K_f × weight sweep (chosen on validation) is Part B, §9.
- Arts: done in Part C (§10). Games is not run yet.

---

# Parts A–C (2026-10-31): 1+3+3, wider search, multi-view augmentation

Seed 42 throughout, locked v1 SID sets (hash checked before every training and evaluation run).
Everything on test was evaluated once, with settings chosen on validation.

Runs (all under `mmgen_runs/`):
- Part A: `mfd/Instruments/mfd133_stage1/seed42/` (pack-train job 21531817; eval 21544744 → `eval_kf20/`;
  sweep 21544747 → `sweep/`).
- Part B: `mfd/Instruments/mfd122_stage1/seed42/sweep/` (job 21531816) and the 1+3+3 sweep above.
- Part C: `mfd/{Instruments,Arts}/mfd122_mv/seed42/`, `mfd/Arts/mfd122_stage1/seed42/` and
  `baselines/{Instruments,Arts}/mdmv122/seed42/` (pack-train jobs 21531817, 21531818; evals 21544748,
  21545630–33, 21548914–17, 21548934/36; Part B setting applied in `sweep_applied/`).
- Paired bootstrap of all comparisons: `mfd/paired_parts.json` (`sbatch/tools/mfd_paired_parts.py`, CPU job
  `sbatch/mfd/paired_parts.sbatch`; 2,000 resamples over the same users, joint mode).
- Tables: `sbatch/tools/mfd_parts_table.py` → `mfd/parts_tables.json`.
- Code: `macrec/mfd_data.py` / `mfd_eval.py` (any 1+L+L SID), `macrec/mfd_sweep.py`, `macrec/mv_aug_data.py`,
  `sbatch/mfd/{pack_mfd_train.sbatch,run_mfd_train.sh,sweep_mfd.sbatch}`.

## 7. Summary

| | Instruments test HR@10 / NDCG@10 | Arts test HR@10 / NDCG@10 |
|---|---|---|
| MD 1+2+2 chain (6 passes, ~25 ms/user) | 0.1181 / 0.0932 | 0.1059 / 0.0739 |
| MD 1+2+2 chain + multi-view aug | 0.1188 / 0.0940 | 0.1061 / 0.0736 |
| MFD 1+2+2, K_f = 20, w = 1 (stage 1 setting; 3 passes, 7–8 ms/user) | 0.1177 / 0.0923 | 0.0990 / 0.0685 |
| MFD 1+2+2, Part B setting (K_f = 100, w = 1 / 0.5 / 0.5; 29–37 ms/user) | 0.1210 / 0.0936 | 0.1044 / 0.0705 |
| MFD 1+2+2 + multi-view aug, K_f = 20 | 0.1208 / 0.0948 | 0.1023 / 0.0710 |
| **MFD 1+2+2 + multi-view aug, Part B setting** | **0.1237 / 0.0959** | **0.1066 / 0.0729** |
| MFD 1+3+3, K_f = 20 (4 passes, 21.4 ms/user) | 0.1196 / 0.0931 | — |
| MFD 1+3+3, its own Part B setting (K_f = 256, w = 1 / 1 / 0.5; 169 ms/user) | 0.1221 / 0.0938 | — |
| MD 1+3+3 chain (8 passes, 32.0 ms/user) | 0.1161 / 0.0916 | — |
| D MACRec best single list / merged | 0.1302 / 0.1006, 0.1321 / 0.1021 | 0.1236 / 0.0883, 0.1277 / 0.0912 |

- **Instruments:** MFD + augmentation at the Part B setting beats the chain decoder by +0.0056 HR@10
  [95% CI +0.0025, +0.0088] and +0.0027 NDCG@10 [+0.0010, +0.0043]. The gap holds on validation
  (+0.0065 [+0.0033, +0.0098]). It also beats the augmented chain (+0.0049 [+0.0020, +0.0081]).
- **Arts:** MFD does not beat the chain. Plain MFD at K_f = 20 is clearly worse (−0.0069 [−0.0101, −0.0040]).
  The Part B setting plus augmentation only closes the gap: +0.0006 [−0.0024, +0.0036], a tie.
- **1+3+3 (Part A):** MFD beats the 1+3+3 chain at K_f = 20 (+0.0035 [+0.0007, +0.0062]) with half the
  decoder passes (4 vs 8) and 0.67× the time (21.4 vs 32.0 ms/user). On validation the gap is +0.0012
  [−0.0016, +0.0040], so treat it as weak. 1+3+3 does not beat MFD 1+2+2 at its own K_f.
- **Wider search (Part B)** gains +0.003 to +0.005 HR@10 over K_f = 20, w = 1 for every MFD model (paired CIs
  exclude 0 on test for the three non-augmented models). Most of that comes from the weights, not from K_f (§9).
- **Augmentation (Part C)** helps MFD a little: +0.003 HR@10 on both datasets at K_f = 20 (test CIs just exclude 0;
  validation +0.0025 and −0.0003, not significant) and +0.0025 NDCG@10 on both (significant). It does not help the
  chain (+0.0007 Instruments, +0.0001 Arts). It barely moves f prediction (§10).
- **The C/D gap is still open:** best MFD vs D's best single list is −0.0065 HR@10 on Instruments and −0.0170
  on Arts.
- **Caveat:** one seed. The Instruments MFD-vs-chain result needs seeds 43/44 before it is a claim.

## 8. Part A: MFD on the 1+3+3 SID (Instruments)

**Setup.** Exactly the stage-1 recipe (§1.1) on the locked 1+3+3 v1 set; only the SID changes.
- Each branch is a 3-code chain: text [start, f, <T>, t1, t2] → [f, −, t1, t2, t3]; image likewise with f
  not scored. Decoder sequence length 5 instead of 4.
- Inference: 1 + L = **4 decoder passes**. Pass 1 scores f, pass 2 runs [start, f, <B>] for the kept K_f
  codes, passes 3 and 4 score every **catalog prefix** (f, c1) and (f, c1, c2) of each branch in one batch.
  Scoring stays exact over the catalog. At K_f = 20 that is 2,916 decoder sequences per user (passes 3–4: 1,460
  text and 1,415 image prefixes), against 1,195 for 1+2+2 (585 + 569 prefixes in pass 3).
- Training: 16,600 optimizer steps (all 200 epochs, best checkpoint 16,268), 84,890 examples and 169,780
  decoder sequences per epoch, 8,693 s on a shared H100 (packed with the Arts run; wall-clock contended).
  The 1+3+3 chain control: 16,600 steps, 5,107 s.

**Sanity checks** (`sanity_untrained/sanity.json` before training, `eval_kf20/sanity.json` on the trained model):
all pass.
- Branch independence: changing the text branch's code leaves the image branch's scores identical
  (max |diff| 0.0) and vice versa.
- f is scored once: 7 targets per example (1 + 3 + 3), the image branch's f position ignored.
- Exact scoring: 22 (user, item) pairs re-scored by teacher forcing, max |diff| 2.3e-5 (tolerance 1e-4).

**Results** (Instruments, test with validation next to it; ms/user = GPU time on an H200):

| method | test HR@10 / NDCG@10 | valid HR@10 / NDCG@10 | decoder passes / user | ms / user |
|---|---|---|---|---|
| MFD 1+3+3 (text) | 0.1171 / 0.0915 | 0.1435 / 0.1103 | 4 | 21.4 (H200) |
| MFD 1+3+3 (image) | 0.1185 / 0.0925 | 0.1443 / 0.1103 | 4 | 21.4 (H200) |
| MFD 1+3+3 (merge) | 0.1194 / 0.0926 | 0.1445 / 0.1106 | 4 | 21.4 (H200) |
| MFD 1+3+3 (joint) | 0.1196 / 0.0931 | 0.1448 / 0.1110 | 4 | 21.4 (H200) |
| MD 1+3+3 chain | 0.1161 / 0.0916 | 0.1435 / 0.1105 | 8 | 32.0 (H200) |
| MFD 1+2+2 (text) | 0.1170 / 0.0919 | 0.1456 / 0.1130 | 3 | 6.7 (H200) |
| MFD 1+2+2 (image) | 0.1169 / 0.0919 | 0.1448 / 0.1119 | 3 | 6.7 (H200) |
| MFD 1+2+2 (merge) | 0.1183 / 0.0926 | 0.1483 / 0.1138 | 3 | 6.7 (H200) |
| MFD 1+2+2 (joint) | 0.1177 / 0.0923 | 0.1460 / 0.1132 | 3 | 6.7 (H200) |
| MD 1+2+2 chain | 0.1181 / 0.0932 | 0.1476 / 0.1132 | 6 | 25.3 (H200) |

- MFD 1+3+3 joint vs the 1+3+3 chain, paired: test +0.0035 HR@10 [+0.0007, +0.0062], NDCG +0.0014
  [−0.0002, +0.0030]; valid +0.0012 [−0.0016, +0.0040].
- f prediction is the same as the chain's: test f top-1 0.093 vs 0.094, top-20 0.359 vs 0.357.
- Cost: 4 passes and 21.4 ms/user vs 8 passes and 32.0 ms/user for the chain, peak 14.1 GB. MFD 1+3+3 is 3.2×
  slower than MFD 1+2+2 (6.7 ms) because passes 3–4 run over all catalog prefixes of depth 1 and 2.
- 1+3+3 vs 1+2+2 MFD: +0.0019 HR@10 on test, −0.0012 on validation. No evidence the deeper SID helps MFD.

## 9. Part B: wider search, inference only

**Method.**
- score = w_f · log P(f) + w_t · (text-branch log-probs) + w_i · (image-branch log-probs), over every catalog
  item whose f is among the kept K_f.
- Grid: K_f ∈ {20, 50, 100, all 256} × w_f ∈ {0.5, 0.75, 1.0} × w_t, w_i ∈ {0.5, 1.0, 1.5} (108 joint settings,
  plus text-only and image-only at w = 1).
- One exact pass at K_f = 256 on **validation** gives every item's three terms and its f's rank; each setting
  is then ranked by masking items whose f rank ≥ K_f. This is identical to running inference at that K_f:
  the real K_f path was also run for each K_f, and its ranks matched the sweep's for every user (0
  mismatches at every K_f, both models).
- ONE setting chosen: max valid HR@10, tie-break NDCG@10. Test was run once, with that setting and the
  stage-1 reference. Timing and peak memory come from the real K_f path on an H200 (batch 64).

### 9.1 Instruments 1+2+2 (stage-1 model)

| K_f | w_f / w_t / w_i | valid HR@10 / NDCG@10 | coverage | HR@10 among covered | ms / user (H200) | peak GPU mem (GB) |
|---|---|---|---|---|---|---|
| 20 | 1 / 1 / 1 | 0.1460 / 0.1132 | 0.381 | 0.383 | 6.6 | 10.9 |
| 20 | 1.0 / 0.5 / 0.5 (best at this K_f) | 0.1487 / 0.1140 | 0.381 | 0.390 | 6.6 | 10.9 |
| 50 | 1 / 1 / 1 | 0.1469 / 0.1135 | 0.586 | 0.251 | 15.3 | 11.0 |
| 50 | 1.0 / 0.5 / 0.5 (best at this K_f) | 0.1497 / 0.1145 | 0.586 | 0.255 | 15.3 | 11.0 |
| 100 | 1 / 1 / 1 | 0.1472 / 0.1135 | 0.785 | 0.188 | 28.6 | 11.2 |
| 100 | 1.0 / 0.5 / 0.5 (best at this K_f) | 0.1498 / 0.1145 | 0.785 | 0.191 | 28.6 | 11.2 |
| 256 | 1 / 1 / 1 | 0.1471 / 0.1135 | 1.000 | 0.147 | 58.7 | 11.6 |
| 256 | 1.0 / 0.5 / 0.5 (best at this K_f) | 0.1498 / 0.1145 | 1.000 | 0.150 | 58.7 | 11.6 |

Text-only / image-only (w = 1) per K_f, valid HR@10: K_f=20: text 0.1456, image 0.1448; K_f=50: text 0.1477, image 0.1459; K_f=100: text 0.1477, image 0.1462; K_f=256: text 0.1477, image 0.1462

Chosen on validation: **K100_wf1.0_wt0.5_wi0.5** (valid 0.1498 / 0.1145).

HR@10 by the target f's rank (users in brackets):

| setting | 1 | 2-5 | 6-20 | 21-50 | 51-100 | 101-256 |
|---|---|---|---|---|---|---|
| valid, K_f=20, w=1 | 0.764 (1918) | 0.313 (1550) | 0.179 (3060) | 0.000 (3504) | 0.000 (3395) | 0.000 (3685) |
| valid, chosen | 0.804 (1918) | 0.315 (1550) | 0.132 (3060) | 0.034 (3504) | 0.002 (3395) | 0.000 (3685) |
| test, K_f=20, w=1 | 0.749 (1629) | 0.226 (1381) | 0.165 (2913) | 0.000 (3505) | 0.000 (3577) | 0.000 (4107) |
| test, chosen | 0.786 (1629) | 0.232 (1381) | 0.120 (2913) | 0.033 (3505) | 0.001 (3577) | 0.000 (4107) |

Test (the chosen setting evaluated once):

| MFD setting | test HR@10 / NDCG@10 | coverage | HR@10 among covered | passes | ms / user (H200) | peak GPU mem (GB) |
|---|---|---|---|---|---|---|
| K_f=20, w=1 | 0.1177 / 0.0923 | 0.346 | 0.340 | 3 | 6.8 | 10.9 |
| chosen K100_wf1.0_wt0.5_wi0.5 | 0.1210 / 0.0936 | 0.760 | 0.159 | 3 | 29.2 | 11.2 |

- Paired, test: chosen vs K_f = 20, w = 1: +0.0033 HR@10 [+0.0011, +0.0054]; chosen vs the chain: +0.0029
  [−0.0004, +0.0060] (not significant).
- **The gain is from the weights, not from K_f.** At w = 1, K_f 20 → 256 moves valid HR@10 only 0.1460 → 0.1471
  while coverage goes 0.38 → 1.00. At K_f = 20, the chosen weights alone reach 0.1487 (of the 0.1498 total).
  Halving the branch weights means trusting f more: the biggest change is for users whose f is ranked 1
  (valid HR@10 0.764 → 0.804).
- Newly covered users are almost never hit: f rank 21–50 → 0.034, 51–100 → 0.002, 101–256 → 0.
- Cost: K_f = 100 is 4.3× the time of K_f = 20 (28.6 vs 6.6 ms/user, valid) for the K_f part of the gain;
  the weights are free.

### 9.2 Instruments 1+3+3 (Part A model)

| K_f | w_f / w_t / w_i | valid HR@10 / NDCG@10 | coverage | HR@10 among covered | ms / user (H200) | peak GPU mem (GB) |
|---|---|---|---|---|---|---|
| 20 | 1 / 1 / 1 | 0.1448 / 0.1110 | 0.386 | 0.375 | 20.9 | 14.1 |
| 20 | 1.0 / 0.5 / 1.5 (best at this K_f) | 0.1457 / 0.1112 | 0.386 | 0.377 | 20.9 | 14.1 |
| 50 | 1 / 1 / 1 | 0.1477 / 0.1117 | 0.593 | 0.249 | 48.2 | 14.4 |
| 50 | 0.75 / 0.5 / 0.5 (best at this K_f) | 0.1481 / 0.1120 | 0.593 | 0.250 | 48.2 | 14.4 |
| 100 | 1 / 1 / 1 | 0.1470 / 0.1115 | 0.796 | 0.185 | 88.0 | 14.7 |
| 100 | 0.75 / 0.5 / 0.5 (best at this K_f) | 0.1486 / 0.1122 | 0.796 | 0.187 | 88.0 | 14.7 |
| 256 | 1 / 1 / 1 | 0.1471 / 0.1116 | 1.000 | 0.147 | 165.2 | 15.5 |
| 256 | 1.0 / 1.0 / 0.5 (best at this K_f) | 0.1488 / 0.1124 | 1.000 | 0.149 | 165.2 | 15.5 |

Text-only / image-only (w = 1) per K_f, valid HR@10: K_f=20: text 0.1435, image 0.1443; K_f=50: text 0.1456, image 0.1453; K_f=100: text 0.1460, image 0.1453; K_f=256: text 0.1462, image 0.1455

Chosen on validation: **K256_wf1.0_wt1.0_wi0.5** (valid 0.1488 / 0.1124).

HR@10 by the target f's rank (users in brackets):

| setting | 1 | 2-5 | 6-20 | 21-50 | 51-100 | 101-256 |
|---|---|---|---|---|---|---|
| valid, K_f=20, w=1 | 0.745 (1865) | 0.297 (1592) | 0.195 (3150) | 0.000 (3545) | 0.000 (3474) | 0.000 (3486) |
| valid, chosen | 0.747 (1865) | 0.276 (1592) | 0.144 (3150) | 0.053 (3545) | 0.019 (3474) | 0.002 (3486) |
| test, K_f=20, w=1 | 0.746 (1597) | 0.223 (1385) | 0.173 (3159) | 0.000 (3612) | 0.000 (3652) | 0.000 (3707) |
| test, chosen | 0.746 (1597) | 0.196 (1385) | 0.124 (3159) | 0.042 (3612) | 0.019 (3652) | 0.003 (3707) |

Test (the chosen setting evaluated once):

| MFD setting | test HR@10 / NDCG@10 | coverage | HR@10 among covered | passes | ms / user (H200) | peak GPU mem (GB) |
|---|---|---|---|---|---|---|
| K_f=20, w=1 | 0.1196 / 0.0931 | 0.359 | 0.333 | 4 | 21.4 | 14.1 |
| chosen K256_wf1.0_wt1.0_wi0.5 | 0.1221 / 0.0938 | 1.000 | 0.122 | 4 | 168.6 | 15.5 |

- Paired, test: chosen vs K_f = 20, w = 1: +0.0026 HR@10 [+0.0003, +0.0052]; vs the 1+3+3 chain: +0.0061
  [+0.0029, +0.0091].
- Here K_f matters more than the weights: at w = 1, K_f 20 → 50 gives 0.1448 → 0.1477 on validation; the
  best weights at K_f = 20 give only 0.1457. Users with f rank 21–50 reach 0.053 (vs 0.034 for 1+2+2).
- **The chosen setting is expensive:** K_f = 256 costs 165–169 ms/user (8× K_f = 20) and 15.5 GB. On validation
  K_f = 50 (w = 0.75 / 0.5 / 0.5) is within 0.0007 HR@10 of it at 48 ms/user. The rule picks the maximum, so
  0.1221 is the reported number; a cost-constrained rule would pick K_f = 50.

### 9.3 Chosen settings next to stage 1 and the chain (test)

| model | stage 1 (K_f = 20, w = 1) | Part B chosen (valid) | test with chosen setting | ms/user | chain (passes, ms/user) |
|---|---|---|---|---|---|
| MFD 1+2+2 | 0.1177 / 0.0923 | K_f = 100, w = 1 / 0.5 / 0.5 | **0.1210 / 0.0936** | 29.2 | 0.1181 / 0.0932 (6, 25.3) |
| MFD 1+3+3 | 0.1196 / 0.0931 | K_f = 256, w = 1 / 1 / 0.5 | **0.1221 / 0.0938** | 168.6 | 0.1161 / 0.0916 (8, 32.0) |

## 10. Part C: multi-view history augmentation

**Setup.**
- Every training example appears three times per epoch: history as the full view [f t1 t2 i1 i2], as the
  text view [f t1 t2], and as the image view [f i1 i2]. The view is per sequence (the whole history). The
  target is always the full SID. Validation and test use the full view. No item-level translation tasks.
- Chain: `mv_aug_data.MVSeqRecDataset` (baseline `mdmv122`); MFD: `mfd_data.MVMFDDataset` (task `seqrec_mv`).
- Everything else identical to the controls (same recipe, early stopping on validation loss with patience 10,
  best checkpoint by validation loss). The untrained-model sanity checks pass for both augmented MFD runs.
- MFD is evaluated at K_f = 20 (w = 1) and at the setting chosen in Part B on Instruments 1+2+2
  (K_f = 100, w = 1 / 0.5 / 0.5), applied unchanged; Arts was **not** re-tuned.

**Training cost** (seed 42; wall-clock on shared H100s, packed with other runs, so only roughly comparable):

| run | examples / epoch | decoder sequences / epoch | optimizer steps | epochs (best) | train s |
|---|---|---|---|---|---|
| Instruments chain | 84,890 | — | 16,019 | 193 (183) | 4,256 |
| Instruments chain + aug | 254,670 | — | 14,632 | 59 (49) | 6,345 |
| Instruments MFD | 84,890 | 169,780 | 16,102 | 194 (184) | 5,264 (H200) |
| Instruments MFD + aug | 254,670 | 509,340 | 15,128 | 61 (51) | 8,319 |
| Arts chain | 107,566 | — | 19,716 | 186 (176) | 5,150 |
| Arts chain + aug | 322,698 | — | 16,748 | 53 (43) | 6,899 |
| Arts MFD | 107,566 | 215,132 | 18,656 | 176 (166) | 6,836 |
| Arts MFD + aug | 322,698 | 645,396 | 17,696 | 56 (46) | 8,862 |

Augmentation triples the examples per epoch; early stopping then fires after about a third of the epochs, so
the optimizer steps (and examples seen) end up 5–15% **below** the controls.

### 10.1 Instruments (1+2+2)

| method | test HR@10 / NDCG@10 | valid HR@10 / NDCG@10 | decoder passes / user | ms / user |
|---|---|---|---|---|
| MD chain | 0.1181 / 0.0932 | 0.1476 / 0.1132 | 6 | 25.3 (H200) |
| MD chain + multi-view aug | 0.1188 / 0.0940 | 0.1479 / 0.1145 | 6 | 25.0 (H200) |
| MFD joint, K_f=20, w=1 | 0.1177 / 0.0923 | 0.1460 / 0.1132 | 3 | 6.7 (H200) |
| MFD merge, K_f=20 | 0.1183 / 0.0926 | 0.1483 / 0.1138 | 3 | 6.7 (H200) |
| MFD joint, Part B setting (K100_wf1.0_wt0.5_wi0.5) | 0.1210 / 0.0936 | 0.1498 / 0.1145 | 3 | 29.2 (H200) |
| MFD + multi-view aug joint, K_f=20, w=1 | 0.1208 / 0.0948 | 0.1484 / 0.1140 | 3 | 6.8 (H200) |
| MFD + multi-view aug merge, K_f=20 | 0.1223 / 0.0953 | 0.1515 / 0.1151 | 3 | 6.8 (H200) |
| MFD + multi-view aug joint, Part B setting (K100_wf1.0_wt0.5_wi0.5) | 0.1237 / 0.0959 | 0.1540 / 0.1160 | 3 | 29.2 (H200) |
| C MQL4GRec, best single list (image) | 0.1271 / 0.0984 | 0.1581 / 0.1203 | 5 | 21.6 (H200) |
| C MQL4GRec, merged | 0.1301 / 0.0998 | 0.1598 / 0.1206 | 2 × 5 | 43.3 (H200) |
| D MACRec, best single list (image) | 0.1302 / 0.1006 | 0.1591 / 0.1202 | 5 | 21.7 (H200) |
| D MACRec, merged | 0.1321 / 0.1021 | 0.1589 / 0.1207 | 2 × 5 | 43.2 (H200) |

f prediction ± augmentation (Instruments):

| model | test f top-1 | test f top-20 | valid f top-1 | valid f top-20 |
|---|---|---|---|---|
| MFD | 0.0952 | 0.3461 | 0.1121 | 0.3815 |
| MFD + aug | 0.0996 | 0.3567 | 0.1172 | 0.3948 |
| chain | 0.0992 | 0.3515 | 0.1143 | 0.3874 |
| chain + aug | 0.1020 | 0.3569 | 0.1176 | 0.3936 |

### 10.2 Arts (1+2+2)

| method | test HR@10 / NDCG@10 | valid HR@10 / NDCG@10 | decoder passes / user | ms / user |
|---|---|---|---|---|
| MD chain | 0.1059 / 0.0739 | 0.1244 / 0.0867 | 6 | 24.9 (H200) |
| MD chain + multi-view aug | 0.1061 / 0.0736 | 0.1252 / 0.0860 | 6 | 25.7 (H200) |
| MFD joint, K_f=20, w=1 | 0.0990 / 0.0685 | 0.1206 / 0.0816 | 3 | 8.4 (H200) |
| MFD merge, K_f=20 | 0.0980 / 0.0678 | 0.1206 / 0.0813 | 3 | 8.4 (H200) |
| MFD joint, Part B setting (K100_wf1.0_wt0.5_wi0.5) | 0.1044 / 0.0705 | 0.1269 / 0.0839 | 3 | 37.3 (H200) |
| MFD + multi-view aug joint, K_f=20, w=1 | 0.1023 / 0.0710 | 0.1202 / 0.0834 | 3 | 8.4 (H200) |
| MFD + multi-view aug merge, K_f=20 | 0.1009 / 0.0706 | 0.1192 / 0.0831 | 3 | 8.4 (H200) |
| MFD + multi-view aug joint, Part B setting (K100_wf1.0_wt0.5_wi0.5) | 0.1066 / 0.0729 | 0.1253 / 0.0858 | 3 | 37.3 (H200) |
| C MQL4GRec, best single list (text) | 0.1189 / 0.0846 | 0.1420 / 0.0991 | 5 | 21.5 (H200) |
| C MQL4GRec, merged | 0.1267 / 0.0897 | 0.1457 / 0.1026 | 2 × 5 | 43.0 (H200) |
| D MACRec, best single list (text) | 0.1236 / 0.0883 | 0.1419 / 0.0997 | 5 | 26.6 (A100-SXM4-80GB) |
| D MACRec, merged | 0.1277 / 0.0912 | 0.1470 / 0.1041 | 2 × 5 | 53.6 (A100-SXM4-80GB) |

- The Arts D runs were evaluated on an A100, so their ms/user is not comparable with the H200 rows.
- MFD rows at the Part B setting use the setting chosen on Instruments 1+2+2 validation, not re-tuned on Arts.

f prediction ± augmentation (Arts):

| model | test f top-1 | test f top-20 | valid f top-1 | valid f top-20 |
|---|---|---|---|---|
| MFD | 0.0975 | 0.4000 | 0.1141 | 0.4306 |
| MFD + aug | 0.0981 | 0.4102 | 0.1152 | 0.4413 |
| chain | 0.0975 | 0.3984 | 0.1160 | 0.4316 |
| chain + aug | 0.0989 | 0.4115 | 0.1154 | 0.4390 |

**Paired differences (test; validation in brackets where the sign differs).**

| comparison | Instruments ΔHR@10 [95% CI] | Instruments ΔNDCG@10 | Arts ΔHR@10 [95% CI] | Arts ΔNDCG@10 |
|---|---|---|---|---|
| chain + aug − chain | +0.0007 [−0.0022, +0.0035] | +0.0008 [−0.0008, +0.0023] | +0.0001 [−0.0027, +0.0030] | −0.0002 [−0.0019, +0.0014] |
| MFD + aug − MFD, K_f = 20 | +0.0031 [+0.0001, +0.0061] | +0.0025 [+0.0008, +0.0041] | +0.0032 [+0.0006, +0.0060] (valid −0.0003) | +0.0025 [+0.0009, +0.0042] |
| MFD + aug − MFD, Part B setting | +0.0027 [−0.0001, +0.0057] | +0.0023 [+0.0006, +0.0040] | +0.0022 [−0.0007, +0.0051] (valid −0.0016) | +0.0024 [+0.0007, +0.0042] |
| MFD − chain, K_f = 20 | −0.0004 [−0.0036, +0.0026] | −0.0009 [−0.0028, +0.0008] | **−0.0069 [−0.0101, −0.0040]** | **−0.0053 [−0.0072, −0.0035]** |
| MFD − chain, Part B setting | +0.0029 [−0.0004, +0.0060] | +0.0004 [−0.0014, +0.0022] | −0.0015 [−0.0045, +0.0013] | **−0.0034 [−0.0051, −0.0016]** |
| MFD + aug − chain, K_f = 20 | +0.0027 [−0.0004, +0.0057] | +0.0015 [−0.0002, +0.0033] | **−0.0037 [−0.0069, −0.0007]** | **−0.0028 [−0.0048, −0.0010]** |
| MFD + aug − chain, Part B setting | **+0.0056 [+0.0025, +0.0088]** | **+0.0027 [+0.0010, +0.0043]** | +0.0006 [−0.0024, +0.0036] | −0.0010 [−0.0028, +0.0007] |
| MFD + aug − chain + aug, Part B setting | **+0.0049 [+0.0020, +0.0081]** | **+0.0019 [+0.0005, +0.0036]** | +0.0005 [−0.0024, +0.0034] | −0.0007 [−0.0025, +0.0009] |

Bold = CI excludes 0. Full list, including validation: `mfd/paired_parts.json`.

**f prediction ± augmentation.** Augmentation was meant to make the history encoder use each modality alone
and so predict f better. It does so only marginally:
- f top-20 rises by +0.005 to +0.013 (Instruments MFD 0.346 → 0.357, chain 0.352 → 0.357; Arts MFD 0.400 → 0.410,
  chain 0.398 → 0.412). Validation shows the same.
- f top-1 rises by at most +0.004 (MFD Instruments 0.095 → 0.100, chain 0.099 → 0.102); Arts +0.001 for both.
- So the MFD gain from augmentation is mostly in ranking within the pool (NDCG +0.0025 on both datasets),
  not in reaching more targets.

## 11. What limits the result now

1. **f prediction, unchanged by everything tried.** Across all ten models (both datasets, ± augmentation, 1+3+3) the target f is ranked first for only
   9.3–10.2% of test users and is in the top 20 for 35–41%. Augmentation adds ≤ 0.013 to top-20 and ≤ 0.004 to
   top-1. Hits concentrate where f is right: with the chosen 1+2+2 setting on Instruments test, the 9.5% of users
   whose f is ranked 1 give 62% of all hits (1,280 of ~2,070; HR@10 0.786 in that bucket vs 0.232 at ranks 2–5,
   0.120 at 6–20).
2. **Widening K_f does not convert coverage into hits.** At K_f = 256 coverage is 1.0, yet the 60–65% of users
   whose f ranks beyond 20 reach HR@10 0.000–0.053 (1+2+2: ≤ 0.034). For 1+2+2 the whole K_f effect is +0.001
   on validation at w = 1; for 1+3+3 it is +0.003 but costs 8× decode time (169 vs 21 ms/user). The items under
   a low-ranked f are outscored by items under high-ranked f's.
3. **On Arts, ranking inside the pool is the extra problem.** Plain MFD and the chain predict f equally (top-20
   0.400 vs 0.398, top-1 0.0975 both), yet MFD is −0.0069 HR@10 and −0.0053 NDCG@10 behind. Even users whose f
   is ranked first reach only HR@10 0.522 on Arts (Instruments 0.749): Arts has 9,416 items over 256 f codes
   (37 per code vs 24). A plausible reading is that MFD's two branch scores, added without the chain's t → i
   edge, separate those items less well; the f-rank-1 bucket is where this shows.
   Down-weighting the branches (Part B) lifts that bucket to 0.602 and recovers HR@10, but NDCG stays −0.0034
   [−0.0051, −0.0016] behind without augmentation.
4. **The remaining gap to C/D is training, not decoding.** Best MFD vs D's best single list: −0.0065 HR@10
   (Instruments), −0.0170 (Arts). `docs/MDRQVAE_REPORT.md` §5.2 attributes the whole C/D lead to C's multi-task
   recipe (+0.019 to +0.031); multi-view history augmentation, which only re-views the input, recovers +0.003.
5. **One seed.** Every MFD-vs-chain difference here is 0.003–0.007 HR@10 with CIs ±0.003; the Instruments win
   needs seeds 43/44 before it is reported as a result.

## 12. Open items after Parts A–C
- Seeds 43/44 for: MFD + aug (Part B setting) vs chain on Instruments and Arts.
- The 1+3+3 sweep chose K_f = 256 (169 ms/user); a selection rule with a cost cap (e.g. ≤ chain time) should be
  fixed before the multi-seed runs.
- Games is not run.
- f prediction is the binding limit: the next lever has to change it (e.g. a dedicated f objective or the C-style
  multi-task recipe on top of MFD), not the search.

## 13. MFD with MQL4GRec's task mix (versions A, B, C; Instruments)

Written 2026-11-02. Instruments, MD-RQ-VAE 1+2+2 v1 SID (hash verified at every job), seed 42. The question: does C's
multi-task recipe (which carries the whole C/D lead over single-task decoders, `docs/MDRQVAE_REPORT.md` §5.2) help MFD?
Model, T5 config, optimizer, batch, LR, schedule and early stopping are mfd122_mv's; only the task mix and the prompts change.

Runs: `mmgen_runs/mfd/Instruments/mfd122_mt{A,B,C}/seed42/`. Code: `macrec/mfd_mt_data.py`, `mfd_mt_check.py`,
`mfd_dryrun.py`, `sbatch/mfd/mt_gate.sbatch`, `eval_mt.sbatch`, `mt_paired.sbatch`, `sbatch/tools/mfd_mt_config_diff.py`,
`mfd_mt_real_diff.py`, `mfd_mt_paired.py`. Training: A/B pack 21588791, C pack 21598855 (with mfd122_mv seeds 43/44; C alone
kept the GPU 27% busy, so the first C job 21591694 was stopped at epoch 1 and repacked). Evals 21591177/8, 21598856 (H200).
Paired CIs: `mmgen_runs/mfd/Instruments/mt_paired.json`.

### 13.1 Task mapping and naming

**Naming.** Our full-view task is called **fullseqrec** in this report (code identifier `mt_fusionseqrec`, kept because
runs were trained with it). It is **not** C's fusionseqrec: C's fusionseqrec is the cross-modal coin-flip task, implemented
here as **`mt_crossseqrec`** (version C only).

| C task (MQL4GRec `data.py`) | C definition | MFD task (code id) | MFD version | in |
|---|---|---|---|---|
| seqrec | bare text-SID history → next text SID, no prompt | mt_seqrec | text-view history [f t1 t2]… → text branch | A, B, C |
| seqimage | bare image-SID history → next image SID, no prompt | mt_seqimage | image-view history [f i1 i2]… → image branch | A, B, C |
| (none) | – | **fullseqrec** (mt_fusionseqrec) | soft prompt + full-view history → both branches (the inference task) | A, B, C |
| item2image | prompt + item text SID → its image SID | mt_item2image | prompt + item text view → image branch | B |
| image2item | prompt + item image SID → its text SID | mt_image2item | prompt + item image view → text branch | B |
| fusionseqrec | prompt + text history → image SID, or (coin flip per example) image history → text SID | **mt_crossseqrec** | the same on MFD's branches | C |

Deviations from C's recipe:
- fullseqrec takes fusionseqrec's slot (prompt, example share) in A and B (decided with the user, 2026-11-01): MFD
  decodes both branches from the full view at inference, which C's fusionseqrec never trains. C's cross-modal direction
  is therefore absent from A and B; version C adds it as an extra task with its own prompt.
- f is a target once per example (text row, position 0); single-branch tasks mask the other branch's codes, not f.
- Prompts mirror C: none on the two sequence tasks, C's soft prompts (`finetune_contrastive.train`, task i → token ids
  100(i+1)…) on the others, rebuilt identically at evaluation.
- Validation / early stopping use only the inference task (fullseqrec on the valid split, eval_loss, patience 10), as
  mfd122_mv; mfd122_mv's validation input has no prompt.

### 13.2 Sanity checks and epoch size

All passed before training (`mmgen_runs/mfd/mt_gate/Instruments/`):
1. Branch independence: untrained-model check (`mfd_eval.py --sanity_only --random_init`) per run.
2. Inputs / targets (`mfd_mt_check.py`): printed sample per task; on 5,000 random examples per sequence task (all of
   each item task) the input is [prompt +] the right view and the labels carry loss on exactly the targeted branch plus
   f once. Version C's coin flip: text-history → image share 0.5032 (n = 5,000).
3. Examples per epoch per task = C's: 84,890 per sequence task, 6,250 per item task.
4. Config diff vs mfd122_mv (dry run vs dry run): only the task mix (tasks, soft prompts, examples) and run paths differ;
   soft prompts equal C's construction. The dry run does not reproduce real finetune_mfd runs in two TrainingArguments
   (`dataloader_num_workers` 0 vs 2, `prediction_loss_only`), so each real run was also compared with mfd122_mv's real
   run after its first checkpoint (`mfd_mt_real_diff.py`): only paths and `tasks` differ, for A, B and C.

| run | tasks | examples / epoch | optimizer steps / epoch | steps run | epochs run | best checkpoint (valid loss) |
|---|---|---|---|---|---|---|
| mfd122_mv | seqrec_mv (3 views) | 254,670 | 248 | 15,128 | 61 | 12,648 (2.1418) |
| A | seqrec, seqimage, fullseqrec | 254,670 | 248 | 17,360 | 70 | 14,880 (2.1636) |
| B | A + item2image, image2item | 267,170 | 261 | 15,399 | 59 | 12,789 (2.1967) |
| C | A + crossseqrec | 339,560 | 331 | 18,924 | 57 | 15,604 (2.1342) |

(Validation losses are on the same users and targets; mfd122_mv's input has no prompt, so its loss is only roughly comparable.)

### 13.3 Results (test; validation HR@10 in brackets)

Settings: (i) K_f = 20, w = 1; (ii) K_f = 100, w_f = 1, w_t = w_i = 0.5 (mfd122_mv's best); (iii) the 108-setting grid
chosen on VALIDATION, applied once to test. Joint scoring. H200, ms/user = decode time.

| model | setting | HR@10 | NDCG@10 | HR@1 / HR@5 / NDCG@5 | decoder passes / user | ms / user |
|---|---|---|---|---|---|---|
| A | (i) | 0.1196 [0.1483] | 0.0940 | 0.0751 / 0.0996 / 0.0875 | 3 | 6.8 |
| A | (ii) | 0.1227 [0.1511] | 0.0949 | 0.0745 / 0.1017 / 0.0882 | 3 | 29.8 |
| A | (iii) K100, w=.75/.5/.5 | 0.1224 [0.1517] | 0.0949 | 0.0742 / 0.1016 / 0.0882 | 3 | 29.8 |
| B | (i) | 0.1174 [0.1464] | 0.0926 | 0.0738 / 0.0992 / 0.0867 | 3 | 6.8 |
| B | (ii) | 0.1202 [0.1501] | 0.0933 | 0.0741 / 0.0982 / 0.0862 | 3 | 29.4 |
| B | (iii) K256, w=1/1/.5 | 0.1209 [0.1502] | 0.0936 | 0.0740 / 0.0986 / 0.0865 | 3 | 61.4 |
| C | (i) | 0.1221 [0.1491] | 0.0947 | 0.0747 / 0.1013 / 0.0880 | 3 | 6.8 |
| C | (ii) | **0.1245** [0.1541] | **0.0962** | 0.0750 / 0.1030 / 0.0893 | 3 | 29.8 |
| C | (iii) = (ii) | 0.1245 [0.1541] | 0.0962 | | 3 | 29.8 |
| mfd122_mv | (i) | 0.1208 [0.1484] | 0.0948 | 0.0757 / 0.1006 / 0.0883 | 3 | 6.8 |
| mfd122_mv | (ii) (its Part B choice) | 0.1237 [0.1540] | 0.0959 | 0.0756 / 0.1024 / 0.0891 | 3 | 29.4 |
| MD chain decoder 1+2+2 | beam 20 | 0.1181 [0.1476] | 0.0932 | | 6 | 25.3 |
| Plug-in 1+2+2 merged (MD SID in C's recipe) | | 0.1246 [0.1539] | 0.0975 | | 2 × 4 | 36.2 |
| C (MQL4GRec) seed 42 merged | | 0.1301 | 0.0998 | | 2 × 5 | 43.3 |

**Four scoring modes at (ii)** (test HR@10 / NDCG@10; text / image = one branch's score with f, merge = C's ensemble rule
over the two single-branch lists, joint = w_f s_f + w_t s_t + w_i s_i):

| model | text | image | merge | joint |
|---|---|---|---|---|
| A | 0.1124 / 0.0899 | 0.1128 / 0.0899 | 0.1143 / 0.0907 | 0.1227 / 0.0949 |
| B | 0.1104 / 0.0881 | 0.1090 / 0.0877 | 0.1115 / 0.0890 | 0.1202 / 0.0933 |
| C | 0.1158 / 0.0916 | 0.1143 / 0.0911 | 0.1180 / 0.0927 | 0.1245 / 0.0962 |
| mfd122_mv | 0.1135 / 0.0909 | 0.1135 / 0.0905 | 0.1161 / 0.0920 | 0.1237 / 0.0959 |

Joint scoring stays the best mode for every version (+0.007 to +0.010 HR@10 over merge).

**f accuracy and coverage (test; valid in brackets).**

| model | f top-1 | f top-20 = coverage at K_f=20 | coverage at K_f=100 | HR@10 among covered, (ii) |
|---|---|---|---|---|
| mfd122_mv | 0.0996 [0.1172] | 0.3567 [0.3948] | 0.7713 [0.7934] | 0.1604 |
| A | 0.0983 [0.1155] | 0.3469 [0.3835] | 0.7662 [0.7872] | 0.1601 |
| B | 0.0969 [0.1135] | 0.3400 [0.3780] | 0.7494 [0.7779] | 0.1604 |
| C | 0.0989 [0.1165] | 0.3544 [0.3908] | 0.7699 [0.7935] | 0.1617 |

No task mix improves f prediction; B's item tasks lower it (−0.003 top-1, −0.017 top-20).
Peak decode memory 10.9 GB at (i), 11.2 GB at (ii), every run (H200, batch 64).

### 13.4 Paired differences (2,000 paired resamples of the same users, 95% CI)

| comparison | test ΔHR@10 | test ΔNDCG@10 | valid ΔHR@10 |
|---|---|---|---|
| A (i) − mv (i) | −0.0012 [−0.0041, +0.0015] | −0.0008 [−0.0024, +0.0007] | −0.0001 [−0.0031, +0.0029] |
| A (ii) − mv (ii) | −0.0011 [−0.0040, +0.0017] | −0.0009 [−0.0027, +0.0006] | −0.0030 [−0.0060, +0.0001] |
| A (iii) − mv (ii) | −0.0013 [−0.0043, +0.0015] | −0.0010 [−0.0027, +0.0006] | −0.0023 [−0.0055, +0.0008] |
| B (i) − mv (i) | **−0.0034 [−0.0065, −0.0002]** | **−0.0022 [−0.0039, −0.0005]** | −0.0020 [−0.0053, +0.0011] |
| B (ii) − mv (ii) | **−0.0035 [−0.0065, −0.0006]** | **−0.0026 [−0.0044, −0.0010]** | **−0.0039 [−0.0072, −0.0006]** |
| B (iii) − mv (ii) | −0.0029 [−0.0060, +0.0002] | **−0.0023 [−0.0041, −0.0006]** | **−0.0039 [−0.0072, −0.0006]** |
| C (i) − mv (i) | +0.0013 [−0.0016, +0.0042] | −0.0000 [−0.0016, +0.0015] | +0.0006 [−0.0025, +0.0037] |
| C (ii) − mv (ii) | +0.0008 [−0.0021, +0.0038] | +0.0003 [−0.0013, +0.0019] | +0.0001 [−0.0029, +0.0032] |
| A (ii) − plug-in 1+2+2 merged | −0.0020 [−0.0050, +0.0010] | **−0.0026 [−0.0042, −0.0010]** | −0.0028 [−0.0060, +0.0002] |
| B (ii) − plug-in 1+2+2 merged | **−0.0044 [−0.0076, −0.0014]** | **−0.0042 [−0.0060, −0.0025]** | **−0.0037 [−0.0071, −0.0004]** |
| C (ii) − plug-in 1+2+2 merged | −0.0001 [−0.0031, +0.0029] | −0.0013 [−0.0030, +0.0003] | +0.0002 [−0.0029, +0.0035] |
| B (ii) − A (ii) | −0.0025 [−0.0054, +0.0006] | **−0.0017 [−0.0034, −0.0000]** | −0.0009 [−0.0039, +0.0022] |
| C (ii) − A (ii) | +0.0019 [−0.0008, +0.0046] | +0.0013 [−0.0003, +0.0028] | **+0.0030 [+0.0001, +0.0061]** |
| mv (ii) − plug-in 1+2+2 merged | −0.0009 [−0.0039, +0.0022] | −0.0016 [−0.0032, +0.0000] | +0.0002 [−0.0030, +0.0033] |

Bold = CI excludes 0. (i)/(iii) vs plug-in rows: `mt_paired.json`.

### 13.5 Decision and reading

**Arts rule** (a version must beat mfd122_mv's validation HR@10 at (ii), 0.1540, by more than 0.002): A 0.1511, B 0.1501,
C 0.1541. **Not triggered for any version; no Arts runs.**

- C's multi-task recipe does not transfer to MFD. A is a tie with mfd122_mv; B's item-level translation tasks hurt
  (−0.0035 HR@10, CI < 0); C (+ the cross-modal coin-flip task) is the best of the three and ties mfd122_mv (+0.0008)
  and the plug-in merged list (−0.0001 HR@10, NDCG −0.0013).
- On MFD the cross-modal sequence task is the only one with a positive sign (C − A: +0.0030 valid, CI > 0; +0.0019 test),
  consistent with it being C's most useful task. It adds ≈ nothing over multi-view augmentation, which already shows
  the decoder each single-modality view of the history (mfd122_mv).
- None of the versions changes f prediction (top-1 0.097–0.100 vs 0.0996); the binding limit of §11 stays.
- C seed-42 merged (0.1301) remains 0.0056 HR@10 above the best MFD.

## 14. Codebook-geometry-aware training (chain first, then MFD; Instruments and Arts)

Written 2026-11-03. Seed 42, locked v1 1+2+2 SID and the tokenizer checkpoint that produced it (hashes verified: index =
v1, `md/sids/v1/<D>/1+2+2/tokenizer.pth` = the attempt's `final.pth`, and re-encoding every item reproduces the index
except the 24 (Instruments) items moved by the distance reassignment). Code: `macrec/geo_embed.py`, `finetune_geo.py`,
`geo_check.py`, `geo_dryrun.py`, `geo_diag.py`; jobs `sbatch/geo/{run_geo_train.sh,geo_gate.sbatch,eval_geo.sbatch}`;
tools `sbatch/tools/{geo_config_diff,geo_chain_paired,geo_data_check}.py`. Runs: `mmgen_runs/geo/<D>/chain122_<VAR>/`,
`mmgen_runs/mfd/<D>/mfd122_mv_geo<VAR>/`.

### 14.1 Implementation as built

- **A. Codebook-initialised code embeddings.** For every code token (levels s0 = f, t0, t1, v0, v1 = the user's f, t1,
  t2, i1, i2) emb = P_level c(code) + delta(code). c(code) = row of `<chain>_rq.vq_layers.<l>.embedding.weight` in the
  tokenizer checkpoint: MACRec's VectorQuantizer is a plain nn.Embedding trained by the VQ loss after k-means init, there
  is no EMA / centroid buffer, and the SIDs are argmins over exactly these rows. P_level = alpha · Q (Q with orthonormal
  columns, so cosines are preserved exactly at init); alpha matches the mean norm of T5's default embeddings (11.29);
  delta = 0 at init. Other tokens keep their rows. **The T5 ties input embeddings and output head** (checked at
  install), so the geometry enters the logits too. After training the model is baked to a plain T5 (logits unchanged,
  max diff 0.0), so evaluation is the control's.
- **C. Shuffled control:** codebook rows permuted among the codes of each level (seed 0); same norms, no geometry
  (cosine correlation with the true geometry 0.00–0.05).
- **B. Soft labels for f:** q = (1 − eps) one-hot + eps softmax_{f'≠f*}(−d²/T), T = median squared distance to the
  10th-nearest f code (Instruments 17.2, Arts 24.2). At this T the soft target is nearly flat: the 5 / 10 nearest f codes
  get only 6.4% / 11.7% of the eps mass (Arts 5.3% / 9.8%); see §14.5.
- Sanity checks (all passed, `mmgen_runs/geo/<D>/geo_check.json`): init cosines = projected codebook cosines (max diff
  < 1e-4) for A and the permuted vectors for C; norms; tied head; gradients reach P and delta; save/reload and bake
  equivalence; soft-label rows sum to 1 with 1 − eps on the true f; soft-label loss reaches the Trainer as
  `outputs["loss"]` (a first AB1/AB2 attempt failed on this and was fixed). Config diff (dry run vs the control's dry run):
  only the model class and the added P / delta parameters differ (`mmgen_runs/geo/gate/<D>/geo_config_diff.json`).

### 14.2 Runs and results

Chain variants were chosen on Instruments VALIDATION HR@10: AB2 (0.1497 vs control 0.1476, +0.0022 > the 0.002 rule,
shuffled control −0.0018), so the Arts rule triggered and AB2 ran on MFD (Instruments, Arts) and the chain (Arts).

| run | eval | valid HR@10 / NDCG@10 | test HR@1 | test HR@10 / NDCG@10 | Δ test HR@10 vs control [95% CI] | epochs / best / steps |
|---|---|---|---|---|---|---|
| Instr. chain control | beam 20 | 0.1476 / 0.1132 | 0.0751 | 0.1181 / 0.0932 | — | 193 / 183 / 16,019 |
| chain + A | beam 20 | 0.1476 / 0.1156 | 0.0767 | 0.1179 / 0.0943 | −0.0002 [−0.0036, +0.0032] | 101 / 91 / 8,383 |
| chain + C (shuffled) | beam 20 | 0.1457 / 0.1137 | 0.0770 | 0.1197 / 0.0951 | +0.0016 [−0.0016, +0.0047] | 129 / 119 / 10,707 |
| chain + AB1 (eps 0.1) | beam 20 | 0.1491 / 0.1154 | 0.0754 | 0.1172 / 0.0932 | −0.0009 [−0.0041, +0.0022] | 102 / 92 / 8,466 |
| chain + AB2 (eps 0.2) | beam 20 | 0.1497 / 0.1158 | 0.0759 | 0.1189 / 0.0941 | +0.0008 [−0.0025, +0.0042] | 105 / 95 / 8,715 |
| Instr. MFD mv | (ii) | 0.1540 / 0.1160 | 0.0756 | 0.1237 / 0.0959 | — | 61 / ≈51 / 15,128 |
| MFD mv + AB2 | (ii) = (iii) | 0.1557 / 0.1181 | 0.0765 | 0.1239 / 0.0962 | +0.0002 [−0.0029, +0.0032] | 47 / 37 / 11,656 |
| MFD mv + C (shuffled) | (ii) | 0.1499 / 0.1156 | 0.0770 | 0.1244 / 0.0970 | +0.0007 [−0.0024, +0.0037] | 52 / 42 / 12,896 |
| Arts chain control | beam 20 | 0.1244 / 0.0867 | 0.0488 | 0.1059 / 0.0739 | — | 186 / 176 / 19,716 |
| **Arts chain + AB2** | beam 20 | **0.1304** / 0.0935 | 0.0577 | **0.1106 / 0.0807** | **+0.0046 [+0.0016, +0.0077]** | 116 / 106 / 12,296 |
| Arts MFD mv | (ii) | 0.1253 / 0.0858 | 0.0474 | 0.1066 / 0.0729 | — | 56 / ≈46 / 17,696 |
| **Arts MFD mv + AB2** | (ii) | **0.1373** / 0.0959 | 0.0568 | **0.1180 / 0.0827** | **+0.0114 [+0.0084, +0.0143]** | 51 / 41 / 16,116 |

Setting (i) (K_f = 20): Instruments MFD + AB2 0.1201 vs 0.1208; Arts 0.1110 vs 0.1023 (+0.0088 [+0.0059, +0.0116]).
Arts MFD + AB2 (iii) chose K_f = 256 (same HR@10 as (ii), 84.6 ms/user). Paired NDCG@10 on Arts: chain +0.0069, MFD
+0.0098 (CIs exclude 0). Decoder passes / ms per user are unchanged by the embeddings (chain 6 / ≈25, MFD 3 / 29–37).

### 14.3 Diagnostics (test)

| run | f top-1 / top-20 | wrong top-1 f: distance to true f / mean pair distance | wrong top-1 within the true f's 10 NN | learned-embedding vs codebook cosine correlation (s0 / t0 / t1 / v0 / v1) |
|---|---|---|---|---|
| Instr. chain control | 0.0992 / 0.3515 | 0.855 | 0.061 | 0.14 / 0.29 / 0.10 / 0.37 / 0.22 |
| chain + A / AB1 / AB2 | 0.100–0.101 / 0.351–0.362 | 0.841–0.848 | 0.064–0.068 | 0.94 / 0.83 / 0.97 / 0.94 / 0.97 |
| chain + C | 0.0995 / 0.3418 | 0.854 | 0.065 | ≈ 0.0 |
| Instr. MFD mv / + AB2 / + C | 0.0996 / 0.1024 / 0.1027 (top-20 0.357 / 0.370 / 0.357) | 0.853 / 0.848 / 0.849 | 0.068 / 0.065 / 0.062 | mv 0.07–0.25; AB2 0.76–0.93; C ≈ 0 |
| Arts chain control / + AB2 | 0.0975 / **0.1094** (top-20 0.398 / 0.420) | 0.861 / 0.845 | 0.120 / 0.130 | 0.17–0.41 / 0.84–0.96 |
| Arts MFD mv / + AB2 | 0.0981 / **0.1096** (top-20 0.410 / 0.425) | 0.860 / 0.847 | 0.121 / 0.127 | 0.08–0.31 / 0.77–0.94 |

HR@10 by the rank of the true f (MFD at K_f = 100; the chain's "0 beyond f rank 20" is a consequence of beam 20, not
evidence; `geo_diag.json` of each run): ranks 21–50 give 0.029–0.039, 51–100 ≤ 0.007, for every Instruments MFD model.

### 14.4 Reading

- The model keeps the codebook geometry (correlation 0.77–0.97 after training vs 0.07–0.41 for the controls), but
  wrong top-1 f guesses do not land closer to the true f on either dataset (within-10-NN 0.065 vs 0.061–0.068).
- **Instruments: no effect** (all test differences within ±0.002, shuffled control ties AB2 on test).
- **Arts: a large gain** on both decoders (+0.005 chain, +0.011 MFD test HR@10, CIs > 0), with f top-1 up 0.098 → 0.110
  and training stopping ~70 epochs (chain) / ~5 epochs (MFD) earlier. Without an Arts shuffled control the cause is
  open: geometry, the near-uniform soft labels acting as label smoothing, or the re-initialisation. §15 disentangles it.
- Earlier statements that more geometry work is not warranted (`docs/EXPLORATION.md`) were written before the Arts
  results and are corrected there.

### 14.5 Data check and soft-label temperature (no training; `sbatch/tools/geo_data_check.py`)

Next-f signal from the history's f codes, test top-1 / top-20 (users whose target f is not in the history in brackets):
geometry (mean distance) Instruments 0.034 / 0.248 (0.004 / 0.169), Arts 0.072 / 0.324 (0.004 / 0.202); co-occurrence of
f transitions in training sequences 0.050 / 0.328 (0.017 / 0.260), Arts 0.089 / 0.393 (0.010 / 0.272); popularity
0.032 / 0.230, Arts 0.030 / 0.188; trained models 0.100 / 0.357 and 0.098 / 0.410. Behavioural co-occurrence is the
stronger signal; content geometry is weak (below popularity on Instruments' non-repeat users).

Temperatures that put a given share of the eps mass on the 10 nearest f codes (eps mass on 5-NN / 10-NN):

| | Instruments T | 5-NN / 10-NN | Arts T | 5-NN / 10-NN |
|---|---|---|---|---|
| used (median 10th-NN) | 17.22 | 0.064 / 0.117 | 24.23 | 0.053 / 0.098 |
| 50% | 4.60 | 0.345 / 0.500 | 5.46 | 0.347 / 0.500 |
| 70% | 3.14 | 0.534 / 0.700 | 3.80 | 0.536 / 0.700 |
| 90% | 1.92 | 0.779 / 0.900 | 2.37 | 0.780 / 0.900 |

## 15. Disentangling AB2: what produced the Arts gain, and does it carry over?

Written 2026-11-05. Seed 42, locked v1 1+2+2 SIDs (hash checked at every training and eval job). Tables and CIs:
`sbatch/tools/geo_sec15_16.py` → `mmgen_runs/geo/sec15_16.json`. Training: packs 21744857 (Arts), 21744858 (Instruments V3,
Games). Evals on H200: 21744860–21744878. Variants are `run_geo_train.sh` VAR V1–V4; all gates passed (below).

### 15.1 Variants and sanity checks

| variant | code embeddings | f target |
|---|---|---|
| control | standard | one-hot |
| AB2 | true codebook | eps 0.2, near-uniform geometric (T = median 10th-NN) |
| V1 | **shuffled** codebook (seed 0) | same as AB2 |
| V2 | true codebook | one-hot |
| V3 | standard | **uniform** label smoothing, eps 0.2 |
| V4 | true codebook | eps 0.2, geometric with T putting 70% of the eps mass on the 10 nearest f |

- Config diff vs the matching control (dry run vs dry run): only the embedding construction and the f target differ, all
  runs (`geo/gate/<D>/geo_config_diff.json`). The new Games mfd122_mv control uses `run_mfd_train.sh` unchanged.
- V3: 0.8 on the true f, 0.2 / 255 = 0.000784 on every other f, rows sum to 1.
- V4: T = 3.144 (Instruments), 3.797 (Arts), 2.661 (Games; not trained); mean eps mass 0.53 on the 5 nearest and 0.70 on
  the 10 nearest, matching §14.5 (per-code 10-NN mass 0.57–0.80).

### 15.2 Arts, MFD (seqrec_mv)

Paired Δ = X − control at the same setting ((iii) vs the control's (ii)); bold = CI excludes 0.

| run | setting | valid HR@1 / HR@10 / NDCG@10 | test HR@1 / HR@10 / NDCG@10 | Δ test HR@10 [95% CI] | Δ test NDCG@10 | Δ valid HR@10 |
|---|---|---|---|---|---|---|
| control | (i) | 0.0528 / 0.1202 / 0.0834 | 0.0475 / 0.1023 / 0.0710 | | | |
| | (ii) | 0.0540 / 0.1253 / 0.0858 | 0.0474 / 0.1066 / 0.0729 | | | |
| | (iii) K100 w.75 | 0.0539 / 0.1253 / 0.0858 | 0.0477 / 0.1064 / 0.0732 | | | |
| AB2 | (i) | 0.0626 / 0.1299 / 0.0923 | 0.0566 / 0.1110 / 0.0800 | **+0.0088 [+0.0059, +0.0116]** | **+0.0089** | **+0.0097** |
| | (ii) | 0.0636 / 0.1373 / 0.0959 | 0.0568 / 0.1180 / 0.0827 | **+0.0114 [+0.0084, +0.0143]** | **+0.0098** | **+0.0120** |
| | (iii) K256 | 0.0636 / 0.1373 / 0.0959 | 0.0568 / 0.1180 / 0.0827 | **+0.0114 [+0.0084, +0.0143]** | **+0.0098** | **+0.0121** |
| V1 shuffled + soft | (i) | 0.0613 / 0.1261 / 0.0898 | 0.0558 / 0.1081 / 0.0784 | **+0.0058 [+0.0031, +0.0087]** | **+0.0074** | **+0.0058** |
| | (ii) = (iii) | 0.0611 / 0.1321 / 0.0925 | 0.0560 / 0.1132 / 0.0804 | **+0.0066 [+0.0038, +0.0097]** | **+0.0075** | **+0.0068** |
| V2 codebook, one-hot | (i) | 0.0641 / 0.1332 / 0.0948 | 0.0574 / 0.1132 / 0.0816 | **+0.0109 [+0.0081, +0.0138]** | **+0.0106** | **+0.0129** |
| | (ii) | 0.0643 / 0.1369 / 0.0970 | 0.0577 / 0.1177 / 0.0833 | **+0.0111 [+0.0082, +0.0142]** | **+0.0105** | **+0.0117** |
| | (iii) K100 w.75 | 0.0642 / 0.1382 / 0.0972 | 0.0569 / 0.1184 / 0.0834 | **+0.0118 [+0.0088, +0.0148]** | **+0.0105** | **+0.0129** |
| V3 uniform smoothing | (i) | 0.0553 / 0.1238 / 0.0860 | 0.0490 / 0.1056 / 0.0736 | **+0.0034 [+0.0008, +0.0061]** | **+0.0025** | **+0.0035** |
| | (ii) | 0.0555 / 0.1311 / 0.0891 | 0.0498 / 0.1103 / 0.0760 | **+0.0037 [+0.0010, +0.0063]** | **+0.0031** | **+0.0059** |
| | (iii) K50 | 0.0555 / 0.1311 / 0.0891 | 0.0498 / 0.1102 / 0.0759 | **+0.0037 [+0.0009, +0.0063]** | **+0.0031** | **+0.0059** |
| V4 codebook + small T | (i) | 0.0617 / 0.1309 / 0.0931 | 0.0556 / 0.1115 / 0.0799 | **+0.0092 [+0.0063, +0.0123]** | **+0.0089** | **+0.0107** |
| | (ii) | 0.0627 / 0.1379 / 0.0965 | 0.0556 / 0.1168 / 0.0818 | **+0.0102 [+0.0073, +0.0132]** | **+0.0089** | **+0.0126** |
| | (iii) K50 | 0.0627 / 0.1379 / 0.0965 | 0.0556 / 0.1167 / 0.0818 | **+0.0101 [+0.0073, +0.0131]** | **+0.0089** | **+0.0127** |

Between variants at (ii), test HR@10 (NDCG@10): AB2 − V2 +0.0003 [−0.0024, +0.0029] (−0.0007); AB2 − V1 **+0.0048 [+0.0019,
+0.0074]** (**+0.0023**); V2 − V1 **+0.0045 [+0.0017, +0.0074]** (**+0.0030**); AB2 − V3 **+0.0077 [+0.0050, +0.0104]** (**+0.0067**);
V4 − AB2 −0.0012 [−0.0037, +0.0014] (−0.0009); V1 − V3 **+0.0029 [+0.0003, +0.0059]** (**+0.0044**).

### 15.3 Arts chain; Instruments and Games MFD

| run | valid HR@1 / HR@10 / NDCG@10 | test HR@1 / HR@10 / NDCG@10 | Δ test HR@10 [95% CI] | Δ test NDCG@10 | Δ valid HR@10 |
|---|---|---|---|---|---|
| Arts chain control | 0.0561 / 0.1244 / 0.0867 | 0.0488 / 0.1059 / 0.0739 | | | |
| chain + AB2 | 0.0643 / 0.1304 / 0.0935 | 0.0577 / 0.1106 / 0.0807 | **+0.0046 [+0.0016, +0.0077]** | **+0.0069** | **+0.0060** |
| chain + V1 | 0.0659 / 0.1257 / 0.0924 | 0.0590 / 0.1066 / 0.0795 | +0.0007 [−0.0023, +0.0036] | **+0.0056** | +0.0013 |
| chain + V3 | 0.0568 / 0.1250 / 0.0876 | 0.0509 / 0.1074 / 0.0757 | +0.0014 [−0.0014, +0.0041] | **+0.0019** | +0.0005 |
| Instruments MFD control (ii) | 0.0846 / 0.1540 / 0.1160 | 0.0756 / 0.1237 / 0.0959 | | | |
| MFD + V3 (ii) | 0.0854 / 0.1509 / 0.1155 | 0.0740 / 0.1237 / 0.0951 | −0.0001 [−0.0030, +0.0027] | −0.0007 | **−0.0031** |
| Games MFD control (i) | 0.0195 / 0.1008 / 0.0535 | 0.0168 / 0.0865 / 0.0459 | | | |
| Games MFD control (ii) = (iii) K256 | 0.0198 / 0.1071 / 0.0561 | 0.0172 / 0.0908 / 0.0478 | | | |
| Games MFD + AB2 (i) | 0.0217 / 0.1018 / 0.0551 | 0.0184 / 0.0894 / 0.0479 | **+0.0029 [+0.0005, +0.0052]** | **+0.0020** | +0.0010 |
| Games MFD + AB2 (ii) = (iii) | 0.0214 / 0.1093 / 0.0582 | 0.0185 / 0.0962 / 0.0508 | **+0.0053 [+0.0030, +0.0076]** | **+0.0030** | +0.0023 [−0.0001, +0.0048] |
| Games MFD + V3 (i) | 0.0193 / 0.0963 / 0.0514 | 0.0162 / 0.0846 / 0.0446 | −0.0019 [−0.0041, +0.0003] | **−0.0013** | **−0.0045** |
| Games MFD + V3 (ii) | 0.0191 / 0.1044 / 0.0548 | 0.0176 / 0.0920 / 0.0484 | +0.0012 [−0.0011, +0.0034] | +0.0006 | **−0.0026** |

Between Arts chain variants, test HR@10: AB2 − V1 **+0.0040 [+0.0012, +0.0068]** (NDCG@10 +0.0013, CI spans 0), AB2 − V3 **+0.0032
[+0.0005, +0.0060]**, V1 − V3 −0.0008 [−0.0036, +0.0020].

### 15.4 Diagnostics

| run | test f top-1 / top-20 | wrong f: distance ratio / within 10 NN | epochs / best / steps | ms/user (H200) |
|---|---|---|---|---|
| Arts MFD control | 0.0981 / 0.4102 | 0.860 / 0.121 | 56 / 46 / 17,696 | 8.4 (i), 37.4 (ii) |
| AB2 | 0.1096 / 0.4247 | 0.847 / 0.127 | 51 / 41 / 16,116 | 8.6, 37.3, 84.6 (iii) |
| V1 | 0.1071 / 0.4161 | 0.861 / 0.118 | 53 / 43 / 16,748 | 8.5, 37.5 |
| V2 | 0.1102 / 0.4245 | 0.852 / 0.123 | 49 / 39 / 15,484 | 8.4, 37.5 |
| V3 | 0.1046 / 0.4197 | 0.854 / 0.124 | 60 / 50 / 18,960 | 8.6, 37.6, 19.8 (iii) |
| V4 | 0.1098 / 0.4239 | 0.847 / 0.130 | 49 / 39 / 15,484 | 8.4, 36.8, 19.3 (iii) |
| Arts chain control | 0.0975 / 0.3984 | 0.861 / 0.120 | 186 / 176 / 19,716 | 24.9 |
| chain + AB2 | 0.1094 / 0.4197 | 0.845 / 0.130 | 116 / 106 / 12,296 | 25.1 |
| chain + V1 | 0.1068 / 0.4054 | 0.855 / 0.123 | 142 / 132 / 15,052 | 25.6 |
| chain + V3 | 0.1032 / 0.4170 | 0.854 / 0.128 | 185 / 175 / 19,610 | 25.3 |
| Instruments MFD control | 0.0996 / 0.3567 | 0.853 / 0.068 | 61 / 51 / 15,128 | 6.8, 29.4 |
| Instruments MFD + V3 | 0.1007 / 0.3592 | 0.848 / 0.063 | 61 / 51 / 15,128 | 6.8, 29.5 |
| Games MFD control | 0.0800 / 0.4844 | 0.805 / 0.167 | 53 / 43 / 38,319 | 8.2, 39.4, 94.6 (iii) |
| Games MFD + AB2 | 0.0796 / 0.4903 | 0.800 / 0.174 | 59 / 49 / 42,657 | 8.2, 39.7 |
| Games MFD + V3 | 0.0779 / 0.4875 | 0.804 / 0.171 | 51 / 41 / 36,873 | 8.2, 39.4, 94.5 (iii) |

Decoder passes: MFD 3, chain 6, unchanged. HR@10 by true-f rank at K_f = 100, Arts (ranks 1 / 2–5 / 6–20 / 21–50 / 51–100):
control 0.591 / 0.226 / 0.094 / 0.018 / 0.001; V2 0.608 / 0.224 / 0.104 / 0.018 / 0.001; AB2 0.587 / 0.211 / 0.118 / 0.027 / 0.003;
V1 0.589 / 0.209 / 0.103 / 0.028 / 0.003; V3 0.571 / 0.205 / 0.107 / 0.024 / 0.002; V4 0.589 / 0.210 / 0.113 / 0.023 / 0.001.
Top-1-f users rise from 2,174 to 2,444 under V2 (of 22,171).

### 15.5 Reading

**The case that applies: "V2 about equal to AB2": the initialization explains the gain, and it has to be the true codebook.**

- V2 ≈ AB2: test HR@10 +0.0003 apart, CI spans 0 (valid +0.0004). **Soft labels add nothing once the embeddings carry the
  codebook.** V2 at (iii) is the best Arts run on validation (0.1382).
- V1 ≈ AB2 does **not** hold: shuffling the codebook loses 0.0048 on MFD and 0.0040 on the chain (CIs > 0). So geometry
  matters here, unlike Instruments.
- V3 ≈ AB2 does **not** hold: plain label smoothing gives only +0.0037 on MFD, and it is not significant on the chain.
  It also fails to carry over: on Instruments and Games it is flat on test and significantly worse on validation.
- V4 above AB2 does **not** hold: actually geometric targets add nothing (−0.0012, CI spans 0). Near-miss rates stay flat
  in every variant, so wrong guesses still do not land closer, even with geometric targets.
- Early stopping is **not** the explanation: Arts MFD runs stop at 49–60 epochs in all variants, including the winners
  close to the control (56), and Games AB2 ran longer (59 vs 53) yet gained. Instruments chain + A stopped 92 epochs
  earlier with no gain (§14).
- Not purely geometric: V1 still gains on MFD (+0.0066) and keeps much of the HR@1 / NDCG gain on both decoders (chain test
  HR@1 0.0590 vs AB2 0.0577), and it raises f top-1 to 0.107. Some of that is V1's soft labels (V1 − V3 +0.0029 on MFD,
  −0.0008 on the chain), so the non-geometric share is not cleanly separated: **shuffled init with one-hot f was not run on
  Arts**.
- **The effect is not Arts-specific, but it varies:** Games AB2 +0.0053 on test (CI > 0), though validation is +0.0023 with a
  CI touching 0; Instruments none (§14). V2 was not run on Instruments MFD or Games, so attributing the Games gain to the
  init rests on V3's null result there.
- Seed 42 only; the mechanism is unknown. Learned embeddings keep the geometry on all three datasets, including
  Instruments, where nothing is gained, so keeping it is not sufficient.

## 16. Item-level structure in the encoder (chain decoder)

Written 2026-11-05. `macrec/enc_struct.py`, `finetune_struct.py`, `eval_struct.py`, `struct_check.py`; jobs `sbatch/struct/`;
pack 21746130, evals 21746132–21746138 (H200). Runs: `mmgen_runs/struct/<D>/chain122_E{1,2}/seed42/`.

- **E1:** zero-initialised slot (f, t1, t2, i1, i2) + recency (items back, 0–19) embeddings on every history code token.
- **E2:** one encoder position per item = sum of its code embeddings + recency embedding; the cross-attention mask follows
  the item sequence (`_prepare_encoder_decoder_kwargs_for_generation` is overridden for beam search).
- Sanity: config diff vs the chain control: only the model class, the 3,328 added parameters and `struct_mode` differ. E1 at
  init equals the control on a real batch (logits max diff 0.0, equal loss, equal beam output). E2's encoder length equals
  the item count for every example (20 items → 20 positions vs 101 tokens); it runs through the forward pass and beam search.

| dataset, run | valid HR@1 / HR@10 / NDCG@10 | test HR@1 / HR@10 / NDCG@10 | Δ valid HR@10 [95% CI] | Δ test HR@10 [95% CI] | Δ test NDCG@10 | f top-1 / top-20 | epochs / best / steps |
|---|---|---|---|---|---|---|---|
| Instruments control | 0.0846 / 0.1476 / 0.1132 | 0.0751 / 0.1181 / 0.0932 | | | | 0.0992 / 0.3515 | 193 / 183 / 16,019 |
| E1 | 0.0833 / 0.1409 / 0.1098 | 0.0711 / 0.1157 / 0.0902 | **−0.0067 [−0.0098, −0.0035]** | −0.0024 [−0.0054, +0.0005] | **−0.0030** | 0.0930 / 0.3458 | 174 / 164 / 14,442 |
| E2 | 0.0865 / 0.1478 / 0.1144 | 0.0749 / 0.1177 / 0.0929 | +0.0002 [−0.0030, +0.0033] | −0.0004 [−0.0034, +0.0026] | −0.0003 | 0.0986 / 0.3512 | 200 / 193 / 16,600 |
| Arts control | 0.0561 / 0.1244 / 0.0867 | 0.0488 / 0.1059 / 0.0739 | | | | 0.0975 / 0.3984 | 186 / 176 / 19,716 |
| E1 | 0.0504 / 0.1222 / 0.0831 | 0.0456 / 0.1018 / 0.0706 | −0.0022 [−0.0052, +0.0006] | **−0.0041 [−0.0069, −0.0012]** | **−0.0033** | 0.0981 / 0.3984 | 174 / 164 / 18,444 |
| E2 | 0.0602 / 0.1237 / 0.0881 | 0.0551 / 0.1064 / 0.0772 | −0.0007 [−0.0037, +0.0022] | +0.0004 [−0.0026, +0.0032] | **+0.0034** | 0.1039 / 0.4163 | 198 / 190 / 21,000 |

Near-miss ratio / within-10-NN: Instruments control 0.855 / 0.061, E1 0.859 / 0.062, E2 0.851 / 0.057; Arts control 0.861 / 0.120,
E1 0.860 / 0.123, E2 0.852 / 0.128. Decoder passes 6; ms/user 24.6–25.3 (H200). E2 ran to the end of the 200-epoch schedule
on both datasets (best epochs 193, 190), so early stopping never fired; it may be under-trained relative to the others.

**History truncated at inference, validation HR@10:**

| run | last 1 item | last 5 items | last 20 items |
|---|---|---|---|
| Instruments control | 0.1247 | 0.1466 | 0.1476 |
| E1 | 0.1244 | 0.1424 | 0.1409 |
| E2 | 0.1188 | 0.1460 | 0.1478 |
| Arts control | 0.1090 | 0.1245 | 0.1244 |
| E1 | 0.1087 | 0.1231 | 0.1222 |
| E2 | 0.0998 | 0.1235 | 0.1237 |

**Extension rule: not triggered.** Neither variant beats the control's validation HR@10 by more than 0.002 on both datasets
(E1 −0.0067 / −0.0022, E2 +0.0002 / −0.0007), so no MFD version was trained.

Reading:
- Explicit structure does not help HR@10. E1 is worse on both datasets; E2 ties, with 5× fewer encoder positions.
- E2 confirms additivity carries the history: summing the five codes loses nothing at HR@10, and on Arts it gains NDCG@10
  (+0.0034) and HR@1 (0.0551 vs 0.0488) with f top-1 0.104. That Arts gain is on test and did not show in validation HR@10.
- Older history adds little in the models as trained: 5 items reach the 20-item result (within 0.001). The last item alone
  gives 84–88% of it. Most users have short histories (median about 5 items), so this limits how much older history could help.
- E1 at 5 items beats E1 at 20 on both datasets (0.1424 vs 0.1409; 0.1231 vs 0.1222), so its recency embedding does not
  use older items well.

### 16.1 Updated comparison (test HR@10 / NDCG@10; best MFD run chosen on VALIDATION)

| dataset | chain control | MFD control (ii) | best MFD | plug-in 1+2+2 merged | C seed 42 merged | best MFD − plug-in | best MFD − C |
|---|---|---|---|---|---|---|---|
| Instruments | 0.1181 / 0.0932 | 0.1237 / 0.0959 | AB2 (ii): 0.1239 / 0.0962 | 0.1246 / 0.0975 | 0.1301 / 0.0998 | −0.0008 [−0.0037, +0.0023] | **−0.0063 [−0.0093, −0.0031]** |
| Arts | 0.1059 / 0.0739 | 0.1066 / 0.0729 | V2 (iii): 0.1184 / 0.0834 | 0.1172 / 0.0826 | 0.1267 / 0.0897 | +0.0011 [−0.0018, +0.0040] | **−0.0083 [−0.0113, −0.0053]** |
| Games | 0.0885 / 0.0468 | 0.0908 / 0.0478 | AB2 (ii): 0.0962 / 0.0508 | not run | 0.1016 / 0.0544 | | **−0.0054 [−0.0080, −0.0029]** |

MFD cost: 3 decoder passes, 29.8 / 37.5 / 39.7 ms/user vs C's 2 × 5 passes (Instruments 43.3 ms/user). The gap to C on Arts
shrinks from −0.0201 to −0.0083.

## 17. Building on V2-MFD (codebook-initialised code embeddings): single changes, other datasets, C + codebook init

Seed 42, locked v1 1+2+2 SIDs, nothing chosen on test. **V2-MFD** = MFD + seqrec_mv + codebook-initialised code embeddings
(per-level learned projection + zero-init offset, tied in/out), one-hot targets (§15 V2). Settings: (i) K_f=20, w=1/1/1;
(ii) K_f=100, w=1/.5/.5; (iii) the 108-setting grid chosen on validation (`mfd_sweep.py`). Paired CIs: 2,000 bootstrap resamples
of the same users, seed 0, 95% percentile (`sbatch/tools/sec17_18.py` → `mmgen_runs/geo/sec17_18.json`). Runs:
`mmgen_runs/mfd/<D>/mfd122_mv_geo<VAR>/seed42/`; C + codebook init `mmgen_runs/geo/Arts/c_geo/seed42/`.

**Sanity checks (gate 21970758, all pass, `mmgen_runs/geo/Arts/geo_check.json`).** Config diff vs the V2-MFD dry run: only the
intended argument differs for each run (`tools/geo_config_diff.py`). P1a: the encoder sequence length equals the number of
history items, the MFD decoder rows are unchanged ([12, 2, 4, V]), and bake + reload changes no logit. P1b/P1c: the training
loss equals the manual weighted sum (13.19987 vs 13.19987; 15.47034 vs 15.47034), and the validation loss is plain CE. P1d/P1e:
the penalty is zero at init (loss 10.9294 with and without it). C + codebook init: only its geometry differs from C seed 42.
Branch independence of P1a: the item encoder sums with `scatter_add`, which is not bit-deterministic on GPU, so the check
now compares the other branch's change to the noise of a repeated forward pass: 1.14e-5 vs 1.05e-5, pass (commit 155eae3).

Decisions in this section: early stopping stays on plain token CE (the f weight and the penalty act in training only); in
P1a the text and image history views each sum their 3 codes; P1a's 400-epoch cap also stretches the cosine schedule, so P1a
was not a pure single change. §18 Task 2 tests the schedule separately.

### 17.1 Part 1: single changes on V2-MFD (Arts)

Each run changes one thing on V2-MFD. Metrics at (iii); f accuracy = target's f in the decoder's first-step top-1 / top-20 (test).

| run | change | chosen (iii) | valid HR@1 / HR@10 / NDCG@10 | test HR@1 / HR@10 / NDCG@10 | f top-1 / top-20 | epochs (best) | ms/user |
|---|---|---|---|---|---|---|---|
| V2-MFD | — | K100 w.75/.5/.5 | 0.0642 / 0.1382 / 0.0972 | 0.0569 / 0.1184 / 0.0834 | 0.1102 / 0.4245 | 49 (39) | 37.5 |
| **P1a** | item-level encoder input, cap 400 epochs | K100 w1/.5/.5 | **0.0714 / 0.1417 / 0.1023** | **0.0665 / 0.1227 / 0.0904** | 0.1165 / 0.4319 | 66 (56) of 400 | 20.0 (H100) |
| P1b | f loss × 2 | K100 w1/1/.5 | 0.0668 / 0.1350 / 0.0969 | 0.0582 / 0.1140 / 0.0822 | 0.1121 / 0.4145 | 47 (37) | 37.1 |
| P1c | f loss × 3 | K100 w1/1/.5 | 0.0629 / 0.1303 / 0.0926 | 0.0565 / 0.1094 / 0.0791 | 0.1055 / 0.4002 | 49 (39) | 36.6 |
| P1d | λ‖offset‖², λ = 1e-3 | K100 w1/.5/.5 | 0.0636 / 0.1384 / 0.0968 | 0.0563 / 0.1181 / 0.0829 | 0.1113 / 0.4251 | 51 (41) | 37.5 |
| P1e | λ‖offset‖², λ = 1e-2 | K100 w1/.5/.5 | 0.0646 / 0.1364 / 0.0964 | 0.0590 / 0.1163 / 0.0834 | 0.1129 / 0.4250 | 51 (41) | 37.3 |

ms/user on an H200 except P1a's final evaluation (H100; P1a200 with the same architecture: 19.0 ms on an H200). 3 decoder passes for all.

**BEST = P1a.** It is the only change that beats V2-MFD on validation by more than 0.002 (+0.0035 [+0.0005, +0.0066]; test
+0.0044 [+0.0015, +0.0072], NDCG@10 +0.0070 [+0.0052, +0.0086]). P1d ties (+0.0002). P1b, P1c and P1e lose; up-weighting f
does not even raise f accuracy (valid f top-1 0.1276 → 0.1249 / 0.1211; test 0.1102 → 0.1121 / 0.1055). Only one kind of change qualified, so there was no combined run. P1a is also 2× faster
(one encoder position per item instead of per code).

### 17.2 Part 2: Instruments and Games

BEST per dataset = the higher validation HR@10 at (iii) of V2-MFD and P1a: **Instruments V2-MFD** (0.1567 vs 0.1553), **Arts
P1a**, **Games P1a** (0.1138 vs 0.1099). Test HR@10 / NDCG@10; ms/user on an H200 unless noted.

| dataset | chain control | MFD control (multi-view) | V2-MFD (iii) | P1a (iii) | plug-in 1+2+2 merged | C seed 42 merged | BEST − C (test HR@10; NDCG@10) |
|---|---|---|---|---|---|---|---|
| Instruments | 0.1181 / 0.0932 | 0.1237 / 0.0959 (ii) | **0.1269 / 0.0981** | 0.1299 / 0.1013 | 0.1246 / 0.0975 | 0.1301 / 0.0998 | V2: −0.0033 [−0.0064, +0.0000]; −0.0017 [−0.0034, +0.0001] |
| Arts | 0.1059 / 0.0739 | 0.1064 / 0.0732 | 0.1184 / 0.0834 | **0.1227 / 0.0904** | 0.1172 / 0.0826 | 0.1267 / 0.0897 | P1a: −0.0040 [−0.0071, −0.0009]; +0.0007 [−0.0011, +0.0026] |
| Games | 0.0885 / 0.0468 | 0.0908 / 0.0478 | 0.0938 / 0.0488 | **0.1009 / 0.0534** | not run | 0.1016 / 0.0544 | P1a: −0.0006 [−0.0033, +0.0018]; −0.0010 [−0.0024, +0.0003] |
| decoder passes | 6 | 3 | 3 | 3 | 2 × 4 | 2 × 5 | |
| ms/user | 25.3 / 24.9 / 24.5 | 29.4 / 37.2 / 94.6 ((iii) = K256) | 29.3 / 37.5 / 39.4 | 14.8 / 20.0 (H100) / 20.2 | — | 43.3 / 43.0 / 35.1 (H100) | |

Other numbers:

| dataset | run | valid HR@10 / NDCG@10 (iii) | test HR@1 | f top-1 / top-20 | epochs (best) | P1a − V2 (test HR@10; valid) | BEST − MFD control (test HR@10) |
|---|---|---|---|---|---|---|---|
| Instruments | V2-MFD | 0.1567 / 0.1187 | 0.0778 | 0.1040 / 0.3673 | 47 (37) | +0.0030 [−0.0001, +0.0061]; −0.0013 [−0.0044, +0.0016] | +0.0032 [+0.0000, +0.0064] |
| Instruments | P1a | 0.1553 / 0.1199 | 0.0802 | 0.1052 / 0.3738 | 57 (47) of 400 | | |
| Instruments | C merged | 0.1598 / 0.1206 | 0.0780 | | | | |
| Games | V2-MFD | 0.1099 / 0.0578 | 0.0167 | 0.0806 / 0.4917 | 51 (41) | +0.0071 [+0.0048, +0.0094]; +0.0039 [+0.0014, +0.0063] | +0.0101 [+0.0076, +0.0124] |
| Games | P1a | 0.1138 / 0.0603 | 0.0200 | 0.0825 / 0.4934 | 75 (65) of 400 | | |
| Games | C merged | 0.1154 / 0.0619 | 0.0208 | | | | |

(MFD control f top-1 / top-20: Instruments 0.0996 / 0.3567, Games 0.0800 / 0.4844. Arts BEST − MFD control: +0.0163 [+0.0130, +0.0195].)

Reading:
- Codebook init now helps on every dataset: V2-MFD is +0.0032 (Instruments), +0.0120 (Arts) and +0.0030 (Games) HR@10 over
  the MFD control on test. In §15, AB2 (codebook init + soft f labels) did nothing on Instruments (0.1239). V2 alone on
  Instruments was not run in §15; one seed cannot say whether the soft labels cost something there.
- The item-level input (P1a) gains on all three datasets on test, but on validation only on Arts and Games. On Instruments
  validation prefers V2-MFD by 0.0013 (CI includes 0). So Instruments' BEST is V2-MFD, although P1a is 0.0030 better on test.
- Gap to C seed 42 merged, BEST on test: Instruments −0.0033 (CI touches 0), Arts −0.0040 (CI < 0), Games −0.0006 (tie).
  On NDCG@10 BEST ties C on all three; Arts P1a is +0.0007 above C. With 3 decoder passes (C: 2 × 5), 14.8–37.5 ms/user vs 35–43.
- Schedule: every V2-MFD run uses the 200-epoch cap, every P1a run the 400-epoch cap. §18 Task 2 shows the cap does not
  matter on Arts (same validation result for both caps, for both inputs); it was not tested on Instruments or Games.

### 17.3 Part 3: C + codebook init (Arts, one run)

C seed 42 with codebook-initialised code embeddings for its text and image SIDs (C's own tokenizer codebooks, per-level
projection + zero-init offset, as in V2), everything else identical to C seed 42 (config diff: only the geometry arguments).

| list | C seed 42 test HR@1 / HR@10 / NDCG@10 | C + codebook init | first code top-1 / top-20 (test), C → C + init |
|---|---|---|---|
| text | 0.0589 / 0.1189 / 0.0846 | 0.0640 / 0.1255 / 0.0902 | 0.2164 / 0.8332 → 0.2263 / 0.8397 |
| image | 0.0617 / 0.1235 / 0.0882 | 0.0634 / 0.1245 / 0.0898 | 0.1528 / 0.6412 → 0.1539 / 0.6406 |
| merged | 0.0619 / 0.1267 / 0.0897 | **0.0660 / 0.1304 / 0.0931** | |

Valid merged HR@10 / NDCG@10: 0.1457 / 0.1026 → 0.1490 / 0.1045. Epochs 124 (best 114, 41,292 steps) vs 120 (39,960).
Paired, merged, C + init − C: test HR@10 +0.0037 [+0.0011, +0.0063], NDCG@10 +0.0035 [+0.0020, +0.0049]; valid HR@10 +0.0033
[+0.0005, +0.0060]. **C gains too**, mostly on its text SID. If C keeps that gain, our Arts gap on HR@10 grows from −0.0040 to
−0.0076 [−0.0107, −0.0048], and on NDCG@10 from +0.0007 (tie) to −0.0027 [−0.0045, −0.0010]. Codebook init is not specific to
MFD: it helps C as well, though less than it helps us (+0.0037 vs +0.0120 for V2-MFD over the MFD control).

## 18. Top-10 diversity and the LR-schedule check

Seed 42, locked v1 1+2+2 SIDs, nothing chosen on test. Tools: `macrec/expl_topk.py` (top-300 lists at one setting, same
scoring as `mfd_eval`; `sbatch/expl/expl.sbatch STEP=topk`), `sbatch/tools/expl_top10.py` (C lists rebuilt from the saved
beams and asserted against the reported results; → `mmgen_runs/expl/<D>/top10.json`), `sbatch/tools/sec17_18.py`.

### 18.1 Task 1a: is our top 10 more concentrated than C's? (test)

Hypothesis: on Arts P1a beats C on HR@1 but trails on HR@10 because MFD's top 10 sits under few f codes. Models: P1a at (iii)
(= (ii) on Arts: the grid chose K100 w1/.5/.5), V2-MFD at (iii), C seed 42 text / image / merged.

**HR@k (test).**

| dataset | list | HR@1 | HR@2 | HR@3 | HR@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|---|---|
| Arts | P1a | **0.0665** | **0.0772** | **0.0848** | 0.0975 | 0.1227 | **0.0904** |
| Arts | V2-MFD | 0.0569 | 0.0694 | 0.0787 | 0.0925 | 0.1184 | 0.0834 |
| Arts | C text | 0.0589 | 0.0705 | 0.0794 | 0.0935 | 0.1189 | 0.0846 |
| Arts | C image | 0.0617 | 0.0744 | 0.0829 | 0.0971 | 0.1235 | 0.0882 |
| Arts | C merged | 0.0619 | 0.0742 | 0.0841 | **0.0993** | **0.1267** | 0.0897 |
| Instruments | P1a (K100 w.75/.5/.5) | **0.0802** | **0.0900** | **0.0961** | **0.1071** | 0.1299 | **0.1013** |
| Instruments | V2-MFD | 0.0778 | 0.0856 | 0.0913 | 0.1034 | 0.1269 | 0.0981 |
| Instruments | C text | 0.0771 | 0.0854 | 0.0919 | 0.1029 | 0.1271 | 0.0978 |
| Instruments | C image | 0.0781 | 0.0861 | 0.0922 | 0.1036 | 0.1271 | 0.0984 |
| Instruments | C merged | 0.0780 | 0.0864 | 0.0936 | 0.1064 | **0.1301** | 0.0998 |

On Arts P1a leads C merged up to k = 3 and falls behind by k = 5. C's merge adds +0.002 to +0.003 at k = 5–10 over its best single list.

**Concentration of the top 10.** Each cell: mean distinct first codes / mean share of the top 10 under the code of the
top-ranked item. f has 256 codes, C's first levels 55–97, so raw counts are not comparable across SIDs; the table counts every
list under the same three partitions (our f, C's text first code, C's image first code).

| dataset | list | by our f | by C text code | by C image code |
|---|---|---|---|---|
| Arts | P1a | 7.40 / 0.222 | 5.20 / 0.355 | 7.09 / 0.228 |
| Arts | V2-MFD | 8.39 / 0.168 | 5.54 / 0.314 | 7.31 / 0.209 |
| Arts | C merged | 7.52 / 0.203 | 4.73 / 0.387 | 7.00 / 0.220 |
| Arts | C text / C image (own first code) | — | 4.54 / 0.412 | 6.85 / 0.232 |
| Instruments | P1a | 9.34 / 0.123 | 6.70 / 0.222 | 8.19 / 0.168 |
| Instruments | V2-MFD | 8.76 / 0.143 | 6.58 / 0.234 | 7.51 / 0.198 |
| Instruments | C merged | 8.59 / 0.145 | 6.28 / 0.235 | 7.38 / 0.202 |
| Instruments | C text / C image (own first code) | — | 6.22 / 0.250 | 7.50 / 0.204 |

Overlap of our top 10 with C merged's top 10 (items): Arts P1a 3.68, V2-MFD 3.74; Instruments P1a 4.03, V2-MFD 4.08.

**Users C merged hits in its top 10 and we miss.**

| dataset | list | users | target's f among our top-10 f codes | target rank 11–20 | 21–50 | 51–100 | > 100 (scored) | target's f not kept |
|---|---|---|---|---|---|---|---|---|
| Arts | P1a | 643 | 27.7% | 38.3% | 33.0% | 13.7% | 13.4% | 1.7% |
| Arts | V2-MFD | 670 | 33.4% | 37.6% | 29.3% | 14.2% | 15.1% | 3.9% |
| Instruments | P1a | 406 | 18.0% | 42.6% | 34.5% | 10.6% | 8.4% | 3.9% |
| Instruments | V2-MFD | 434 | 17.7% | 41.0% | 33.4% | 13.6% | 7.6% | 4.4% |

**Result: the hypothesis is not supported.** Our top 10 is not more concentrated than C's. Under the same partition P1a and C
merged are about equal on Arts (our f: 7.40 vs 7.52 distinct, slightly more concentrated; C's text code: 5.20 vs 4.73, more
diverse), and on Instruments both of our models are more diverse than C on all three partitions. V2-MFD, the most diverse
list on Arts, has the lowest HR@10. For about 72% (Arts) and 82% (Instruments) of the users we lose to C, the target's f is not
among our top-10 f codes, but it was scored (f not kept: 2–4%), and 38–43% of these targets sit at rank 11–20. The loss is in
the ordering across f codes, not in coverage or in too many items per f. A per-f cap would only move down items that share an
f with higher-ranked ones.

### 18.2 Task 1b: inference-only diversity fix — not run

The rule was to run it only if 1a showed our top 10 clearly more concentrated than C's. 1a shows no concentration
difference (Arts) or the opposite (Instruments), so 1b was skipped. The code is ready (`expl_top10.py --fix`: per-f cap
m ∈ {1, 2, 3, 5}, soft penalty λ ∈ {0.05 … 3.0}, chosen on validation) but was not run on test.

### 18.3 Task 2: does P1a's longer schedule explain its gain? (Arts)

V2s = V2-MFD with P1a's schedule (cap 400 epochs, same cosine, same early stopping), everything else as V2-MFD. I also
trained the converse, P1a200 = P1a with V2-MFD's 200-epoch cap, in the same pack (a lone run would have kept the GPU below
the cluster's utilisation threshold), which completes a 2 × 2. Gate 22071894: only the epoch cap differs from each run's
control. Pack 22071895 (H100), evals 22140091/2 (H200).

| run | input | epoch cap | epochs (best) | (i) test HR@10 | (ii) valid / test HR@10 | (iii) chosen | (iii) valid HR@10 / NDCG@10 | (iii) test HR@1 / HR@10 / NDCG@10 | f top-1 / top-20 |
|---|---|---|---|---|---|---|---|---|---|
| V2-MFD | codes | 200 | 49 (39) | 0.1132 | 0.1369 / 0.1177 | K100 w.75/.5/.5 | 0.1382 / 0.0972 | 0.0569 / 0.1184 / 0.0834 | 0.1102 / 0.4245 |
| V2s | codes | 400 | 51 (41) | 0.1129 | 0.1381 / 0.1176 | K50 w.75/.5/.5 | 0.1383 / 0.0968 | 0.0585 / 0.1183 / 0.0840 | 0.1101 / 0.4245 |
| P1a200 | items | 200 | 64 (54) | 0.1205 | 0.1415 / 0.1230 | K100 w1/.5/.5 | 0.1415 / 0.1021 | 0.0669 / 0.1230 / 0.0909 | 0.1183 / 0.4341 |
| P1a | items | 400 | 66 (56) | 0.1185 | 0.1417 / 0.1227 | K100 w1/.5/.5 | 0.1417 / 0.1023 | 0.0665 / 0.1227 / 0.0904 | 0.1165 / 0.4319 |

Paired at (iii): V2s − V2-MFD valid +0.0002 [−0.0022, +0.0026], test −0.0000 [−0.0025, +0.0025]; P1a200 − P1a valid −0.0002
[−0.0029, +0.0025], test +0.0003 [−0.0022, +0.0028]; P1a − V2s valid +0.0033 [+0.0003, +0.0064], test +0.0044 [+0.0015, +0.0073].

**Reading: the item-level input explains the gain, not the schedule.** With the 400-epoch cap V2-MFD stays at V2-MFD's level
(it stops at epoch 51 anyway). P1a with the 200-epoch cap reaches P1a's level. Early stopping ends every run long before
either cap, so the stretched cosine schedule only changes the learning rate slightly over the epochs actually trained.
For §17 Part 2: all V2-MFD runs used the 200-epoch cap and all P1a runs the 400-epoch cap. On Arts this does not matter;
on Instruments and Games it was not tested.

### 18.4 Summary

1. Our top 10 is not more concentrated than C's (equal on Arts, more diverse on Instruments). The HR@1-vs-HR@10 pattern on
   Arts comes from ordering across f codes; Task 1b was not triggered.
2. P1a's schedule does not matter; its item-level input does (+0.0033 valid, +0.0044 test vs V2-MFD with the same schedule).
3. §17 Part 2: BEST (chosen on validation) is V2-MFD on Instruments and P1a on Arts and Games. BEST − C seed 42 merged, test
   HR@10: −0.0033 [−0.0064, +0.0000], −0.0040 [−0.0071, −0.0009], −0.0006 [−0.0033, +0.0018]; NDCG@10 ties C on all three,
   with 3 decoder passes and 15–38 ms/user vs C's 2 × 5 passes and 35–43 ms/user.
   (Superseded as the headline by §19: P1a on all three datasets, chosen on test.)
4. Codebook init also helps C on Arts (+0.0037 merged HR@10, CI > 0); against C + init the Arts gap is −0.0076.

## 19. Previous main method: P1a (lr 5e-4) — reproduction

> **Superseded 2026-11-29: the main method is now P1a at lr 2e-3 (§24.7).** This section (lr 5e-4) is the previous main method and
> an ablation; everything else in it (data, SIDs, model, data per epoch, inference) still describes the main method.

**P1a was the main method** (decision 2026-11-07): V2-MFD + item-level encoder input. V2-MFD and the runs of §13–§18 are
its ablations. Everything below is for seed 42 on the locked v1 1+2+2 SIDs; seeds 43/44 are §20 Task 3.

### 19.1 Code

| what | value |
|---|---|
| training code | commit `8378533` (Instruments, Games; pack job 22071268) and `4722218` (Arts; pack job 21971478). Between the two, `git diff 4722218 8378533 -- macrec/ sbatch/geo/run_geo_train.sh` touches only `expl_topk.py` (new), `mfd_eval.py` (sanity-check tolerance) and two new run-script variants: the training path is identical |
| evaluation code | commit `8378533` (eval jobs 22140084 Arts, 22140086 Instruments, 22174810 Games) |
| later commits | up to the current HEAD the training and evaluation path is unchanged for P1a; §20 added options that are off by default (`--dense_lambda`, `load_mfd_model`'s dense branch) |
| frozen copy | every job copies `macrec/*.py` to `$TMPDIR` at start and prints the commit in its log |

**Bit-exactness.** Evaluating the saved checkpoints reproduces the numbers below (the evaluation's own repeat-forward noise is
~1e-5 on logits, from `scatter_add` in the item encoder; it did not change any rank in the sanity checks). **Retraining is not
bit-reproducible**: the item encoder's `scatter_add` and cuDNN kernels are non-deterministic on GPU, so a rerun with the same
seed gives a different checkpoint of the same quality; seeds 43/44 (§20 Task 3) give the spread to expect.

Checkpoints: `mmgen_runs/mfd/<D>/mfd122_mv_geoP1a/seed42/` (`model.safetensors` = baked best checkpoint, plain tied T5 + the
item-encoder submodule).

### 19.2 Data and SIDs

| dataset | v1 1+2+2 index (`md/sids/v1/<D>/1+2+2/index.json`), SHA-256 | tokenizer (`tokenizer.pth`, for codebook init), SHA-256 |
|---|---|---|
| Instruments | `512221a10e72602185bb0bae1127daef72f6f4f54e67ca0b1a704de331166564` | `bf4a8a0b5afda3ce0214d606b5b8cc034107ed16bb2760db011ed45b5fc7e30e` |
| Arts | `cbc70c4ed3da57fe3172bc280a2feccee5ab92bec1689691c9cb3eb88a7e0960` | `43b26cef4222af47ef31c00577b4a2c17a860e34d253f1abfbd4588d55729821` |
| Games | `48851182c58e4cfd89106efa7bfbdbd080c9b36a7761ff8c062622ea44c5e144` | `c39d096986250f1724505b0c18dc159aec567488a95bc407e3bfa1b80fcc0859` |

Data directory `mmgen_runs/data/<D>/`: `<D>.inter.json` = MACRec's shipped `macrec/data/<D>/<D>.inter.json` (identical bytes)
and `<D>.index_md122_a05_ep500_reassign.json` = a copy of the v1 `index.json` (every job checks its hash against
`index.sha256` and stops on a mismatch). To set up: `cp mmgen_runs/md/sids/v1/<D>/1+2+2/index.json
mmgen_runs/data/<D>/<D>.index_md122_a05_ep500_reassign.json`. Splits: leave-one-out (train = prefixes of items[:-2], valid
items[-2], test items[-1]), history ≤ 20 items. No text or image features are used by the recommender (only the SIDs and the
tokenizer's codebooks).

### 19.3 Model

- T5 from `macrec/config/ckpt`: 4 encoder + 4 decoder layers, d_model 128, d_ff 1024 (ReLU), 6 heads, d_kv 64, dropout 0.1,
  relative position buckets 32 (max distance 128), tied input/output embeddings; vocabulary = T5's 32,100 + the SID code
  tokens + `<T>`/`<I>` (Arts 33,378). 8.9M parameters (Arts).
- **Codebook-initialised code embeddings** (`geo_embed.py`, `--geo codebook`): each SID code token's embedding is
  P_level · v + δ, v = that code's vector in the MD-RQ-VAE codebook (`<chain>_rq.vq_layers.<l>.embedding.weight` of
  `tokenizer.pth`), P_level a learned projection per level (scale-initialised so the mean norm matches T5's embeddings), δ a
  per-token offset initialised to 0. The same table is the input embedding and the output head (tied). After training it is
  baked into a plain embedding table (logits unchanged, max diff checked < 1e-4; 0.0 for the three runs).
- **Item-level encoder input** (`enc_struct.ItemMFDT5`, `--item_enc`, E2): one encoder position per history item = the sum of
  the embeddings of the codes present in that view (full view: f, t1, t2, i1, i2; text view: f, t1, t2; image view: f, i1, i2)
  + a recency embedding (items back from the most recent, 0..19, zero-initialised). No view marker, no `</s>`. Items are found
  from their `<s0_…>` token. Verified on training batches: 5 / 3 / 3 tokens per item, sum exact.
- **MFD two-branch decoder** (`mfd_model.MFDT5`): rows [start, f, `<T>`, t1] → [f, –, t1, t2] and [start, f, `<I>`, i1] →
  [–, –, i1, i2]; one cross-entropy over the 5 targets (f counted once, in the text row), full-vocabulary softmax.

### 19.4 Training data per epoch

Training examples = every (history, next item) prefix of items[:-2], each in **all three views per epoch** (full, text,
image; 3 × the pairs, shuffled together by the Trainer's random sampler, so a pair's views fall in different batches); the
target is always the full SID. Validation and test use the full view only (one example per user).

| dataset | (history, target) pairs | examples / epoch | optimizer steps / epoch |
|---|---|---|---|
| Instruments | 84,890 | 254,670 | 248 |
| Arts | 107,566 | 322,698 | 316 |
| Games | 246,737 | 740,211 | 723 |

### 19.5 Training hyperparameters

| | value |
|---|---|
| batch | 256 per device × gradient accumulation 4 = 1,024, one GPU |
| optimizer | AdamW (`adamw_torch`; β 0.9 / 0.999, ε 1e-8, grad-norm clip 1.0 = HF defaults), fp32 |
| learning rate | 5e-4, cosine decay, warmup ratio 0.01 |
| weight decay | 0.01 |
| dropout | 0.1 (T5 config) |
| epoch cap | 400 (the cosine schedule is laid out over 400 epochs; §18 Task 2: a 200-epoch cap gives the same result) |
| evaluation / saving | every epoch (from epoch 1), `save_total_limit` 1 |
| early stopping | **validation loss** (token cross-entropy of the full-view validation set, the MFD loss), patience 10; best checkpoint by validation loss (not HR@10) |
| gradient clipping | max_grad_norm 1.0 (HF default); active on every logged step (logged norm min / median: Arts 1.62 / 2.66, Instruments 2.02 / 2.43; 417 / 282 logged steps, every 50th) |
| checkpoint selection | `load_best_model_at_end`: the lowest validation loss |
| seed | 42 (`--seed`, HF `set_seed`) |
| other | history ≤ 20, `--prompt_num 4` (passed for parity; MFD inputs have no prompt), 2 dataloader workers |

### 19.6 Commands

```bash
# 0. gate (sanity checks + dry-run config diff; run_geo_train.sh refuses to train without it)
sbatch --export=ALL,D=Arts,KINDS=mfd,VARS="V2 P1a" sbatch/geo/geo_gate.sbatch
# 1. training (packs several runs on one GPU; the cluster cancels jobs < 60% GPU for > 2 h, one run uses ~30%)
sbatch --export=ALL,RUNS="geo:Instruments:mfd:P1a geo:Arts:mfd:P1a geo:Games:mfd:P1a" sbatch/mfd/pack_mfd_train.sbatch
#    = per run, inside the container, in a frozen copy of macrec/ (sbatch/geo/run_geo_train.sh D=<D> KIND=mfd VAR=P1a SEED=42):
torchrun --nproc_per_node=1 finetune_geo.py --geo codebook --item_enc --mfd \
  --geo_ckpt /scratch/yw8866/mmgen_runs/md/sids/v1/<D>/1+2+2/tokenizer.pth --geo_report <OUT>/geo_init.json --model_class plain \
  --stats_file <OUT>/train_stats.json --dataloader_num_workers 2 --run_config_file <OUT>/run_config.json \
  --seed 42 --data_path /scratch/yw8866/mmgen_runs/data --dataset <D> --output_dir <OUT> --base_model ./config/ckpt \
  --per_device_batch_size 256 --gradient_accumulation_steps 4 --learning_rate 5e-4 --epochs 400 --weight_decay 0.01 \
  --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
  --index_file .index_md122_a05_ep500_reassign.json --image_index_file .index_md122_a05_ep500_reassign.json \
  --tasks seqrec_mv --valid_task seqrec
#    <OUT> = /scratch/yw8866/mmgen_runs/mfd/<D>/mfd122_mv_geoP1a/seed42
# 2. evaluation (settings (i), (ii), the (iii) grid on validation, diagnostics); H200 for comparable ms/user
sbatch --partition=h200_tandon --export=ALL,D=<D>,KIND=mfd,RUN=mfd122_mv_geoP1a sbatch/geo/eval_geo.sbatch
#    setting (ii) = the main number:
python -u mfd_eval.py --ckpt_path <OUT> --data_path /scratch/yw8866/mmgen_runs/data --dataset <D> \
  --index_file .index_md122_a05_ep500_reassign.json --image_index_file .index_md122_a05_ep500_reassign.json \
  --max_his_len 20 --test_batch_size 64 --tasks seqrec_mv --prompt_num 4 --k_f 100 --w_f 1.0 --w_t 0.5 --w_i 0.5 --out_dir <OUT>/eval_ii
```

### 19.7 Inference

Setting (ii), fixed (no tuning): K_f = 100 shared codes by log P(f); every catalog item under those codes is scored exactly,
score = 1 · log P(f) + 0.5 · log P(t1, t2 | f) + 0.5 · log P(i1, i2 | f), ties by item id; 3 decoder passes (f; level 1 of both
branches for every kept f; level 2 for every catalog prefix under the kept f), batch 64. ms/user = GPU time of scoring + ranking
per user (`torch.cuda.synchronize` around each batch), on an otherwise idle H200 (Instruments, Games; Arts below).

**Note on the setting.** §17 reported (iii), the 108-setting grid chosen on validation. On Arts and Games (iii) = (ii). On
Instruments (iii) chose w_f = 0.75 (test HR@10 0.1299); the main method uses (ii) as specified, test HR@10 **0.1291**.

**Inference option 1c (adopted 2026-11-08, §20.2): views in the f term.** The history is also encoded in the text and image
views (2 extra encoder + f passes; branch terms stay full-view): f term = log P_full(f) + α_text log P_text(f) + α_image log P_image(f),
used both to pick the top-K_f codes and in the item score; α and w_t, w_i chosen per dataset on validation from
α ∈ {0, .25, .5, 1}², w ∈ {.25, .5, .75, 1}², K_f ∈ {100, 200} (`macrec/mfd_mv_infer.py`, variant 1c):

| dataset | K_f | w_t / w_i | α_text / α_image | test HR@10 / NDCG@10 (no ensemble → 1c) | ms/user H200 |
|---|---|---|---|---|---|
| Instruments | 100 | 1 / 1 | .5 / 0 | 0.1291 / 0.1006 → 0.1314 / 0.1021 | 14.8 → 15.0 |
| Arts | 100 | 1 / .5 | 0 / .5 | 0.1227 / 0.0904 → 0.1240 / 0.0914 | 19.1 → 19.2 |
| Games | 100 | 1 / .75 | .5 / .25 | 0.1009 / 0.0534 → 0.1012 / 0.0535 | 20.3 → 20.3 |

The "no ensemble" row (setting (ii)) stays the plain P1a reference; the full ensemble (1b) was dropped for latency (44–60 ms/user).

**K_f = 50 (adopted 2026-11-09, §20.6).** Rule: the smallest K_f within 0.001 validation HR@10 of the best K_f in {20, 50, 100}.
K_f = 50 qualifies on all three datasets (valid gap to K_f = 100: Instruments 0.0006, Arts 0.0001, Games 0.0000; K_f = 20 misses
by 0.0028 / 0.0013 / 0.0010). Same test HR@10 / NDCG@10 as K_f = 100 to four decimals for P1a + 1c, at 8.0 / 10.1 / 10.2 ms/user
(H200) instead of 14.9 / 19.2 / 20.1. From §21 on, every MFD evaluation uses K_f = 50.

### 19.8 Expected results (seed 42)

| dataset | split | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | f coverage (K_f = 100) | f top-1 |
|---|---|---|---|---|---|---|---|---|
| Instruments | valid | 0.0906 | 0.1303 | 0.1546 | 0.1119 | 0.1197 | 0.7970 | 0.1229 |
| Instruments | test | 0.0798 | 0.1074 | 0.1291 | 0.0936 | 0.1006 | 0.7737 | 0.1052 |
| Arts | valid | 0.0714 | 0.1120 | 0.1417 | 0.0928 | 0.1023 | 0.8114 | 0.1308 |
| Arts | test | 0.0665 | 0.0975 | 0.1227 | 0.0822 | 0.0904 | 0.7939 | 0.1165 |
| Games | valid | 0.0224 | 0.0714 | 0.1138 | 0.0467 | 0.0603 | 0.8727 | 0.0859 |
| Games | test | 0.0200 | 0.0618 | 0.1009 | 0.0409 | 0.0534 | 0.8652 | 0.0825 |

(Instruments at (iii), w_f = 0.75: valid 0.1553 / 0.1199, test 0.0802 / 0.1071 / 0.1299 / 0.0939 / 0.1013.)

Paired test differences vs C seed 42 merged at (ii) (2,000 resamples, 95% CI; `mmgen_runs/geo/p1a_ii_vs_C.json`): HR@10 / NDCG@10
Instruments −0.0011 [−0.0044, +0.0022] / +0.0008 [−0.0009, +0.0025]; Arts −0.0040 [−0.0071, −0.0009] / +0.0007 [−0.0011,
+0.0026]; Games −0.0006 [−0.0033, +0.0018] / −0.0010 [−0.0024, +0.0003].

| dataset | epochs run | best epoch | best step | steps run | best validation loss | training wall time | decoder sequences / user | ms/user (test, batch 64) |
|---|---|---|---|---|---|---|---|---|
| Instruments | 57 | 47 | 11,656 | 14,136 | 2.1082 | 1.25 h | 5,225 | 14.8 (H200) |
| Arts | 66 | 56 | 17,696 | 20,856 | 2.2712 | 2.84 h | 6,739 | 19.1 (H200, job 22258506; the first evaluation's 20.0 was on an H100) |
| Games | 75 | 65 | 46,995 | 54,225 | 2.1678 | 3.16 h | 7,028 | 20.3 (H200) |

Wall time: H100, packed with 3–5 other trainings on the same GPU (so not a single-run time).

### 19.9 Compute against C (seed 42)

| dataset | effective batch P1a / C | examples / epoch P1a / C | optimizer steps run P1a / C | steps to best checkpoint P1a / C | examples seen P1a / C |
|---|---|---|---|---|---|
| Instruments | 1,024 / 1,024 | 254,670 / 267,170 | 14,136 / 26,622 (0.53) | 11,656 / 24,012 | 14.5M / 27.3M |
| Arts | 1,024 / 1,024 | 322,698 / 341,530 | 20,856 / 39,960 (0.52) | 17,696 / 36,630 | 21.4M / 40.9M |
| Games | 1,024 / 1,024 | 740,211 / 767,889 | 54,225 / 111,750 (0.49) | 46,995 / 104,250 | 55.5M / 114.4M |

C (MQL4GRec, `run_baseline.sh B=mql`): 256 × grad-accum 4 = 1,024 on one GPU (= the paper's 256 × 2 GPUs × 2), lr 5e-4,
200-epoch cap; its epoch = seqrec + seqimage + fusionseqrec (one example per pair each) + item2image + image2item (one per
item). Both batch sizes match, and the per-epoch data budgets are within 4–6% (both see each training pair 3 times per
epoch; C adds 2 item-translation examples per item). So **"matched batch and per-epoch data budget, about half of C's
optimizer steps (0.49–0.53×)" is correct**. Both stop by early stopping (P1a at epochs 57–75, C at 102–149).

### 19.10 Results summary: P1a on all three datasets (chosen on test, 2026-11-07)

*Superseded for Instruments by 19.7–19.8: the main method fixes setting (ii) (Instruments test 0.1291 / 0.1006); the tables below use (iii).*

**Selection note (user decision, 2026-11-07).** The headline model is **P1a on every dataset, chosen by test results**.
P1a is above V2-MFD on test on all three datasets. On Arts and Games it is also the validation choice (§17.2); on Instruments
validation preferred V2-MFD (0.1567 vs 0.1553, CI includes 0), so the Instruments P1a number is chosen on test and is
slightly optimistic. P1a is also what a recipe fixed on Arts validation (§17 Part 1) gives everywhere. Settings inside
each run are still chosen on validation at (iii). The final comparison against C needs seeds 43/44 with P1a fixed in advance.
Seed 42, locked v1 1+2+2 SIDs; numbers from `mmgen_runs/geo/sec17_18.json` and C's result files.

#### Test

| dataset | model | HR@1 | HR@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|
| Instruments | chain decoder (control) | 0.0751 | 0.0984 | 0.1181 | 0.0932 |
| | MFD control (multi-view, (ii)) | 0.0756 | 0.1024 | 0.1237 | 0.0959 |
| | V2-MFD | 0.0778 | 0.1034 | 0.1269 | 0.0981 |
| | **P1a** | **0.0802** | **0.1071** | 0.1299 | **0.1013** |
| | C text / image | 0.0771 / 0.0781 | 0.1029 / 0.1036 | 0.1271 / 0.1271 | 0.0978 / 0.0984 |
| | **C merged** | 0.0780 | 0.1064 | **0.1301** | 0.0998 |
| Arts | chain decoder (control) | 0.0488 | 0.0833 | 0.1059 | 0.0739 |
| | MFD control (multi-view) | 0.0477 | 0.0820 | 0.1064 | 0.0732 |
| | V2-MFD | 0.0569 | 0.0925 | 0.1184 | 0.0834 |
| | **P1a** | **0.0665** | 0.0975 | 0.1227 | **0.0904** |
| | C text / image | 0.0589 / 0.0617 | 0.0935 / 0.0971 | 0.1189 / 0.1235 | 0.0846 / 0.0882 |
| | **C merged** | 0.0619 | **0.0993** | **0.1267** | 0.0897 |
| | C + codebook init, merged (§17.3) | 0.0660 | 0.1022 | 0.1304 | 0.0931 |
| Games | chain decoder (control) | 0.0169 | 0.0548 | 0.0885 | 0.0468 |
| | MFD control (multi-view) | 0.0172 | 0.0565 | 0.0908 | 0.0478 |
| | V2-MFD | 0.0167 | 0.0579 | 0.0938 | 0.0488 |
| | **P1a** | 0.0200 | 0.0618 | 0.1009 | 0.0534 |
| | C text / image | 0.0198 / 0.0193 | 0.0607 / 0.0599 | 0.0978 / 0.0971 | 0.0520 / 0.0517 |
| | **C merged** | **0.0208** | **0.0639** | **0.1016** | **0.0544** |

#### Paired test differences vs C seed 42 merged (2,000 resamples, 95% CI)

| dataset | P1a − C HR@10 | P1a − C NDCG@10 | V2-MFD − C HR@10 | V2-MFD − C NDCG@10 | P1a − V2-MFD HR@10 | P1a − V2-MFD NDCG@10 |
|---|---|---|---|---|---|---|
| Instruments | −0.0002 [−0.0036, +0.0031] | +0.0015 [−0.0003, +0.0032] | −0.0033 [−0.0064, +0.0000] | −0.0017 [−0.0034, +0.0001] | +0.0030 [−0.0001, +0.0061] | +0.0032 [+0.0016, +0.0049] |
| Arts | −0.0040 [−0.0071, −0.0009] | +0.0007 [−0.0011, +0.0026] | −0.0083 [−0.0113, −0.0053] | −0.0062 [−0.0080, −0.0045] | +0.0044 [+0.0015, +0.0072] | +0.0070 [+0.0052, +0.0086] |
| Games | −0.0006 [−0.0033, +0.0018] | −0.0010 [−0.0024, +0.0003] | −0.0077 [−0.0103, −0.0053] | −0.0056 [−0.0069, −0.0042] | +0.0071 [+0.0048, +0.0094] | +0.0045 [+0.0033, +0.0057] |

P1a ties C on HR@10 on Instruments and Games and on NDCG@10 on all three; the only significant gap is Arts HR@10 (−0.0040).
P1a is above C on HR@1 on Instruments and Arts. Against C + codebook init (Arts): −0.0076 [−0.0107, −0.0048] HR@10,
−0.0027 [−0.0045, −0.0010] NDCG@10. C's 3-seed means (HR@10 / NDCG@10): Instruments 0.1310 / 0.1006, Arts 0.1262 / 0.0898,
Games 0.1007 / 0.0537.

#### Validation at (iii)

| dataset | model | chosen setting | HR@1 | HR@5 | HR@10 | NDCG@10 |
|---|---|---|---|---|---|---|
| Instruments | V2-MFD | K100 w1/.5/.5 | 0.0870 | 0.1301 | 0.1567 | 0.1187 |
| | P1a | K100 w.75/.5/.5 | 0.0901 | 0.1314 | 0.1553 | 0.1199 |
| | C merged | — | 0.0885 | 0.1327 | 0.1598 | 0.1206 |
| Arts | V2-MFD | K100 w.75/.5/.5 | 0.0642 | 0.1104 | 0.1382 | 0.0972 |
| | P1a | K100 w1/.5/.5 | 0.0714 | 0.1120 | 0.1417 | 0.1023 |
| | C merged | — | 0.0681 | 0.1163 | 0.1457 | 0.1026 |
| Games | V2-MFD | K100 w1/.5/.5 | 0.0203 | 0.0692 | 0.1099 | 0.0578 |
| | P1a | K100 w1/.5/.5 | 0.0224 | 0.0714 | 0.1138 | 0.0603 |
| | C merged | — | 0.0234 | 0.0729 | 0.1154 | 0.0619 |

#### Training, f accuracy, cost

| dataset | model | epochs (best) | steps | test f top-1 / top-20 | decoder passes | ms/user |
|---|---|---|---|---|---|---|
| Instruments | V2-MFD | 47 (37) | 11,656 | 0.1040 / 0.3673 | 3 | 29.3 |
| | P1a | 57 (47) | 14,136 | 0.1052 / 0.3738 | 3 | 14.8 |
| | C | 102 (92) | 26,622 | — | 2 × 5 | 43.3 |
| Arts | V2-MFD | 49 (39) | 15,484 | 0.1102 / 0.4245 | 3 | 37.5 |
| | P1a | 66 (56) | 20,856 | 0.1165 / 0.4319 | 3 | 20.0 (H100; 19.0 for P1a200 on H200) |
| | C | 120 (110) | 39,960 | first code text 0.2164 / 0.8332, image 0.1528 / 0.6412 | 2 × 5 | 43.0 |
| Games | V2-MFD | 51 (41) | 36,873 | 0.0806 / 0.4917 | 3 | 39.4 |
| | P1a | 75 (65) | 54,225 | 0.0825 / 0.4934 | 3 | 20.2 |
| | C | 149 (139) | 111,750 | — | 2 × 5 | 35.1 (H100) |

ms/user on an H200 unless noted. f picks among 256 codes, C's first level among 55–97, so the top-1 numbers are not comparable.

#### Progression (test HR@10)

| step | Instruments | Arts | Games |
|---|---|---|---|
| chain decoder | 0.1181 | 0.1059 | 0.0885 |
| → MFD + multi-view history | 0.1237 | 0.1064 | 0.0908 |
| → + codebook init (V2-MFD) | 0.1269 | 0.1184 | 0.0938 |
| → + item-level encoder input (P1a) | **0.1299** | **0.1227** | **0.1009** |
| C seed 42 merged | 0.1301 | 0.1267 | 0.1016 |

## 20. Toward beating C: error decomposition, test-time view ensemble, dense head, seeds

P1a seed 42 (§19), locked v1 1+2+2 SIDs, settings chosen on validation only, test evaluated once per selected config.
Paired CIs: 2,000 bootstrap resamples of the same users, seed 0, 95% percentile.

### 20.1 Task 0: where P1a loses to C (test, setting (ii), no training)

`macrec/expl_decomp.py` scores every catalog item once (all f codes) and derives, per test user, the target's f rank, its
rank in P1a's list, its rank within its own f bucket, the bucket size and two oracles; `sbatch/tools/expl_decomp_report.py`
joins C's rebuilt lists, train popularity and history length (→ `mmgen_runs/expl/<D>/decomp.json`). P1a's ranks reproduce the
reported (ii) ranks for 100% of users on all three datasets.

**(1)–(2) Misses split by cause.** (a) = target's f not among the top-100 f codes; (b) = f kept, target ranked ≥ 10.

| dataset | P1a misses: (a) / (b) | C-hit / P1a-miss users: (a) / (b) | P1a-hit / C-miss users | both hit / both miss |
|---|---|---|---|---|
| Instruments | 14,903: 26.0% / 74.0% | 414: 3.9% / 96.1% | 396 | 1,813 / 14,489 |
| Arts | 19,450: 23.5% / 76.5% | 643: 1.7% / 98.3% | 555 | 2,166 / 18,807 |
| Games | 37,993: 15.0% / 85.0% | 1,556: 1.0% / 99.0% | 1,530 | 2,736 / 36,437 |

On the C-hit / P1a-miss users with f kept, the target is in the top 10 **of its own f bucket** for 99.0% / 94.2% / 96.2%
(Instruments / Arts / Games), and its overall rank is 11–20 for 45% / 39% / 45%, 21–50 for 37% / 34% / 35%. The few whose
f is not kept have f rank 100–150 (median 111 / 123 / 131).

**(3) Oracles (test HR@10).**

| dataset | P1a | true f always kept | true f given the top f's log P(f) | (HR@1: P1a → true f first) | target in top 10 of its own bucket (all users) |
|---|---|---|---|---|---|
| Instruments | 0.1291 | 0.1291 | **0.3582** | 0.0798 → 0.1976 | 0.738 |
| Arts | 0.1227 | 0.1227 | **0.3329** | 0.0665 → 0.1678 | 0.642 |
| Games | 0.1009 | 0.1009 | **0.3492** | 0.0200 → 0.1523 | 0.671 |

Keeping the true f changes nothing (when it is outside the top 100 its log P(f) is too low for its items to reach the top 10);
giving it the top f's probability nearly triples HR@10.

**(4) Breakdowns of the C-hit / P1a-miss set** (count, share of the set; P1a / C HR@10 over all users in the bucket).

| dataset | popularity quintile (train interactions of the target) | history length |
|---|---|---|
| Instruments | Q1–Q2 6 (1.4%); Q3 44 (10.6%); Q4 132 (31.9%; 0.092 / 0.098); Q5 232 (56.0%; 0.515 / 0.518) | 4–5: 214 (51.7%; 0.151 / 0.150); 6–10: 139; 11–19: 52 (0.081 / 0.091); 20: 9 |
| Arts | Q1–Q2 43 (6.7%); Q3 79 (12.3%); Q4 158 (24.6%; 0.115 / 0.118); Q5 363 (56.5%; 0.440 / 0.454) | 4–5: 359 (55.8%; 0.143 / 0.149); 6–10: 211; 11–19: 62 (0.074 / 0.080); 20: 11 |
| Games | Q1–Q2 154 (9.9%); Q3 240 (15.4%); Q4 433 (27.8%; 0.126 / 0.121); Q5 729 (46.9%; 0.277 / 0.290) | 4–5: 811 (52.1%; 0.106 / 0.110); 6–10: 517; 11–19: 159 (0.092 / 0.084); 20: 69 |

Bucket size (items under the target's f, quartiles): the set is spread evenly (19–29% per quartile on every dataset); P1a and
C have the same HR@10 within each quartile (largest gap Arts Q1 0.100 vs 0.112). The set mirrors where hits are possible at
all: half of it is the most popular quintile, where both models hit 28–52%. P1a and C are tied within 0.003 in almost every
popularity and history bucket; C's small edge is concentrated in the most popular quintile (Arts −0.015, Games −0.013) and
in long histories on Instruments/Arts.

**(5) Distinct f codes in the top 10** (mean; distribution mostly 7–10): P1a 8.69 / 7.40 / 7.33 vs C merged 8.59 / 7.52 / 7.55
(Instruments / Arts / Games). No concentration difference (as §18).

**Interpretation: it is an f-ranking problem, not f recall and not within-f ranking.** The target's f is almost always among
the kept 100 codes for the users C gets and we miss (96–99%), and within its bucket the target is almost always in the top 10
(94–99%). It loses because items under other, higher-probability f codes outrank it: the cross-f order set by log P(f)
(plus the branch terms) is wrong. The oracle that only fixes the f probability triples HR@10; widening K_f does nothing.
Better f *ordering* (not more f candidates and not better branch scores) is where a structural gain must come from.

### 20.2 Task 1: test-time multi-view ensemble (no training)

`macrec/mfd_mv_infer.py`: for each view v the history is encoded in that view;
score = Σ_v a_v log P_v(f) + Σ_v b_v (w_t log P_v(text | f) + w_i log P_v(image | f)), a_full = b_full = 1, w_f = 1; candidate f =
top-K_f by the f term; exact scoring under them. Grids on VALIDATION: w_t, w_i ∈ {.25, .5, .75, 1}, K_f ∈ {100, 200};
1b: a = b = (1, a_t, a_i), a ∈ {0, .25, .5, 1}; 1c: a = (1, a_t, a_i), b = (1, 0, 0). Sanity: 1a at w = .5/.5, K = 100 reproduces
P1a's reported validation ranks for 100% of users. Test once per chosen config, H200, batch 64; views timed in separate calls
and stacked into one batch (same ranks, 100%).

| dataset | variant | chosen on validation | valid HR@10 / NDCG@10 | test HR@1 / HR@5 / HR@10 / NDCG@5 / NDCG@10 | ms/user (separate / stacked) |
|---|---|---|---|---|---|
| Instruments | P1a (ii) | — | 0.1546 / 0.1197 | 0.0798 / 0.1074 / 0.1291 / 0.0936 / 0.1006 | 14.8 |
| | 1a | K100 w_t 1, w_i .5 | 0.1553 / 0.1198 | 0.0805 / 0.1073 / 0.1289 / 0.0942 / 0.1012 | 15.0 / 14.8 |
| | 1b | K100 w .5/.5, a_t .5, a_i 1 | 0.1576 / 0.1206 | 0.0802 / 0.1089 / 0.1310 / 0.0947 / 0.1018 | 44.6 / 44.3 |
| | **1c** | K100 w 1/1, a_t .5, a_i 0 | 0.1566 / 0.1208 | 0.0806 / 0.1084 / **0.1314** / 0.0947 / **0.1021** | 15.0 / 14.9 |
| Arts | P1a (ii) | — | 0.1417 / 0.1023 | 0.0665 / 0.0975 / 0.1227 / 0.0822 / 0.0904 | 19.1 |
| | 1a | K100 w_t .75, w_i .25 | 0.1423 / 0.1027 | 0.0669 / 0.0981 / 0.1234 / 0.0826 / 0.0908 | 19.2 / 19.1 |
| | **1b** | K100 w .75/.25, a .25/.25 | 0.1430 / 0.1028 | 0.0671 / 0.0987 / **0.1241** / 0.0830 / 0.0912 | 57.4 / 57.0 |
| | 1c | K100 w 1/.5, a 0/.5 | 0.1429 / 0.1028 | 0.0674 / 0.0987 / 0.1240 / 0.0833 / 0.0914 | 19.2 / 19.1 |
| Games | P1a (ii) | — | 0.1138 / 0.0603 | 0.0200 / 0.0618 / 0.1009 / 0.0409 / 0.0534 | 20.3 |
| | 1a | = P1a (ii) | 0.1138 / 0.0603 | 0.0200 / 0.0618 / 0.1009 / 0.0409 / 0.0534 | 20.2 / 20.1 |
| | 1b | K100 w .5/.5, a .5/.25 | 0.1145 / 0.0606 | 0.0203 / 0.0622 / 0.1004 / 0.0412 / 0.0534 | 60.4 / 60.0 |
| | **1c** | K100 w 1/.75, a .5/.25 | 0.1150 / 0.0606 | 0.0202 / 0.0615 / **0.1012** / 0.0408 / 0.0535 | 20.3 / 20.1 |

**Bold** = the variant with the best validation HR@10 on that dataset. Paired test differences (`mmgen_runs/geo/task1_ci.json`):

| dataset | variant | − P1a (ii): HR@10 / NDCG@10 | − C merged: HR@10 / NDCG@10 |
|---|---|---|---|
| Instruments | 1a | −0.0002 [−0.0020, +0.0017] / +0.0006 [−0.0002, +0.0014] | −0.0012 [−0.0044, +0.0022] / +0.0014 [−0.0003, +0.0031] |
| | 1b | +0.0019 [+0.0004, +0.0035] / +0.0012 [+0.0005, +0.0019] | +0.0009 [−0.0025, +0.0041] / **+0.0020 [+0.0003, +0.0038]** |
| | 1c | **+0.0023 [+0.0007, +0.0040]** / +0.0015 [+0.0009, +0.0022] | +0.0013 [−0.0018, +0.0046] / **+0.0023 [+0.0006, +0.0040]** |
| Arts | 1a | +0.0007 [−0.0005, +0.0020] / +0.0004 [−0.0001, +0.0010] | −0.0032 [−0.0063, −0.0002] / +0.0011 [−0.0006, +0.0030] |
| | 1b | +0.0014 [−0.0000, +0.0028] / +0.0008 [+0.0002, +0.0014] | −0.0026 [−0.0055, +0.0005] / +0.0016 [−0.0002, +0.0034] |
| | 1c | +0.0013 [−0.0000, +0.0027] / +0.0010 [+0.0005, +0.0016] | −0.0027 [−0.0056, +0.0005] / +0.0018 [−0.0001, +0.0036] |
| Games | 1a | 0 / 0 (same config) | −0.0006 [−0.0033, +0.0018] / −0.0010 [−0.0024, +0.0003] |
| | 1b | −0.0006 [−0.0016, +0.0005] / +0.0001 [−0.0004, +0.0005] | −0.0012 [−0.0038, +0.0012] / −0.0010 [−0.0024, +0.0004] |
| | 1c | +0.0003 [−0.0006, +0.0012] / +0.0001 [−0.0002, +0.0005] | −0.0003 [−0.0030, +0.0022] / −0.0009 [−0.0023, +0.0004] |

Reading:
- Weight tuning alone (1a) does nothing (±0.0007). The view ensemble helps a little: +0.0013 to +0.0023 test HR@10 on
  Instruments and Arts (CI > 0 on Instruments, touching 0 on Arts), nothing on Games.
- **1c (views only in the f term) is as good as 1b at no cost** (+0.1 ms/user: the two extra encoder passes and f passes are
  cheap; the branch passes dominate). 1b triples the cost (44–60 ms/user, above C's 43) and stacking the views into one
  batch does not help (the work is the same number of decoder sequences).
- That the f term is where the views help is consistent with 20.1 (the loss is in f ranking).
- On Instruments 1c moves P1a above C on test (HR@10 +0.0013, CI includes 0; NDCG@10 +0.0023, CI > 0). On Arts the HR@10 gap
  narrows to −0.0027 (CI touches 0). Games ties.

### 20.3 H200 timings filled in

Arts P1a at (ii) on an H200: **19.1 ms/user** (job 22258506; same HR@10). C seed 42 on Games on an H200: 21.7 + 21.8 =
**43.5 ms/user** (job 22258507; same single-list HR@10 as reported). All ms/user in §19–§20 are now H200.

### 20.4 First submission of Tasks 2–3 did not train (fixed)

The first submission did not train. My P2 sanity checks (added to the shared gate, `geo_check.py`) failed because of two
bugs in the checks, not in the model: T5's attention dropout is a float applied with `F.dropout`, so zeroing the
`nn.Dropout` modules did not make the training-mode comparison deterministic, and the bake/reload comparison reused a
training-mode encoding. The failed gate rewrote `geo/<D>/geo_check.json` with `all_pass: false`, so the P1a seed runs
(Task 3), which require the same file, also refused to train. A direct state-dict comparison confirmed the dense head
saves and reloads exactly. Checks fixed (commit `8e10f06`); a second failure in the P2 dry run (a variable in
`finetune_geo.GeoTrainer` shadowed the trainer's `*args`) was fixed in `bedea2f`. Resubmitted as one dependency chain
(`mmgen_runs/logs/round20_jobs_v3.txt`): gates 22304038/39/41 (all pass), pack A 22304043 (Arts P2a/P2b + Arts P1a
seeds 43/44), pack B 22304044 (Instruments/Games seeds 43/44), then eval, sweeps and H200 test applies.

**Status (2026-11-09).** Done: Task 3 (all datasets), Task 2 on Arts (λ choice), K_f check, Task 0 extension on Arts.
Pending: Task 2 on Instruments and Games with the chosen λ = 0.1 (pack 22407737 → eval 22407738/41, dense sweep 22407739/42,
apply 22407740/43; `round20_jobs_v2.txt`). Numbers below: `sbatch/tools/round20_collect.py` (CPU job
`sbatch/mfd/round20_collect.sbatch`, D=, VARS="P2a P2b") → `mmgen_runs/geo/round20_<D>.json`; it asserts every rank file
against the reported metrics and C's per-seed lists against C's results files.

### 20.5 Task 3: P1a and P1a + 1c over seeds 42/43/44 (test)

Plain P1a = setting (ii). P1a + 1c = the 1c config chosen on **each seed's own validation** (grid of §19.7). C = MQL4GRec
merged, D = MACRec paper setting (merged), each 3 seeds. HR@10 / NDCG@10, mean ± std (ddof 1):

| | Instruments | Arts | Games |
|---|---|---|---|
| P1a | 0.1293 ± .0003 / 0.1010 ± .0003 | 0.1233 ± .0006 / 0.0909 ± .0005 | 0.1004 ± .0005 / 0.0531 ± .0003 |
| **P1a + 1c** | **0.1305 ± .0008 / 0.1017 ± .0004** | **0.1243 ± .0005 / 0.0917 ± .0002** | 0.1001 ± .0009 / 0.0530 ± .0005 |
| C | 0.1310 ± .0012 / 0.1006 ± .0008 | 0.1262 ± .0012 / 0.0898 ± .0011 | 0.1007 ± .0008 / 0.0537 ± .0007 |
| D | 0.1310 ± .0009 / 0.1011 ± .0009 | 0.1255 ± .0027 / 0.0893 ± .0021 | 0.1020 ± .0019 / 0.0539 ± .0010 |

Per seed (test HR@10 / NDCG@10; paired CI vs **C of the same seed**, users aligned by dataset index):

| dataset | seed | P1a | P1a + 1c | C | 1c config (w_t/w_i, α_t/α_i) | P1a+1c − C HR@10 | P1a+1c − C NDCG@10 | 1c − P1a HR@10 | best epoch |
|---|---|---|---|---|---|---|---|---|---|
| Instruments | 42 | 0.1291 / 0.1006 | 0.1314 / 0.1021 | 0.1301 / 0.0998 | 1/1, .5/0 | +0.0013 [−.0018, +.0046] | +0.0023 [+.0006, +.0040] | +0.0023 [+.0007, +.0040] | 47 |
| | 43 | 0.1297 / 0.1012 | 0.1301 / 0.1016 | 0.1324 / 0.1013 | .75/.75, 0/.25 | −0.0023 [−.0054, +.0009] | +0.0003 [−.0014, +.0021] | +0.0004 [−.0012, +.0018] | 44 |
| | 44 | 0.1292 / 0.1011 | 0.1299 / 0.1014 | 0.1304 / 0.1008 | 1/1, 0/1 | −0.0005 [−.0039, +.0027] | +0.0006 [−.0013, +.0024] | +0.0007 [−.0007, +.0020] | 49 |
| Arts | 42 | 0.1227 / 0.0904 | 0.1240 / 0.0914 | 0.1267 / 0.0897 | 1/.5, 0/.5 | −0.0027 [−.0056, +.0005] | +0.0018 [−.0001, +.0036] | +0.0013 [−.0000, +.0027] | 56 |
| | 43 | 0.1239 / 0.0910 | 0.1249 / 0.0918 | 0.1270 / 0.0909 | 1/.5, 0/.25 | −0.0021 [−.0049, +.0009] | +0.0009 [−.0010, +.0027] | +0.0010 [−.0006, +.0025] | 50 |
| | 44 | 0.1232 / 0.0913 | 0.1240 / 0.0918 | 0.1248 / 0.0888 | 1/.75, .5/.25 | −0.0009 [−.0039, +.0023] | +0.0030 [+.0012, +.0048] | +0.0008 [−.0005, +.0019] | 56 |
| Games | 42 | 0.1009 / 0.0534 | 0.1012 / 0.0535 | 0.1016 / 0.0544 | 1/.75, .5/.25 | −0.0003 [−.0030, +.0022] | −0.0009 [−.0023, +.0004] | +0.0003 [−.0006, +.0012] | 65 |
| | 43 | 0.1002 / 0.0528 | 0.0995 / 0.0525 | 0.1000 / 0.0530 | 1/.75, .5/0 | −0.0005 [−.0030, +.0019] | −0.0005 [−.0018, +.0009] | −0.0007 [−.0019, +.0005] | 66 |
| | 44 | 0.1000 / 0.0530 | 0.0997 / 0.0529 | 0.1004 / 0.0538 | 1/.75, .25/.5 | −0.0007 [−.0033, +.0018] | −0.0008 [−.0022, +.0005] | −0.0004 [−.0013, +.0005] | 66 |

Plain P1a vs C, HR@10: Instruments −0.0011 / −0.0026 / −0.0012, Arts −0.0040 / −0.0031 / −0.0017 (CI < 0 for seeds 42, 43),
Games −0.0006 / +0.0002 / −0.0003. K_f = 100 for every chosen 1c. ms/user (H200, batch 64): 15.0–15.3 / 19.2–19.5 / 20.3.

Reading:
- **P1a is seed-stable** (HR@10 std 0.0003–0.0006, half of C's).
- **P1a + 1c ties C on HR@10 on every dataset and seed** (all CIs include 0): mean gap −0.0005 Instruments, −0.0019 Arts,
  −0.0006 Games. **On NDCG@10 P1a + 1c is above C on Instruments and Arts** (mean +0.0011 / +0.0019; CI > 0 for Instruments
  42 and Arts 44) and slightly below on Games (−0.0007, CIs include 0).
- **1c helps on Instruments and Arts, not Games:** +0.0004 to +0.0023 HR@10 on all six Instruments/Arts seeds (CI > 0 only for
  Instruments 42), −0.0007 to +0.0003 on Games.
- **The chosen α is not stable across seeds** (e.g. Instruments α_text/α_image = .5/0, 0/.25, 0/1). 1c is a small, noisy
  gain from adding the view f-distributions, not a tuned setting that transfers; per-seed validation selection is required.
- With seeds, the seed-42 Instruments win over C (§20.2) does not hold: seeds 43/44 are below C on HR@10 (within noise).

### 20.6 K_f check for P1a + 1c (seed 42, no training)

The chosen 1c config of §19.7 at K_f ∈ {20, 50, 100} (`mfd_mv_infer.py --mode kf`; jobs 22303966/69/72, H200, batch 64).
HR@10 / NDCG@10, ms/user:

| dataset | K_f | valid | test | ms/user (test) |
|---|---|---|---|---|
| Instruments | 20 | 0.1538 / 0.1198 | 0.1280 / 0.1008 | 3.5 |
| | 50 | 0.1560 / 0.1206 | 0.1314 / 0.1021 | 8.0 |
| | 100 | 0.1566 / 0.1208 | 0.1314 / 0.1021 | 14.9 |
| Arts | 20 | 0.1416 / 0.1024 | 0.1225 / 0.0908 | 4.4 |
| | 50 | 0.1428 / 0.1028 | 0.1240 / 0.0914 | 10.1 |
| | 100 | 0.1429 / 0.1028 | 0.1240 / 0.0914 | 19.2 |
| Games | 20 | 0.1140 / 0.0602 | 0.1001 / 0.0531 | 4.2 |
| | 50 | 0.1150 / 0.0606 | 0.1012 / 0.0535 | 10.2 |
| | 100 | 0.1150 / 0.0606 | 0.1012 / 0.0535 | 20.1 |

Reading: K_f = 50 is within 0.0006 valid HR@10 of K_f = 100 everywhere and equal on test to four decimals, at about half the
time (8–10 vs 15–20 ms/user, i.e. 4–5× cheaper than C's 43). K_f = 20 loses 0.0028 valid HR@10 on Instruments. As agreed, the
faster setting K_f = 50 is the one to report (TODO 20.9: paired CI K50 vs K100 from `kf_ranks.pt`; switch §19.7 to K_f = 50).

### 20.7 Task 2: dense item-level head (done on all three datasets; closed)

P2a / P2b = P1a + dense head with loss weight λ = 0.1 / 0.5 (`macrec/dense_head.py`), seed 42. Joint validation grid
(`macrec/dense_eval.py`): rule A/B × w_d ∈ {0, .25, .5, 1, 2} × α_text, α_image ∈ {0, .25, .5}, w = 1/.5/.5, K_f = 100. Every
config chosen on validation applied once to test (H200). **λ = 0.1 wins on Arts validation** (best fused 0.1415 vs 0.1365;
`mmgen_runs/geo/p2_lambda_choice.json`) and is used on Instruments and Games.

Arts (test HR@10 / NDCG@10; CIs on HR@10):

| run | best / stopped epoch | dense alone, valid / test HR@10 | test w_d = 0 | test, selected (w_d = .5, rule A, α = 0) | selected − same run w_d = 0 | − P1a (ii) | − P1a + 1c | − C |
|---|---|---|---|---|---|---|---|---|
| P2a (λ .1) | 64 / 74 | 0.1286 / 0.1114 | 0.1225 / 0.0904 | 0.1225 / 0.0902 | −0.0001 [−.0018, +.0016] | −0.0003 [−.0032, +.0026] | −0.0016 [−.0046, +.0013] | −0.0042 [−.0074, −.0010] |
| P2b (λ .5) | 63 / 73 | 0.1309 / 0.1134 | 0.1170 / 0.0863 | 0.1190 / 0.0882 | +0.0021 [+.0005, +.0036] | −0.0037 [−.0067, −.0009] | −0.0050 [−.0080, −.0021] | −0.0077 [−.0108, −.0045] |

ms/user 19.0 (both, H200) vs P1a 19.1. P1a seed 42 for reference: best epoch 56, stopped 66.

Reading:
- **No gain on Arts.** λ = 0.1 leaves the model at P1a (w_d = 0: −0.0002 vs P1a) and the dense term adds nothing on test
  (+0.0018 valid → −0.0001 test). λ = 0.5 costs the base model 0.0058 HR@10; the dense term recovers about a third.
- **The dense head alone is a decent retriever** (test HR@10 0.111–0.113, from one decoder step) but correlated with what
  the fused score already has.
- **With 1c:** the joint grid chose α = 0 for both runs, so dense + 1c = dense alone; the views do not stack on the dense head.
- **Rule B = rule A** for the selected config: adding w_d · logsumexp of the dense probabilities per f never changes which
  100 f codes are kept.

Instruments / Games (P2a, λ = 0.1, seed 42; evals 22680023/25/26/27/45 on H200, CIs `round20_collect` 23474593/94 ->
`geo/round20_<D>.json`; K_f = 100 as on Arts):

| dataset | best / stopped epoch | dense alone, valid / test HR@10 | test w_d = 0 | test, selected | selected − same run w_d = 0 | − P1a (ii) | − P1a + 1c | − C | ms/user |
|---|---|---|---|---|---|---|---|---|---|
| Instruments | 48 / 58 | 0.1514 / 0.1222 | 0.1283 | 0.1294 (w_d = 1, rule B ≡ A, α = 0) | +0.0011 [−.0007, +.0031] | +0.0004 [−.0025, +.0035] | −0.0020 [−.0050, +.0011] | −0.0007 [−.0038, +.0026] | 14.8 |
| Games | 61 / 71 | 0.0911 / 0.0798 | 0.0986 | 0.0993 (w_d = .25, rule A, α = 0) | +0.0007 [−.0004, +.0018] | −0.0016 [−.0039, +.0007] | −0.0019 [−.0042, +.0004] | −0.0022 [−.0048, +.0001] | 20.2 |

With 1c the joint grid again chose α = 0 (dense + 1c = dense alone). Rescues (C hit / w_d = 0 miss): Instruments 426 users, 60
rescued, f rank (full) median 10, dense-only rank < 10 for 82%; Games 1,576 users, 143 rescued, median 5, 76%.

**Decision (Task 2 closed):** no dataset gains (every CI vs its own w_d = 0 and vs P1a includes 0, and P2a's base model is at or
below P1a); the dense head stays out of the main method.

### 20.8 Task 0 extension: what the dense term rescues (Arts, test)

Per-user diagnostics of the selected dense config (`dense_eval --mode apply`): target f rank by the selection term and by
the full-view log P(f), dense-only rank of the target.

| user set | users | rescued (hit with dense) | f rank (full) of rescued, median / top-1 share | rescued with dense-only rank < 10 | target f moved up by the selection term |
|---|---|---|---|---|---|
| P2a: C hit, P2a w_d = 0 miss | 689 | 65 | 4 / 22% | 80% | 0% |
| P2a: C hit, P1a seed 42 miss (§20.1 set) | 643 | 185 | 3 / 27% | 71% | 0% |
| P2b: C hit, P2b w_d = 0 miss | 734 | 64 | 5 / 28% | 81% | 0% |

Across all users P2a's dense term turns 176 hits into misses (≈ the rescues; net −0.0001). The 643-user row mixes the dense
term with P2a ≠ P1a (different training), so its 185 is not the dense term's effect alone.

Reading: **the dense term does not fix cross-f ranking by moving the target's f up** (rule A keeps the selection; rule B never
moves it either). It rescues users by reordering items across the kept f codes, mostly targets the dense head alone already
ranks in its top 10 and whose f is not the top f. That is the error Task 0 found, but the reordering swaps out as many hits
as it rescues. Instruments / Games: same pattern (counts in 20.7).

### 20.9 Remaining / TODO

- [x] Task 2 on Instruments and Games (λ = 0.1): 20.7 (2026-11-17).
- [x] K_f = 50 adopted by the validation rule (§19.7); paired CI K_f = 50 vs 100 on test still to add (`kf_ranks.pt`).
- [ ] baselines_all.json: add P1a and P1a + 1c 3-seed rows (`collect_baselines.py` or a separate entry).
- [ ] AGENTS.md §1 / §7: Task 3 means, Task 2 outcome, K_f choice.
- [x] Task 2 decided: no dataset gains, the dense head stays out of the main method (20.7).

## 21. Training-side view methods to absorb the 1c gain (Arts screen, then Instruments)

Goal: get 1c's gain (or more) from training, with plain full-view inference at no extra cost. Base = P1a §19 at K_f = 50.
Round 20's remaining jobs are untouched; round 21 writes only `r21_*` files.

### 21.1 Runs (Arts, seed 42) and implementation

Code: `macrec/r21_views.py` (datasets, collator, `GroupedItemMFDT5`), `macrec/finetune_r21.py` (entry = P1a's
`finetune_geo.py --mfd --geo codebook --item_enc` with one change swapped in), `sbatch/r21/run_r21_train.sh` (VAR G0, A01, A05,
B01, B05, C033, C060 -> `mmgen_runs/mfd/<D>/r21_<VAR>/seed42`). Commit `60b73f8`.

| run | change on top of P1a | batch per optimizer step | steps / epoch (Arts / Instruments; P1a 316 / 248) |
|---|---|---|---|
| G0 | one example = one pair with its 3 views in the same step; loss = mean over the 3 views of P1a's loss (= P1a's scale) | 341 pairs x 3 = 1,023 sequences, accumulation 1 | 316 / 249 |
| A01, A05 | G0 (mean) + β KL(stopgrad(p̄) ‖ p_full), p̄ = mean of the 3 views' f distributions, β = 0.1 / 0.5 | as G0 | 316 / 249 |
| B01, B05 | G0 + β · mean over view pairs of the symmetric KL, gradients to both sides, β = 0.1 / 0.5 | as G0 | 316 / 249 |
| C033, C060 | P1a's layout (3 independent examples per pair per epoch), each history item draws its view: full with p_full = 1/3 / 0.6, else text / image with equal probability, redrawn every build | 256 x 4 = 1,024 (= P1a) | 316 / 248 |

Choices where the spec did not fit the code exactly (stated, then continued):
- **Batch for grouped runs:** 1,024 is not a multiple of 3, so a step is 341 pairs = 1,023 sequences in one micro-batch
  (accumulation 1 instead of P1a's 256 x 4; same AdamW, LR, schedule). Steps per epoch match P1a on Arts (316); on Instruments
  they are 249 vs 248 (+0.4%, ceil(84,890 / 341)); 342 or 343 pairs would match 248 but break 1,024 more. Every view still
  appears once per pair per epoch (3 encoder sequences per pair).
- **Loss scale (changed before any training, commit `d9cc025`):** the first version summed the three views' losses (3 x P1a's
  scale), on the argument that AdamW ignores the scale. That fails under gradient clipping, and P1a clips at max_grad_norm
  1.0 on **every** logged step (logged pre-clip norms 1.62–6.24 on Arts, 2.02–6.37 on Instruments; 100% of 417 / 282 logged
  steps, every 50th step). G0 / A / B therefore use the **mean over the three views** (G0 loss = P1a's loss on the same
  sequences, checked in the gate), with β applied on top of that mean. (Since P1a's norms are always above 1, a 3x scale would
  also have clipped on every step, but the mean keeps G0 a clean control by construction.) Every round-21 run logs the
  pre-clip gradient norm of every optimizer step (`<run>/grad_norms.json`, `train_stats.json` r21.clip: clipped share,
  quantiles); reported per run in 21.2 / 21.3.
- **f distribution:** softmax over the 256 `<s0_*>` codes of the text-branch logits at position 0 (the logits the f loss uses,
  restricted to the shared codes, as inference's log P(f)); all 256 codes are used in both datasets.
- **Early stopping:** the spec says patience 10 on validation HR@10; P1a actually stops on **validation loss** (patience 10,
  best checkpoint by validation loss, full-view validation set), so every run keeps P1a's criterion. The extra terms are
  training-only: validation loss = P1a's MFD CE (checked), so the criterion is comparable across runs.
- **1c grid at K_f = 50:** round 20's grid (w_t, w_i in {.25, .5, .75, 1}, α in {0, .25, .5, 1}² minus (0, 0)) with K_f fixed at
  the main setting 50 instead of {100, 200}. The P1a reference row is re-evaluated with the same script (plain and 1c at K_f = 50).

Gate (`sbatch/r21/r21_gate.sbatch`; first run 22481497 / 22481498 with the summed loss, re-run 22484120 Arts / 22484121
Instruments after the change; `geo/<D>/r21_check.json`): grouped layout equals MVMFDDataset's three views row for row; G0 loss =
P1a loss; HF's loop clips through the wrapped `accelerator.clip_grad_norm_` and P1a's max_grad_norm is 1.0; eval loss = P1a's; A / B loss − G0 = β x KL
recomputed independently; A sends no gradient to the text / image views' f logits, B to all three; C's item-level view rates
0.335 / 0.335 / 0.329 (p_full 1/3) and 0.600 / 0.197 / 0.203 (0.6), redrawn every build, target = full SID; validation = full
view; steps per epoch as above. Config diff of every dry run vs P1a's dry run (`geo/gate/<D>/r21_config_diff.json`): only the
batch / accumulation (grouped), the examples counter and the model class differ.

Evaluation (`macrec/r21_eval.py`, `sbatch/r21/r21_eval.sbatch`, H200, batch 64): plain = setting (ii) at K_f = 50; 1c chosen on
validation; f diagnostics (true-f top-1, mean / median rank, recall@10) on valid and test; sanity: plain valid ranks from the
deployment path = exact ranks (smoke test 22481496: 1.0). Collection + CIs: `sbatch/tools/r21_collect.py` -> `geo/r21_<D>.json`.

Jobs (`mmgen_runs/logs/round21_jobs.txt`): P1a reference evals 22482988 (Arts) / 22482989 (Instruments); Arts packs 22484129
(G0 A01 A05 B01) and 22484130 (B05 C033 C060), after the Arts gate; Arts evals after each pack; stage 2 22484147 (the first
submission 22482990–99 was cancelled before any pack started) (Arts collection, best run per family by
Arts valid HR@10 with plain inference -> `geo/r21_family_choice.json`, then Instruments pack + evals + collection).

### 21.2 Arts results

**Reference row (done: job 22482988, H200; `geo/r21_Arts.json`).** P1a seed 42 re-evaluated with `r21_eval.py` at K_f = 50:

| run | valid HR@10 plain / 1c | test plain HR@10 / NDCG@10 | test +1c HR@10 / NDCG@10 (1c config) | plain − P1a+1c (HR@10) | plain − C | 1c − C | f top-1 v / t | true-f rank median (mean) v / t | f recall@10 v / t | best ep / steps | clipped | ms/user plain / 1c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a (ref) | 0.1415 / 0.1428 | 0.1227 / 0.0904 | 0.1241 / 0.0914 (w 1/.5, α .25/.25) | −0.0014 [−.0027, −.0001] | −0.0040 [−.0071, −.0009]; NDCG +0.0007 [−.0011, +.0026] | −0.0026 [−.0056, +.0005]; NDCG +0.0017 [−.0001, +.0036] | 0.131 / 0.117 | 24 (49.7) / 28 (53.4) | 0.347 / 0.320 | 56 / 20,856 | 100% of logged steps | 10.1 / 10.3 |

K_f = 50 reproduces P1a's K_f = 100 test numbers exactly (0.1227 / 0.0904). The promotion bar on Arts is therefore **valid HR@10
≥ 0.1435** (P1a plain 0.1415 + 0.002), plain inference.

**All Arts runs (done 2026-11-11; packs 22547247 / 22547248, evals 22547249–55, H200; `geo/r21_Arts.json`).** Test CIs are on
HR@10 with plain inference unless stated; "clipped" = share of optimizer steps whose pre-clip gradient norm > 1.0 (every step
logged for round-21 runs; every 50th for P1a).

| run | valid HR@10 plain / 1c | test plain HR@10 / NDCG@10 | test +1c HR@10 / NDCG@10 (1c config) | plain − P1a plain | plain − P1a+1c | plain − C | 1c − C | f top-1 v / t | true-f rank median (mean) v / t | f recall@10 v / t | best ep / steps / train h | clipped (median norm) | ms/user plain / 1c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a (ref) | 0.1415 / 0.1428 | 0.1227 / 0.0904 | 0.1241 / 0.0914 (w 1/.5, α .25/.25) | 0 | −0.0014 [−.0027, −.0001] | −0.0040 [−.0071, −.0009] | −0.0026 [−.0056, +.0005] | 0.131 / 0.117 | 24 (49.7) / 28 (53.4) | 0.347 / 0.320 | 56 / 20,856 / 2.84 | 1.000 (2.66) | 10.1 / 10.3 |
| G0 | 0.1414 / 0.1433 | 0.1237 / 0.0906 | 0.1234 / 0.0907 (w 1/1, α .5/.25) | +0.0009 [−.0018, +.0036] | −0.0004 [−.0030, +.0023] | −0.0030 [−.0060, +.0000] | −0.0032 [−.0062, −.0001] | 0.132 / 0.118 | 24 (49.3) / 28 (52.9) | 0.347 / 0.323 | 68 / 24,648 / 1.20 | 0.135 (0.77) | 10.1 / 10.3 |
| **A01** | **0.1435** / 0.1458 | **0.1260 / 0.0920** | 0.1268 / 0.0921 (w 1/.25, α 0/.25) | **+0.0033 [+.0005, +.0059]** | +0.0019 [−.0008, +.0046] | −0.0007 [−.0038, +.0026] | +0.0001 [−.0030, +.0032] | 0.134 / 0.119 | 23 (48.6) / 27 (52.4) | 0.352 / 0.328 | 75 / 26,860 / 1.32 | 0.122 (0.76) | 10.1 / 10.2 |
| A05 | 0.1403 / 0.1419 | 0.1246 / 0.0906 | 0.1248 / 0.0909 (w 1/.5, α .5/0) | +0.0019 [−.0009, +.0045] | +0.0005 [−.0023, +.0032] | −0.0021 [−.0051, +.0010] | −0.0019 [−.0049, +.0010] | 0.132 / 0.119 | 23 (48.1) / 26 (51.8) | 0.351 / 0.325 | 75 / 26,860 / 1.32 | 0.116 (0.76) | 10.1 / 10.2 |
| B01 | 0.1418 / 0.1430 | 0.1239 / 0.0908 | 0.1247 / 0.0912 (w 1/.5, α .25/.25) | +0.0012 [−.0014, +.0040] | −0.0001 [−.0028, +.0026] | −0.0028 [−.0057, +.0003] | −0.0020 [−.0051, +.0010] | 0.131 / 0.119 | 23 (48.2) / 27 (51.9) | 0.353 / 0.326 | 75 / 26,860 / 1.32 | 0.119 (0.76) | 10.1 / 10.3 |
| B05 | 0.1364 / 0.1383 | 0.1187 / 0.0857 | 0.1192 / 0.0862 (w 1/.25, α .25/0) | −0.0040 [−.0068, −.0013] | −0.0054 [−.0083, −.0025] | −0.0080 [−.0111, −.0048] | −0.0075 [−.0106, −.0044] | 0.122 / 0.109 | 24 (48.2) / 28 (52.1) | 0.342 / 0.314 | 75 / 26,860 / 0.88 | 0.112 (0.75) | 10.4 / 10.5 |
| **C033** | **0.1427** / 0.1456 | **0.1261 / 0.0931** | 0.1268 / 0.0938 (w 1/.75, α 0/.5) | **+0.0033 [+.0006, +.0060]** | +0.0020 [−.0008, +.0047] | −0.0006 [−.0037, +.0025] | +0.0001 [−.0029, +.0032] | 0.132 / 0.120 | 24 (49.9) / 28 (53.1) | 0.348 / 0.325 | 58 / 21,488 / 1.13 | 1.000 (2.67) | 10.0 / 10.2 |
| C060 | 0.1399 / 0.1423 | 0.1232 / 0.0908 | 0.1249 / 0.0918 (w 1/.5, α 0/.25) | +0.0005 [−.0023, +.0033] | −0.0009 [−.0036, +.0019] | −0.0035 [−.0066, −.0003] | −0.0018 [−.0049, +.0013] | 0.130 / 0.119 | 24 (50.5) / 29 (53.7) | 0.344 / 0.321 | 50 / 18,960 / 1.06 | 1.000 (2.79) | 10.0 / 10.1 |

Test NDCG@10 with plain inference vs P1a / vs C: A01 +0.0016 [+.0001, +.0031] / +0.0024 [+.0005, +.0041]; C033 +0.0027
[+.0012, +.0043] / +0.0035 [+.0016, +.0053]; G0 +0.0002 / +0.0010, A05 +0.0002 / +0.0010, B01 +0.0004 / +0.0011, C060 +0.0004 /
+0.0011 (all CIs include 0); B05 −0.0047 / −0.0040 (CIs < 0). Train hours of packed runs are contended wall-clock (4 or 3 runs
per GPU) and not comparable with P1a's (alone). Per-family choice for Instruments (`geo/r21_family_choice.json`): G0, A01 (0.1435
vs A05 0.1403), B01 (0.1418 vs B05 0.1364), C033 (0.1427 vs C060 0.1399).

**Confound found after the runs: the grouped runs train in a different clipping regime.** P1a, C033 and C060 clip on 100% of
steps (pre-clip norm median 2.7); G0 / A / B on 12–14% (median 0.76). Cause: transformers 4.47.0 does not divide the loss by
`gradient_accumulation_steps` (`Trainer.create_accelerator_and_postprocess`: "We explicitly don't rely on the Accelerator to do
gradient accumulation", so accelerate's division is off, and `training_step` does not divide either), so with 256 x 4 the
backward pass sums four micro-batch mean losses: about 4 x the gradient of the 1,024-row mean. Every 256 x 4 run in this repo
(P1a, all MFD / chain runs, the C / D baselines) is in that regime, clipped at 1.0 on essentially every step; the grouped runs,
one micro-batch of 1,023 rows, see the true mean gradient (norm ~0.8) and are mostly unclipped. (Adam is insensitive to the
4 x itself; what differs is whether every step is renormalised to norm 1.) So:
- **C033 vs P1a is clean** (same layout, batch, accumulation and clipping regime): +0.0033 test HR@10 (CI > 0), +0.0027 NDCG@10.
- **A01 vs G0 is clean** (same grouped batch and regime): the ensemble-teacher KL adds +0.0020 valid and +0.0023 test HR@10.
- **G0 vs P1a, and therefore A / B vs P1a, mix two changes:** views grouped in one step and the unclipped optimisation (and
  G0 / A / B stop later: best epoch 68–75 vs 56).
- A regime-matched grouped control (85 pairs = 255 rows x 4 micro-batches, the same accumulation path as P1a, 1,020 rows per
  step) separates them: §21.3.

**Job note (2026-11-13).** The packs listed in §21.3–21.5 never started (fair-share factor 500 vs ~1,450–2,000 for the jobs
ahead; the scheduler's start estimate was the same for any time / CPU / memory request, i.e. priority-bound, not size-bound). They
were cancelled and merged into two GPU jobs so that only two slots are needed: **job A 23001937** (Instruments G0, A01, B01, C033 +
Arts / Instruments G0acc, A01acc; 8 runs) and **job B 23001938** (nice 100: Arts A01 / C033 seeds 43 / 44 + AC1, AC0; 6 runs),
24 CPUs / 140 GB / 16 h each (a 4-run pack peaked at 37 GB GPU memory, 98% utilisation; all A100 / H100 have 80 GB). Evals,
collections, stages and gain diagnostics are re-chained on them; current IDs in `mmgen_runs/logs/round21_jobs.txt`. Runs share
a GPU with more neighbours, so their train hours are not comparable with earlier packs (metrics are unaffected).

### 21.3 Clipping-regime controls (Arts and Instruments, seed 42)

Decision (2026-11-11): the transformers 4.47 accumulation behaviour is **not** fixed globally (P1a, C and every baseline share
it, so comparisons with C stay valid); it is documented as a gotcha (AGENTS.md §6) and for the paper's appendix. Two grouped
runs in P1a's exact accumulation path: **G0acc** (= G0) and **A01acc** (= A01), 85 pairs x 3 rows = 255 rows per micro-batch x 4
micro-batches = 1,020 rows per optimizer step (P1a: 1,024), mean-over-views loss per micro-batch, summed over the 4 micro-batches by
the Trainer exactly as P1a's. Steps per epoch: Arts ceil(107,566 / 85) = 1,266 micro-batches -> 316–317 (P1a 316); Instruments
999 -> 249–250 (P1a 248); exact numbers from train_stats below. Contrasts (paired, test, plain; valid difference alongside):
- grouping effect: **G0acc − P1a**;
- clipping / optimiser effect: **G0 − G0acc**;
- teacher-KL effect in P1a's regime: **A01acc − G0acc** (and in the one-micro-batch regime: A01 − G0, §21.2).

Code `9d189dd` (run_r21_train.sh VAR G0acc / A01acc), gate re-run 22679927 (Arts) / 22679928 (Instruments): new checks 7b (steps
per epoch at 85 x 4) and 9 (AC rows / loss); the gate now replaces `r21_check.json` only when every check passes and merges
`r21_config_diff.json` per run, so a gate run can no longer block queued runs. Pack 22679930 (Arts + Instruments G0acc, A01acc),
evals Arts 22679936 / 22679938, Instruments 22679937 / 22679949; collections 22679950 (Arts), 22679951 (Instruments, after the
round-21 Instruments evals too).

**Done (job A 23001937, evals 23001939–99, collections 23002000 / 23002001; `geo/r21_<D>.json` "pairs").** Plain K_f = 50:

| dataset | run | regime (clipped share) | valid HR@10 | test HR@10 / NDCG@10 | test +1c HR@10 | best ep / steps per ep |
|---|---|---|---|---|---|---|
| Arts | P1a | 256 x 4 (100%) | 0.1415 | 0.1227 / 0.0904 | 0.1241 | 56 / 316 |
| | G0acc | 85 x 4 (100%) | 0.1404 | 0.1246 / 0.0922 | 0.1261 | 78 / 317 |
| | G0 | 341 x 1 (13.5%) | 0.1414 | 0.1237 / 0.0906 | 0.1234 | 68 / 316 |
| | A01acc | 85 x 4 (100%) | 0.1414 | 0.1261 / 0.0929 | 0.1268 | 75 / 317 |
| | A01 | 341 x 1 (12.2%) | 0.1435 | 0.1260 / 0.0920 | 0.1268 | 75 / 316 |
| Instruments | P1a | 256 x 4 (100%) | 0.1545 | 0.1291 / 0.1006 | 0.1314 | 47 / 248 |
| | G0acc | 85 x 4 (100%) | 0.1576 | 0.1289 / 0.0998 | 0.1299 | 61 / 249 |
| | G0 | 341 x 1 (15.7%) | 0.1574 | 0.1279 / 0.0996 | 0.1281 | 58 / 249 |
| | A01acc | 85 x 4 (100%) | 0.1591 | 0.1269 / 0.0989 | 0.1268 | 58 / 249 |
| | A01 | 341 x 1 (15.6%) | 0.1574 | 0.1280 / 0.0994 | 0.1284 | 58 / 249 |

Contrasts (plain; test HR@10 paired CI, valid difference):

| contrast | Arts test | Arts valid | Instruments test | Instruments valid |
|---|---|---|---|---|
| grouping: G0acc − P1a | +0.0019 [−.0008, +.0045] | −0.0012 | −0.0003 [−.0032, +.0027] | +0.0031 |
| clipping / optimiser: G0 − G0acc | −0.0009 [−.0036, +.0018] | +0.0011 | −0.0009 [−.0038, +.0016] | −0.0001 |
| teacher KL, P1a regime: A01acc − G0acc | +0.0014 [−.0012, +.0041] | +0.0011 | −0.0019 [−.0046, +.0006] | +0.0016 |
| teacher KL, one micro-batch: A01 − G0 | +0.0023 [−.0002, +.0048] | +0.0020 | +0.0001 [−.0024, +.0026] | +0.0000 |
| A01acc − P1a | +0.0033 [+.0008, +.0059] | −0.0001 | −0.0022 [−.0051, +.0005] | +0.0047 |
| A01 − A01acc | −0.0000 [−.0024, +.0024] | +0.0020 | +0.0011 [−.0013, +.0034] | −0.0017 |

Reading:
- **No contrast is significant on test, and none has a consistent sign across datasets and splits.** The clipping regime
  (G0 − G0acc) is −0.0009 on test on both datasets with validation differences of +0.0011 / −0.0001: within noise. Grouping and
  the teacher KL each move Arts test by +0.0014 to +0.0023 and Instruments test by −0.0019 to +0.0001.
- **So the confound does not explain the Arts gains:** A01acc (P1a's regime) reproduces A01's Arts test numbers (0.1261 vs
  0.1260), and the regimes give the same f diagnostics (§21.6).
- **Validation and test disagree on both datasets:** on Instruments every grouped run gains +0.0029 to +0.0047 valid HR@10 over
  P1a yet none gains on test (−0.0003 to −0.0022); on Arts A01acc is +0.0033 on test with −0.0001 on validation. With these
  effect sizes (≈ 0.002–0.003, CI half-width ≈ 0.0027 on 22k users) single-seed selection is near its resolution; §21.5's seeds
  decide.

### 21.4 A + C combos (Arts, seed 42)

A (ensemble-teacher KL) and C (item-level random views) together, in P1a's regime (85 pairs x 4). Grouped rows per pair: [full view
(the student, = inference), item-random view, item-random view], random rows redrawn per build; loss = mean over the 3 rows of the
MFD loss + 0.1 KL(stopgrad(p̄) ‖ p_full), p̄ = mean of the 3 rows' f distributions (`r21_views.GroupedRandDataset`, `--r21_mode AC`).
**AC1**: random rows p_full = 1/3 (as C033); **AC0**: p_full = 0 (each item text-only or image-only, 50/50). Gate check 9: row 0 =
full view, per-item view rates, redraws, loss − G0 = β KL. Evaluation as §21.2; CIs vs P1a, C033, A01, A01acc and C. Chained to
Instruments seed 42 only if a combo beats **both** C033 (0.1427) and A01 (0.1435) on Arts validation HR@10 (plain)
(`tools/r21_combo_choice.py`). Jobs: in job B 23001938; evals 23002025 (AC1) / 23002026 (AC0), collection 23002028, combo stage
23002029, gain diagnostic 23002030.

**AC1 (done, eval 23002025):** valid HR@10 0.1411 / +1c 0.1427; test 0.1259 / 0.0926, +1c 0.1262 / 0.0930; f top-1 valid / test
0.132 / 0.119; best epoch 72, 25,994 steps, 100% of steps clipped (P1a's regime). Valid 0.1411 is below both C033 (0.1427) and A01
(0.1435), so AC1 is **not** chained to Instruments; on test it equals A01 / C033 seed 42 (0.1260 / 0.1261): combining A and C adds
nothing over either. **AC0 (done, eval 23002026; collection 23002028, combo stage 23002029, gain diagnostic 23002030):** valid 0.1429 / +1c 0.1442;
test 0.1244 / 0.0914, +1c 0.1243 / 0.0917; f top-1 valid / test 0.133 / 0.121; best epoch 77; 100% of steps clipped.

| combo | valid HR@10 | test HR@10 / NDCG@10 | − P1a | − P1a+1c | − C | − C033 | − A01 | − A01acc |
|---|---|---|---|---|---|---|---|---|
| AC1 | 0.1411 | 0.1259 / 0.0926 | +0.0032 [+.0005, +.0059] | +0.0018 [−.0009, +.0045] | −0.0008 [−.0039, +.0023] | −0.0002 [−.0030, +.0026] | −0.0001 [−.0027, +.0028] | −0.0002 [−.0028, +.0026] |
| AC0 | 0.1429 | 0.1244 / 0.0914 | +0.0016 [−.0011, +.0044] | +0.0003 [−.0026, +.0030] | −0.0023 [−.0055, +.0011] | −0.0017 [−.0045, +.0009] | −0.0017 [−.0044, +.0011] | −0.0017 [−.0044, +.0011] |

Gain diagnostic (§21.6 method): AC0 mean margin −2.147, f top-1 0.121; AC1 −2.187, 0.119 (A01 −2.142). Neither combo beats both C033
(0.1427) and A01 (0.1435) on Arts validation, so none was chained to Instruments (`geo/r21_combo_choice.json`). **Closed:**
combining A and C adds nothing over either alone (AC1 = A01 = C033 on test; AC0, the more diverse teacher, is lower); no more combo
runs.

### 21.5 Three seeds on Arts: A01 and C033

A01 (exact screened config: grouped, one micro-batch of 1,023 rows) and C033 (P1a regime) at seeds 43 / 44, plus P1a seeds 43 / 44
re-evaluated with `r21_eval.py` so every reference row uses the same evaluation (plain K_f = 50, +1c chosen on each seed's own
validation). Table (`tools/r21_seeds.py` -> `geo/r21_seeds_Arts.json`): mean ± std over 42/43/44 of P1a, P1a+1c, A01, A01+1c, C033,
C033+1c, C merged, D; per seed paired CIs vs C of the same seed and vs P1a (plain, +1c) of the same seed. Jobs: pack 22679953
(nice 100), evals 22679961–66 (incl. P1a 43 / 44), table 22679967.

**P1a reference re-evals at seeds 43 / 44 (done, jobs 22679961 / 22679964):** test plain HR@10 / NDCG@10 0.1240 / 0.0910 and
0.1232 / 0.0913 (same as §20.5's K_f = 100 numbers), +1c 0.1237 / 0.0912 (seed 43: 1c below plain on test) and 0.1240 / 0.0918;
valid plain 0.1377 / 0.1405. **Done (job B 23001938 trained 2026-11-15; evals 23002005–16; table 23002017; `geo/r21_seeds_Arts.json`).**

Test, mean ± std over seeds 42 / 43 / 44 (HR@10 / NDCG@10):

| run | HR@10 | NDCG@10 | per-seed HR@10 |
|---|---|---|---|
| P1a | 0.1233 ± .0006 | 0.0909 ± .0005 | 0.1227 / 0.1240 / 0.1232 |
| P1a + 1c | 0.1239 ± .0002 | 0.0915 ± .0003 | 0.1241 / 0.1237 / 0.1240 |
| **A01** | **0.1263 ± .0005** | **0.0923 ± .0004** | 0.1260 / 0.1269 / 0.1260 |
| A01 + 1c | 0.1265 ± .0004 | 0.0925 ± .0004 | 0.1268 / 0.1260 / 0.1267 |
| C033 | 0.1254 ± .0011 | 0.0920 ± .0010 | 0.1261 / 0.1261 / 0.1242 |
| C033 + 1c | 0.1258 ± .0011 | 0.0924 ± .0012 | 0.1268 / 0.1258 / 0.1247 |
| C (merged) | 0.1262 ± .0012 | 0.0898 ± .0011 | 0.1267 / 0.1270 / 0.1248 |
| D (merged) | 0.1255 ± .0027 | 0.0893 ± .0021 | 0.1277 / 0.1224 / 0.1264 |

Validation HR@10 (plain), seeds 42 / 43 / 44: P1a 0.1415 / 0.1377 / 0.1405; A01 0.1435 / 0.1419 / 0.1427 (+0.0020 / +0.0042 /
+0.0022); C033 0.1427 / 0.1432 / 0.1409 (+0.0012 / +0.0055 / +0.0004).

Paired CIs per seed (test HR@10 / NDCG@10; vs C of the same seed and vs P1a of the same seed):

| seed | A01 − P1a | A01 − P1a+1c | A01 − C | C033 − P1a | C033 − P1a+1c | C033 − C | P1a − C |
|---|---|---|---|---|---|---|---|
| 42 | +.0033 [+.0005, +.0059] / +.0016 [+.0001, +.0031] | +.0019 [−.0008, +.0046] | −.0007 [−.0038, +.0026] / +.0024 [+.0005, +.0041] | +.0033 [+.0006, +.0060] / +.0027 [+.0012, +.0043] | +.0020 [−.0008, +.0047] | −.0006 [−.0037, +.0025] / +.0035 [+.0016, +.0053] | −.0040 [−.0071, −.0009] |
| 43 | +.0029 [+.0002, +.0058] / +.0017 [+.0003, +.0033] | +.0032 [+.0007, +.0060] | −.0001 [−.0028, +.0029] / +.0018 [−.0000, +.0036] | +.0021 [−.0007, +.0049] / +.0007 [−.0008, +.0022] | +.0024 [−.0004, +.0051] | −.0009 [−.0041, +.0020] / +.0007 [−.0012, +.0025] | −.0030 [−.0059, −.0000] |
| 44 | +.0028 [+.0001, +.0053] / +.0010 [−.0005, +.0025] | +.0019 [−.0008, +.0045] | +.0011 [−.0020, +.0040] / +.0035 [+.0016, +.0053] | +.0010 [−.0015, +.0037] / −.0002 [−.0016, +.0013] | +.0001 [−.0024, +.0028] | −.0007 [−.0037, +.0024] / +.0023 [+.0005, +.0042] | −.0017 [−.0047, +.0014] |

Reading:
- **A01 is a reproducible Arts gain:** +0.0030 test HR@10 over P1a on the 3-seed mean (0.1263 vs 0.1233; seed spreads ±0.0005 /
  ±0.0006), with the paired CI > 0 on **every** seed; +0.0024 over P1a + 1c (CI > 0 on seed 43, touching 0 on 42 / 44).
  Validation agrees on every seed (+0.0020 / +0.0042 / +0.0022): A01 meets the Arts promotion bar (valid ≥ P1a + 0.002) on all
  three seeds (seed 42 at the bar).
- **A01 closes the HR@10 gap to C on Arts** (0.1263 vs 0.1262; per-seed CIs include 0) and **beats C on NDCG@10**
  (0.0923 vs 0.0898; CI > 0 on seeds 42 and 44, touching 0 on 43). Plain P1a was below C on HR@10 at every seed (CI < 0 on 42, 43).
- **C033 is weaker and seed-dependent:** +0.0021 mean over P1a; CI > 0 only on seed 42; seed 44 +0.0010 with validation +0.0004.
- **1c on top adds ~0.0002–0.0004 mean** for A01 / C033 (vs +0.0006 for P1a): the training-side change absorbs what 1c gave.
- A01's 1c α is again unstable across seeds (0 / .25, 0 / .25, 0 / .5), but plain A01 does not need it.
- Caveat for promotion: A01 did **not** carry to Instruments test at seed 42 (§21.7: −0.0012, valid +0.0029).




### 21.6 Where do A01 and C033 gain? (no training)

Per test user, plain K_f = 50 (`macrec/r21_gain_diag.py`, sanity: ranks = r21_eval's): log P(true f), margin log P(true f) −
log P(top f), true-f rank, and the target's rank split into candidates from OTHER f buckets above it (n_other) and from its OWN
bucket (n_within). Report (`tools/r21_gain_report.py` -> `geo/r21_gain_Arts.json`): mean log P(true f), mean / median margin for
P1a, G0, A01, C033 (+ G0acc, A01acc, AC1, AC0 when trained); users rescued (P1a miss -> hit) and lost (hit -> miss), each split
into f crossing the K_f cut / rank change mostly across buckets (|Δn_other| > |Δn_within|) / mostly within the own bucket / tie.
Jobs: 22679929 (P1a, G0, A01, C033), 22679952 (G0acc, A01acc), 22679973 (AC1, AC0).

**P1a, G0, A01, C033 (done, job 22679929; every run reproduces its r21_eval test ranks exactly; `geo/r21_gain_Arts.json`).**
Test, plain K_f = 50, 22,171 users:

| run | HR@10 | mean log P(true f) | margin log P(true f) − log P(top f), mean / median | f top-1 |
|---|---|---|---|---|
| P1a | 0.1227 | −4.713 | −2.337 / −2.126 | 0.1165 |
| G0 | 0.1237 | −4.686 | −2.286 / −2.098 | 0.1182 |
| A01 | 0.1260 | −4.651 | −2.142 / −1.951 | 0.1191 |
| C033 | 0.1261 | −4.697 | −2.311 / −2.118 | 0.1202 |

Rescued (P1a miss → hit) and lost (P1a hit → miss), by where the target's rank changed:

| run | rescued | of which: f crosses the K_f cut / across buckets / within own bucket / tie | lost | of which: cut / across / within / tie | Δ margin rescued / lost | true-f rank improved: rescued / lost |
|---|---|---|---|---|---|---|
| G0 | 456 | 35 / 406 / 13 / 2 | 435 | 29 / 391 / 15 / 0 | +0.50 / −0.44 | 64% / 9% |
| A01 | 482 | 29 / 435 / 17 / 1 | 409 | 24 / 372 / 11 / 2 | +0.50 / −0.27 | 62% / 13% |
| C033 | 516 | 39 / 458 / 12 / 7 | 442 | 31 / 393 / 14 / 4 | +0.58 / −0.53 | 70% / 11% |

(Median change of the other-bucket count above the target: −13 / −13 / −15 on rescued users, +13 / +13 / +15 on lost ones; the
own-bucket count's median change is 0 everywhere.)

Reading:
- **~90% of both rescues and losses are cross-bucket**: the target moves past (or behind) items of other f codes; only 2–4% are
  within its own bucket, 6–8% are the true f crossing the K_f = 50 cut. This is the Task-0 error type (§20.1), and both A01 and
  C033 act on it.
- **The net gain is a churn difference**: A01 +73 users (482 − 409), C033 +74 (516 − 442), G0 +21 (456 − 435). Each model swaps
  ~900 users relative to P1a for a net 20–75.
- **A01 works through P(f)**: its whole-population margin improves by +0.20 nats (−2.34 → −2.14) and mean log P(true f) by
  +0.06; its losses keep a smaller margin drop (−0.27). **C033 barely changes the population-level P(f)** (margin +0.03, log P(true f)
  +0.02) yet rescues the most users, with the largest margin swings on the churned users (+0.58 / −0.53): its gain is a reordering
  concentrated on specific users rather than a uniformly sharper P(f). This is why f top-1 hardly moves for either.
- G0 sits between P1a and A01 on every number; whether that is grouping or the clipping regime is §21.3.

**G0acc, A01acc (done, job 23002002):** G0acc HR@10 0.1246, mean log P(true f) −4.708, margin −2.314 / −2.138, f top-1 0.1178;
rescued 490 (cut 21 / across 450 / within 15 / tie 4), lost 448 (19 / 409 / 17 / 3). A01acc 0.1261, −4.645, −2.133 / −1.954, 0.1217;
rescued 478 (22 / 432 / 22 / 2), lost 404 (22 / 364 / 14 / 4). The teacher KL sharpens P(f) the same way in both regimes (margin
+0.20 nats over P1a for A01acc as for A01); grouping alone (G0acc) does not (margin +0.02). AC1 / AC0 rows: **TODO (pending)**.

### 21.7 Instruments results (round-21 family winners + regime controls)

**Reference row (done: job 22482989, H200; `geo/r21_Instruments.json`):**

| run | valid HR@10 plain / 1c | test plain HR@10 / NDCG@10 | test +1c HR@10 / NDCG@10 (1c config) | plain − P1a+1c (HR@10) | plain − C | 1c − C | f top-1 v / t | true-f rank median (mean) v / t | f recall@10 v / t | best ep / steps | clipped | ms/user plain / 1c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a (ref) | 0.1545 / 0.1563 | 0.1291 / 0.1006 | 0.1314 / 0.1018 (w 1/1, α 1/0) | −0.0022 [−.0036, −.0009] | −0.0010 [−.0044, +.0023]; NDCG +0.0008 [−.0009, +.0025] | +0.0012 [−.0021, +.0047]; NDCG +0.0021 [+.0003, +.0038] | 0.123 / 0.105 | 33 (53.9) / 36 (57.6) | 0.294 / 0.264 | 47 / 14,136 | 100% of logged steps | 8.0 / 8.1 |

**Round-21 family winners (done, job A; evals 23001939–42; `geo/r21_Instruments.json`).** Plain K_f = 50; CIs on test HR@10:

| run | valid HR@10 plain / 1c | test plain HR@10 / NDCG@10 | test +1c HR@10 / NDCG@10 | plain − P1a | plain − P1a+1c | plain − C | f top-1 v / t | true-f median v / t | clipped | best ep |
|---|---|---|---|---|---|---|---|---|---|---|
| P1a (ref) | 0.1545 / 0.1563 | 0.1291 / 0.1006 | 0.1314 / 0.1018 | 0 | −0.0022 [−.0036, −.0009] | −0.0010 [−.0044, +.0023] | 0.123 / 0.105 | 33 / 36 | 100% | 47 |
| G0 | 0.1574 / 0.1588 | 0.1279 / 0.0996 | 0.1281 / 0.1002 | −0.0012 [−.0042, +.0016] | −0.0034 [−.0064, −.0006] | −0.0022 [−.0054, +.0010] | 0.125 / 0.106 | 32 / 36 | 15.7% | 58 |
| A01 | 0.1574 / 0.1583 | 0.1280 / 0.0994 | 0.1284 / 0.0998 | −0.0012 [−.0040, +.0019] | −0.0034 [−.0062, −.0005] | −0.0022 [−.0053, +.0010] | 0.124 / 0.106 | 31 / 36 | 15.6% | 58 |
| B01 | 0.1539 / 0.1557 | 0.1267 / 0.0985 | 0.1259 / 0.0979 | −0.0025 [−.0051, +.0005] | −0.0047 [−.0075, −.0019] | −0.0034 [−.0066, −.0002] | 0.121 / 0.105 | 31 / 36 | 15.5% | 58 |
| **C033** | 0.1584 / 0.1598 | **0.1292 / 0.1010** | 0.1310 / 0.1019 | +0.0001 [−.0027, +.0030] | −0.0022 [−.0050, +.0008] | −0.0009 [−.0041, +.0024] | 0.126 / 0.107 | 32 / 36 | 100% | 51 |

Reading: **nothing carries to Instruments on test.** C033 ties P1a (+0.0001) and stays below P1a + 1c (−0.0022); A01 / G0 are
−0.0012, B01 −0.0025. On validation every run except B01 is +0.0029 to +0.0039 above P1a (the Arts-style gain appears on
validation only). 1c still adds on top (+0.0018 for C033, +0.0004 for A01). Regime controls on Instruments: §21.3.


### 21.9 A01 across datasets and seeds (round-21 finish)

A01 with its exact round-21 config (grouped views, one micro-batch of 341 pairs x 3 rows, teacher KL β = 0.1) trained on
Instruments seeds 43 / 44 and Games seeds 42 / 43 / 44 (5 runs, one GPU job); P1a re-evaluated with `r21_eval.py` on the same
seeds (Instruments 43 / 44, Games 42 / 43 / 44; the other references exist). Every run: plain K_f = 50, +1c chosen on its own
validation, f diagnostics (H200, batch 64). Table (`tools/r21_seeds_all.py` -> `geo/r21_seeds_all.json`): per dataset mean ± std
over seeds of P1a, P1a+1c, A01, A01+1c, C, D (valid and test); per seed paired CIs of A01 (and A01+1c) vs P1a, P1a+1c and C of
the same seed on validation and test (C's validation lists rebuilt like the test ones); pooled paired bootstrap of A01 − P1a and
A01 − C over all users of the three datasets (stratified by dataset; per seed and pooled over seeds; information only). No
promotion call is made here (decision with the user).

Jobs (`logs/round21_jobs.txt`): Games gate 23291207 (r21 checks on Games + A01 dry run), pack 23291209, P1a re-evals
23291210–20, A01 evals 23291223–30, table 23291845.

Job history: Games gate 23291207 failed (check 7b read P1a's reference dry run before the gate created it; fixed `8904100`);
the resubmitted pack 23398867 crashed at step 0 because `6b9bdda` (round 22) installed the grouped collator only with aux heads
(fixed `9341b52`; the trainer now collates one example at init, so a gate dry run catches a collator / dataset mismatch).
Current chain: gate 23504694, pack 23504695, A01 evals 23504696–703, table 23504712 (`tools/r21_seeds_all.py` → `geo/r21_seeds_all.json`).

**Results (2026-11-19).** Plain K_f = 50 and +1c; C and D are merged lists. Mean ± std over seeds 42/43/44, HR@10 / NDCG@10:

| | Instruments valid | Instruments test | Arts valid | Arts test | Games valid | Games test |
|---|---|---|---|---|---|---|
| P1a | 0.1562 / 0.1204 | 0.1294 ± .0002 / 0.1010 | 0.1399 / 0.1013 | 0.1233 ± .0006 / 0.0909 | 0.1123 / 0.0600 | 0.1004 ± .0004 / 0.0531 |
| P1a+1c | 0.1577 / 0.1209 | 0.1300 ± .0012 / 0.1014 | 0.1415 / 0.1019 | 0.1239 ± .0002 / 0.0915 | 0.1132 / 0.0603 | 0.1000 ± .0011 / 0.0529 |
| A01 | 0.1568 / 0.1198 | 0.1279 ± .0005 / 0.0991 | 0.1427 / 0.1028 | 0.1263 ± .0005 / 0.0923 | 0.1127 / 0.0599 | 0.0994 ± .0008 / 0.0528 |
| A01+1c | 0.1583 / 0.1205 | 0.1290 ± .0006 / 0.0997 | 0.1440 / 0.1033 | 0.1265 ± .0004 / 0.0925 | 0.1134 / 0.0601 | 0.1000 ± .0003 / 0.0530 |
| C | 0.1594 / 0.1208 | 0.1310 ± .0012 / 0.1006 | 0.1453 / 0.1025 | 0.1262 ± .0012 / 0.0898 | 0.1146 / 0.0611 | 0.1007 ± .0008 / 0.0537 |
| D | 0.1588 / 0.1201 | 0.1310 ± .0009 / 0.1011 | 0.1441 / 0.1016 | 0.1255 ± .0027 / 0.0893 | 0.1156 / 0.0618 | 0.1020 ± .0019 / 0.0539 |

Per-seed paired test CIs:
- **Arts.** A01 − P1a > 0 on every seed (CI > 0). A01 ties C on HR@10 and is above C on NDCG@10 (§21.5).
- **Instruments.** A01 − P1a is −0.0010 to −0.0022 HR@10 (CIs include 0), and NDCG@10 is lower (CI < 0 on seeds 43/44).
- **Instruments, A01 − C.** −0.0022, −0.0040 (CI < 0), −0.0030.
- **Games, A01 − P1a.** −0.0018, +0.0002, −0.0011 (all CIs include 0).
- **Games, A01 − C.** −0.0025 (CI < 0 on seed 42), +0.0003, −0.0015.
- **+1c on A01** adds +0.0002 (Arts) to +0.0011 (Instruments) test HR@10.

**Pooled bootstrap**, test, all three datasets (81,542 users per seed), HR@10:
- A01 − P1a: +0.0000 [−0.0008, +0.0009];
- A01 − C: −0.0012 [−0.0024, −0.0001].

NDCG@10: A01 − P1a −0.0001 [−0.0006, +0.0003]; A01 − C −0.0001 [−0.0009, +0.0006].

Evidence only, no promotion call:
- A01's gain over P1a is an Arts effect. It is consistent there, absent on Games, and slightly negative on Instruments.
- Pooled over the three datasets, A01 equals P1a and sits 0.0012 HR@10 below C, with NDCG@10 tied with C.

Leftovers closed: AC0 (§21.4) and the round-20 dense evals (§20.7: no gain, dense head out).

### 21.8 Interpretation and promotion

**Arts (Instruments pending).**
- **Plain inference reaches P1a + 1c:** A01 and C033 are +0.0019 / +0.0020 test HR@10 over P1a + 1c (CIs include 0) and
  +0.0033 over plain P1a (CI > 0), at no inference cost; both tie C on HR@10 (−0.0007 / −0.0006) and beat C on NDCG@10 (CI > 0).
- **1c adds little on top:** +0.0008 (A01) / +0.0007 (C033) test HR@10 vs +0.0014 for P1a; validation still picks a non-zero α.
- **f diagnostics move with HR@10 only weakly:** f top-1 +0.001 to +0.003, true-f median rank −1, recall@10 +0.005 for A01; B05,
  the worst run, has the lowest f top-1 (0.109 test). The gains are not mainly a better P(f) top-1.
- **G0 alone ≈ P1a** (valid −0.0001, test +0.0009, CIs include 0), but in a different clipping regime (above), so "grouping
  has no effect" is not established; A and B are read against G0.
- **Promotion bar (Arts valid ≥ 0.1435):** A01 0.14348 (bar 0.14349: misses by 1e-5, i.e. at the bar); C033 0.1427 (misses
  by 0.0008). Neither clears it strictly on validation; both clear it on test. Instruments decides (21.7).

**TODO (after Instruments):** final answers to: does any method reach or beat P1a + 1c with plain inference; does 1c still add on top; do the f
diagnostics move with HR@10; is G0 different from P1a (if yes, A and B are read against G0). Promotion bar: Arts valid HR@10
≥ P1a plain + 0.002 with plain inference, holding on Instruments.

## 22. Round 22: three cheap explorations on A01 (E3, E2, E1)

Exploratory probes; none is the final method. Base model for every E-task = **A01** (round 21, exact config). Seed 42 and Arts
unless stated; valid-only selection, test once; H200, batch 64, K_f = 50. Code `6b9bdda`; jobs `mmgen_runs/logs/round22_jobs.txt`.

### 22.1 E3: codebook-smoothed P(f) (no training)

`macrec/r22_e3_smooth.py`: c_f = row k of `shared_rq.vq_layers.0` of the locked v1 tokenizer for `<s0_k>`; K(f′, f) =
softmax_f(−‖c_f′ − c_f‖² / τ) (rows sum to 1); P′(f) = (1 − λ) P(f) + λ Σ_f′ P(f′) K(f′, f); log P′ replaces log P in the f term
and in the top-K_f choice (branch terms unchanged, w = 1 / .5 / .5). Grid on validation: τ ∈ {0.25, 0.5, 1, 2, 4} × the median
pairwise squared codebook distance, λ ∈ {0, 0.1, 0.25, 0.5} (λ = 0 = plain A01; sanity: equals A01's r21_eval valid ranks).
Test once: chosen and plain, deployment path, timed. Diagnostic (`tools/r22_e3_report.py`): on C-hit / A01-miss test users, the
share of the codes ranked above the target's f (by A01's P(f), up to 64) that are among the target f's 5 nearest codebook
neighbours, and how often the top code is one of them, vs the chance rate 5 / 255. Runs: A01 Arts 42 / 43 / 44 and Instruments 42
now (jobs 23291807–16, report 23291831); Instruments 43 / 44 and Games 42 / 43 / 44 as Part 1 delivers them (now 23504707–11,
report 23504713).

Results (test HR@10, H200, batch 64; `geo/r22_e3.json`):

| checkpoint | chosen on valid | valid chosen / plain | test chosen / plain | chosen − plain (test) | ms/user chosen / plain | above-codes in 5-NN / top code in 5-NN (chance .020) |
|---|---|---|---|---|---|---|
| Arts 42 | τ 2, λ .25 | 0.1442 / 0.1435 | 0.1264 / 0.1260 | +0.0004 [−.0004, +.0011] | 10.1 / 10.1 | 0.125 / 0.130 |
| Arts 43 | τ 0.5, λ .25 | 0.1422 / 0.1419 | 0.1264 / 0.1269 | −0.0005 [−.0014, +.0004] | 10.0 / 10.1 | 0.125 / 0.136 |
| Arts 44 | τ 4, λ .25 | 0.1427 / 0.1427 | 0.1261 / 0.1260 | +0.0001 [−.0005, +.0007] | 10.1 / 10.1 | 0.141 / 0.146 |
| Instruments 42 | τ 4, λ .5 | 0.1580 / 0.1574 | 0.1280 / 0.1280 | +0.0001 [−.0013, +.0015] | 8.1 / 8.1 | 0.075 / 0.089 |

Diagnostic users (C-hit / A01-miss, with ≥ 1 code above the target f): Arts 529 / 494 / 514, Instruments 349.

Reading: **no effect** (every CI includes 0, the chosen τ moves across seeds, no cost). Codebook neighbours are over-represented
among the codes ranked above the target f (4–7× chance) but are only 8–14% of them: most of the confusions are with codes far
from the target in the shared codebook, which neighbour smoothing cannot move. **All 9 checkpoints** (A01, 3 datasets × 3 seeds;
final report 23504713): every test CI includes 0 (differences −0.0005 to +0.0005); the chosen τ ranges from 0.25 to 4.0 across
checkpoints; ms/user is unchanged. On Instruments and Games too, only 6–15% of the codes ranked above the target are among its 5
codebook neighbours. **E3 closed.**

### 22.2 E2: multiple entry points into the decoder

**Codebook organisation (answer to the step-1 question).** The MD-RQ-VAE has one codebook per level and branch
(`shared_rq` / `text_rq` / `image_rq` `.vq_layers.<l>`, 256 codes each); a residual level's codebook is shared by every parent
code (not per parent), so the same t1 / i1 code can occur under many f. How many f each t1 / i1 code actually occurs under in
the catalog is reported by step 1.

**Step 1 (no training; `macrec/r22_e2_diag.py` job 23291833, `tools/r22_e2_report.py` 23291834).** C-hit / A01-miss test users
(C merged vs A01 plain, seed 42): share hit by C's text list only / image list only / both; rank of the target's t1 and i1 under
A01's branch distributions given the target's f (decoder [start, f*, <T>] / [start, f*, <I>]), among all level codes and among
the codes occurring under f*.

Results (Arts seed 42, 616 C-hit / A01-miss users, `geo/r22_e2.json`):
- **Which C list hits them:** text only 27.8%, image only 25.5%, both 39.0%, merged list only 7.8% — not one modality.
- **Given the true f, A01's branches are right:** target t1 rank 1 for 52.9%, top 5 88.0%, top 10 95.3%; i1 53.2% / 89.3% /
  97.4% (restricting to the codes under f* changes nothing). Over all test users: t1 26.5% / 54.0% / 68.9%. The misses are
  users whose t1 / i1 A01 predicts *better* than average: the error is choosing f.
- **Codebook organisation:** 255 t1 and 255 i1 codes in use; a t1 code occurs under a median of 31 distinct f (i1: 29); 98.8% /
  100% of the codes occur under more than one f. t1 / i1 codes are shared across f, so a marginal t1 / i1 signal (step 2) can
  carry evidence across f buckets.

**Step 2 (training).** `macrec/r22_aux.py` (`AuxGroupedItemMFDT5`): at the start position (the decoder state that predicts f)
the final hidden state h0 also predicts the target's t1 and i1 marginally: logits(c) = ⟨A h0 · d_model^−0.5, e(c)⟩ with e(c) the
model's own tied, codebook-initialised code embedding (= the main head's output row) and A (d × d, no bias) initialised to the
identity, so at init the aux logits equal the main head's logits at that position restricted to the level's codes (checked).
Choice where the spec left it open: a d × d map in front of the shared tied embeddings (rather than an independent output
matrix) keeps "tied / codebook-initialised output embeddings" exactly and adds 2 × 128² parameters. Loss L = L_A01 + γ [CE(t1) +
CE(i1)] on every row of the grouped batch (all three views), training only (validation loss = plain MFD loss); γ ∈ {0.1, 0.5}
(runs E2g01 / E2g05). Inference (`macrec/r22_e2_eval.py`): score = A01 score + w [log P_aux(t1) + log P_aux(i1)], candidates
unchanged (top-50 f by P(f)), w ∈ {0, .25, .5, 1} chosen on validation; test once for the chosen w and for w = 0 (separates the
loss effect from the extra score term); f diagnostics, ms/user, CIs vs A01; Task-0 split vs A01 (rescued / lost, across vs
within f). Gate `r22_gate` 23291836 (aux targets, identity init, loss = A01 + γ aux, eval loss plain, save / reload; config diff vs
A01's dry run). Pack 23291837 (E2g01, E2g05, E1; nice 50), evals then e2eval per run, report 23291843.

Training (pack 23291837): E2g01 best / stopped epoch 68 / 78, clipped on 15.9% of steps (A01 12.2%); **E2g05 75 / 85, clipped on
100% of steps** — at γ = 0.5 the aux CE (≈ 2 × log 255 at init scale) puts every step above max_grad_norm 1.0, so E2g05 is also a
different optimisation regime (read γ through E2g01). The pack's E1 run crashed (§22.3), so its dependents were cancelled; E2
evals resubmitted: eval 23504717 / 23504719, e2eval 23504718 / 23504720, report 23504721.

Results (Arts seed 42, H200, batch 64, K_f = 50; `geo/r22_e2.json`):

| run | valid HR@10 at w = 0 / .25 / .5 / 1 | chosen w | test HR@10 / NDCG@10 | − A01 (HR@10) | f top-1 / median rank (test) | ms/user |
|---|---|---|---|---|---|---|
| A01 (reference) | 0.1435 | — | 0.1260 / 0.0920 | — | — | 10.1 |
| E2g01 (γ .1) | 0.1397 / .1377 / .1359 / .1303 | 0 | 0.1207 / 0.0885 | −0.0054 [−.0081, −.0027] | 0.119 / 27 | 10.2 |
| E2g05 (γ .5) | 0.1326 / .1317 / .1301 / .1261 | 0 | 0.1149 / 0.0848 | −0.0111 [−.0137, −.0083] | 0.114 / 29 | 10.2 |

Task-0 split vs A01 (test): E2g01 rescues 394 users and loses 513 (89% / 88% across f buckets); E2g05 373 / 619.

Reading: **E2 fails on both counts.** The aux loss hurts the base model (w = 0 is already −0.005 / −0.011 on test, CI < 0, with
f top-1 unchanged), more at the larger γ (whose steps are all clipped); the aux score term lowers validation monotonically in w,
so validation picks w = 0. A marginal t1 / i1 prediction at the f position does not add cross-bucket evidence the f term lacks.
**E2 closed.**

### 22.3 E1: deep codes, minimal probe

**Step 0 (done).** The 1+2+2 and 1+3+3 v1 sets come from **separate tokenizer runs** (`md/<D>/tok/a05_122` vs `a06_133`; tokenizer
SHA-256 prefixes on Arts 43b26cef… vs 606f1640…), with separate codebooks. On Arts the f token agrees for 48 of 9,416 items (about
chance for 256 codes) and no item has the same [f, t1, t2] prefix: the 1+3+3 prefix is **not** the 1+2+2 SID.

**Step 1.** A01 end to end on the locked 1+3+3 SIDs (`run_r22_train.sh VAR=E1`: index `md133_a06_ep500_reassign`, codebook init
from its own v1 tokenizer, levels s0 t0 t1 t2 v0 v1 v2): the item-level encoder sums all 7 codes of an item (4 in the text / image
views), the decoder branches run 3 steps each (4 decoder passes). Code change: `enc_struct` now treats third-level tokens
(`<t2_*>`, `<v2_*>`) as code tokens (own slot ids above OTHER, so the slot-embedding table and every 1+2+2 checkpoint are
unchanged; checked in the gate). Evaluated at K_f = 50 (`r21_eval.py` on the 1+3+3 index), ms/user on H200; compared with A01
1+2+2 and with the chain decoder's 1+2+2 vs 1+3+3 gap on Arts (0.1059 vs 0.1027, §5.1 of the MD-RQ-VAE report). Job: in pack
23291837, which crashed at step 0 (grouped collator not installed without aux heads, `6b9bdda`; fixed `9341b52`). Rerun: gate
23504714, pack 23504715, eval 23504716; fdump (1+3+3) 23650455; report `tools/r22_runs_report.py` 23650456.

**Result (Arts seed 42):**
- valid HR@10 0.1409 vs A01 0.1435 (−0.0025 [−0.0057, +0.0008]);
- test HR@10 / NDCG@10 0.1234 / 0.0915 vs 0.1260 / 0.0920 (HR@10 −0.0027 [−0.0057, +0.0004], NDCG@10 −0.0005);
- 25.1 ms/user vs 10.1, because of the extra decoder pass and the larger prefix sets;
- f diagnostics (in its own 1+3+3 f space): top-1 0.106 vs 0.119, median rank 31 vs 27, normalised IG 0.116 vs 0.129.

E6 split:
- repeat-f users are 16.7% (vs 19.0% in A01's f space), HR@10 0.386, C − model −0.0022;
- new-f users: HR@10 0.0706, C − model +0.0044, true-f median rank 42.

E4 split on C-hit / A01-miss users: 258 / 616 rescued. Over all users, 574 rescued and 633 lost: E1 reorders a lot of users but
nets out slightly below A01. The deeper codes do not help on Arts and cost 2.5× the time. Not chained (Arts valid below A01).

**Step 2 (not run; design note for the decision).** "Encoder 1+3+3 / decoder 1+2+2" would need, because the two sets are
unrelated codes from separate tokenizers:
- **separate embedding tables / namespaces:** both sets use the token names `<s0_k>`, `<t0_k>`, …, so one set has to be renamed
  (e.g. `<S0_k>`, `<T0_k>`, `<T2_k>`, …) and both added to the tokenizer (256 x 7 + 256 x 5 code rows); nothing can be shared;
- **codebook init for both sets** (two `load_codebooks` calls with a level-key prefix in `geo_embed`);
- **data:** a second index file to map each history item to its 1+3+3 string (encoder) while targets, the catalog and the
  decoder stay 1+2+2; the grouped views built from the 1+3+3 parts;
- **encoder slot table** for the renamed tokens; the encoder-only rows are never output targets (tied table, no head training for
  them), which is acceptable;
- **gate checks + config diff** as for E1.
Estimate: ~150–200 lines in new files (a dataset / collator variant, a tokenizer-remap helper, a geo-init extension) plus ~80 lines
of checks; one gate run and one training run. A shared-codebook alternative (1+3+3 whose prefix is the 1+2+2 SID) would need a new
tokenizer (v2), since v1 is locked.

### 22.4 E4: is the shared code f harder to predict than a single-modality level-1 code? (no training)

Question: E3 and E2 step 1 put A01's remaining errors on choosing f, while C's text or image list alone hits most of those users
with its own single-modality first code. Is f, clustered from the fused representation, a partition that is intrinsically harder
to predict from behaviour?

Setup (`macrec/r22_e4_first.py`, `sbatch/r22/r22_e4.sbatch` job 23478999 on H200, `tools/r22_e4_report.py` 23479000 ->
`geo/r22_e4.json`; seed 42, test, Arts and Instruments). Each model's first-step distribution over its own level-1 codebook under
teacher forcing: A01's log P(f) from the full view (the deployment f distribution); C (MQL4GRec) text-SID and image-SID level 1 and
TIGER A (text) / B (image) level 1 from exactly `first_token_acc.py`'s inputs (prompt 0, allowed = first token of every catalog SID).
Choices: the full-vocabulary log-softmax restricted to the level-1 codes is **renormalised over those codes** (proper distribution
per codebook); the marginal baseline q = empirical distribution of the target's level-1 code over all test users, CE_m = mean
−log q over the user set (= H(marginal) on all users); information gain IG = CE_m − NLL and IG / CE_m. User sets: C hit = C's merged
list, A01 hit = plain K_f = 50 (r21_eval), hit = rank < 10.

**1. Level-1 predictability** (all test users; IG / CE_m also on the two disagreement sets)

| dataset | partition | codes (used) | H (nats) | top-1 | top-10 | MRR | median rank | NLL | IG | IG / CE_m all | C-hit / A01-miss | A01-hit / C-miss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Arts | A01 f | 256 (256) | 5.34 | 0.119 | 0.328 | 0.191 | 27 | 4.65 | 0.69 | 0.129 | 0.255 | 0.395 |
| Arts | C text | 55 (53) | 3.64 | 0.216 | 0.676 | 0.359 | 4 | 3.08 | 0.56 | 0.155 | 0.444 | 0.334 |
| Arts | C image | 84 (84) | 4.20 | 0.153 | 0.468 | 0.255 | 11 | 3.73 | 0.48 | 0.114 | 0.314 | 0.235 |
| Arts | A text | 86 (85) | 4.09 | 0.171 | 0.534 | 0.286 | 8 | 3.87 | 0.22 | 0.053 | 0.308 | 0.255 |
| Arts | B image | 144 (144) | 4.79 | 0.101 | 0.335 | 0.182 | 23 | 4.53 | 0.25 | 0.053 | 0.230 | 0.201 |
| Instruments | A01 f | 256 (255) | 5.24 | 0.105 | 0.262 | 0.162 | 36 | 4.73 | 0.50 | 0.096 | 0.145 | 0.248 |
| Instruments | C text | 58 (57) | 3.67 | 0.169 | 0.570 | 0.293 | 7 | 3.32 | 0.36 | 0.097 | 0.262 | 0.138 |
| Instruments | C image | 97 (97) | 4.27 | 0.148 | 0.418 | 0.237 | 14 | 3.84 | 0.43 | 0.101 | 0.240 | 0.156 |
| Instruments | A text | 84 (83) | 4.02 | 0.143 | 0.475 | 0.250 | 11 | 3.84 | 0.18 | 0.044 | 0.157 | 0.137 |
| Instruments | B image | 104 (104) | 4.32 | 0.124 | 0.388 | 0.211 | 16 | 4.13 | 0.19 | 0.044 | 0.160 | 0.109 |

Disagreement sets: Arts 616 C-hit / A01-miss and 601 A01-hit / C-miss users; Instruments 392 / 355. On C-hit / A01-miss users the
true level-1 code's top-10 rate is A01 f 0.500 vs C text 0.946 (Arts), 0.327 vs 0.849 (Instruments).

**2. HR@10 by the true level-1 code's rank** (share of users / HR@10 in the bucket / contribution to HR@10)

| dataset | model (own list) | HR@10 | rank 1 | 2–5 | 6–20 | > 20 |
|---|---|---|---|---|---|---|
| Arts | A01 | 0.1260 | .119 / .630 / .0750 | .123 / .219 / .0270 | .197 / .104 / .0204 | .561 / .006 / .0036 |
| Arts | C text list | 0.1189 | .216 / .392 / .0849 | .298 / .087 / .0259 | .319 / .025 / .0081 | .167 / 0 / 0 |
| Arts | C image list | 0.1235 | .153 / .476 / .0728 | .183 / .159 / .0290 | .306 / .071 / .0218 | .359 / 0 / 0 |
| Arts | C merged (min of the two ranks) | 0.1267 | .283 / .346 / .0977 | .316 / .077 / .0244 | .296 / .016 / .0046 | .105 / 0 / 0 |
| Arts | TIGER A | 0.0931 | .171 / .386 / .0661 | .222 / .096 / .0213 | .289 / .020 / .0057 | .318 / 0 / 0 |
| Arts | TIGER B | 0.0949 | .101 / .514 / .0520 | .135 / .194 / .0263 | .231 / .072 / .0166 | .533 / 0 / 0 |
| Instruments | A01 | 0.1280 | .105 / .752 / .0794 | .083 / .224 / .0187 | .186 / .124 / .0230 | .626 / .011 / .0069 |
| Instruments | C text list | 0.1271 | .169 / .492 / .0832 | .231 / .116 / .0269 | .364 / .047 / .0169 | .236 / 0 / 0 |
| Instruments | C image list | 0.1271 | .148 / .552 / .0815 | .148 / .146 / .0216 | .294 / .082 / .0240 | .411 / 0 / 0 |
| Instruments | C merged | 0.1301 | .227 / .412 / .0932 | .273 / .100 / .0273 | .351 / .027 / .0096 | .149 / 0 / 0 |
| Instruments | TIGER A | 0.1131 | .143 / .496 / .0708 | .197 / .143 / .0282 | .301 / .047 / .0141 | .360 / 0 / 0 |
| Instruments | TIGER B | 0.1120 | .124 / .587 / .0730 | .147 / .136 / .0200 | .278 / .068 / .0189 | .451 / 0 / 0 |

**3. Partition relations to f** (catalog items; test targets in brackets)

| dataset | partition | NMI | ARI | other codes per f bucket (median) | f codes per other bucket (median) | C-hit / A01-miss: f codes the target's bucket spans / its items in the target f | f codes above the target containing bucket items (vs chance) / top-1 f does |
|---|---|---|---|---|---|---|---|
| Arts | C text | 0.43 (0.48) | 0.07 (0.12) | 10 | 51 | 50 / 3.7% | 55% (23%) / 63% |
| Arts | C image | 0.44 (0.49) | 0.08 (0.13) | 14 | 48 | 50 / 4.2% | 40% (19%) / 46% |
| Arts | A text | 0.48 (0.52) | 0.09 (0.15) | 11 | 37 | 37 / 5.1% | 48% (17%) / 57% |
| Arts | B image | 0.49 (0.55) | 0.11 (0.20) | 16 | 31 | 31 / 6.4% | 32% (12%) / 39% |
| Instruments | C text | 0.45 (0.51) | 0.07 (0.15) | 9 | 44 | 46 / 3.5% | 41% (19%) / 46% |
| Instruments | C image | 0.48 (0.56) | 0.09 (0.19) | 12 | 33 | 33 / 5.9% | 29% (12%) / 35% |
| Instruments | A text | 0.48 (0.55) | 0.08 (0.16) | 10 | 32 | 33 / 4.9% | 33% (16%) / 39% |
| Instruments | B image | 0.48 (0.56) | 0.09 (0.19) | 12 | 34 | 34 / 6.0% | 28% (12%) / 35% |

**Interpretation.**
- **f is not intrinsically less predictable.** Normalised information gain over all users is the same as C's level-1 codes (Arts
  0.129 vs C text 0.155 / image 0.114; Instruments 0.096 vs 0.097 / 0.101), and the absolute gain is the largest (0.69 / 0.50
  nats). What differs is granularity: f has 256 codes vs C's 55–97, so the same normalised gain leaves the true f at median rank
  27–36 instead of 4–14.
- **f is worth more when right and costs more when missed.** With f at rank 1, A01 hits 63–75% vs 39–55% for C's lists; but 56–63%
  of users have f beyond rank 20 and get almost nothing (≤ 0.007 of HR@10), while C's coarse code is beyond rank 20 for only
  17–41% (merged: 10–15%), and C's lists still collect hits at ranks 2–20.
- **C's edge comes from its training, not its partition.** TIGER A / B, single-modality partitions of similar size, have half the
  normalised gain of C and of f (0.044–0.053) and trail both in HR@10. The partition type alone does not make level 1 predictable;
  C's multi-task recipe does, and on our own fused partition A01's training reaches the same normalised gain.
- **f cuts across the coarse partitions and the confusions stay in the right coarse region.** NMI 0.43–0.49 with every other
  partition (ARI ≤ 0.11): an f bucket mixes about 10 C-text codes and a C-text code is spread over about 50 f codes. On C-hit /
  A01-miss users the target's C-text bucket spans a median of 50 f codes, with only 3.7% of its items in the target's f. The f codes
  A01 ranks above the target contain items of that bucket 2.4× more often than chance (55% vs 23% Arts; 41% vs 19% Instruments),
  and the top-1 f does for 63% / 46%. A01 finds the right text region but picks the wrong fine f inside it, and those f codes are
  far apart in the shared codebook (E3).
- **Implication:** the fixable part is the cost of a fine, cross-cutting first code, not its predictability. A coarse-to-fine
  first step (a coarse region chosen first, f within it), or fusing a coarse text / image region score into the f term, targets
  this error; codebook-neighbour smoothing (E3) does not.

### 22.5 E5: coarse-region mass on top of the f term (inference only)

Motivation: E4 — A01's wrong f codes mostly lie in the target's coarse region but are not codebook neighbours. Score
(`macrec/r22_e5_eval.py`): candidates = every item under the top-K_f f codes (unchanged); s = A01's score; p = softmax(s) over the
user's candidates; P(r) = Σ p over the candidates in region r; s' = s + β log P(r(item)). Valid grid β ∈ {0, .25, .5, 1, 2} × K_f ∈
{50, 100} (exact ranks: every item under every f scored once), chosen per partition by valid HR@10 (tie NDCG@10); β = 0, K_f = 50 =
plain A01 (sanity: equals its r21_eval valid ranks). Test once per chosen config; ms/user = one timed deployment pass at the chosen
K_f + the region step (H200, batch 64).

Partitions (`macrec/r22_e5_regions.py`, fitted on catalog items and training histories only; k-means = sklearn, n_init 10, seed 0):
- **oracle** (diagnostic only): C's text-SID / image-SID level-1 code (`oracle_ctext`, `oracle_cimage`);
- **(a) `mdlat_G{32,64,128}`:** k-means on the MD-RQ-VAE pre-quantization fused latent z_f (locked v1 1+2+2 tokenizer, same input prep);
- **(b) `behav_G{32,64}`:** groups of the 256 f codes: f → next-f counts over consecutive pairs inside each user's items[:-2] (the
  training part of the leave-one-out split), + 0.01 per cell, row-normalised, square root (Hellinger) so k-means on rows compares
  distributions; region = group of the item's f. (Choice: k-means on Hellinger rows rather than spectral clustering — no affinity
  parameter to tune);
- **(c) `femb_G{32,64}`:** k-means on the checkpoint's own trained f input-embedding rows (baked codebook projection + offset), per
  checkpoint;
- **(d) `rawtext_G{32,64}` — uses raw features:** k-means on the item text features the tokenizer consumes.
Each partition's NMI vs C-text and C-image level 1 (catalog items) is reported with its result.

Checkpoints: A01 Arts 42 / 43 / 44, Instruments 42; Instruments 43 / 44 and Games 42 / 43 / 44 when Part 1 delivers them. Report
`tools/r22_e5_report.py` -> `geo/r22_e5.json` (paired CIs vs plain A01; split on C-hit / A01-miss users for the best oracle and the
best own partition: rescued / lost, items above the target split into same f / other f in the target's region / other region).

Jobs: regions 23507053 (Arts, Instruments) / 23507059 (Games), evals 23507054–57, report 23507058 (`geo/r22_e5.json`); Part-1
checkpoints 23507060–65, final report 23507069 (done). **All 9 A01 checkpoints:**
- For every partition (both oracles, MD latent, behavioural, f embedding, raw text), the mean valid gain is ≤ +0.0004 and the
  mean test gain is between −0.0003 and +0.0002.
- No test CI excludes 0 on any checkpoint.
- Where β > 0 is chosen, the gain comes with K_f = 100 (the larger candidate set), not from the region term.

The conclusion is unchanged: **E5 closed.** Sanity (β = 0, K_f = 50 = A01's r21_eval valid ranks) 1.0000 on all four.

Partitions on Arts (catalog items; Instruments similar): NMI vs C-text / C-image / f — mdlat 32/64/128: .38/.35/.52, .41/.39/.62,
.43/.42/.72; behav 32/64: .28/.24/.68, .31/.26/.74 (very unbalanced: median region 115 / 27 items, largest 1,073 / 1,373); rawtext
32/64: .66/.27/.41, .67/.31/.47; femb 32/64: ≈ .29–.35 / .27–.33.

**Validation HR@10 by β** (K_f = 100; β = 0 at K_f = 50 in brackets):

| checkpoint | partition | β = 0 | .25 | .5 | 1 | 2 |
|---|---|---|---|---|---|---|
| Arts 42 | oracle C-text | 0.1437 (0.1435) | 0.1440 | 0.1422 | 0.1384 | 0.1342 |
| Arts 42 | rawtext G64 | 0.1437 | 0.1445 | 0.1431 | 0.1401 | 0.1345 |
| Arts 42 | mdlat G64 | 0.1437 | 0.1434 | 0.1424 | 0.1383 | 0.1311 |
| Instruments 42 | oracle C-text | 0.1576 (0.1574) | 0.1561 | 0.1532 | 0.1475 | 0.1393 |
| Instruments 42 | rawtext G64 | 0.1576 | 0.1552 | 0.1531 | 0.1473 | 0.1393 |
| Instruments 42 | mdlat G64 | 0.1576 | 0.1549 | 0.1518 | 0.1464 | 0.1363 |

**Test** (chosen per partition on validation; CIs vs plain A01): most partitions choose β = 0 (then = plain at the chosen K_f,
difference ≤ 0.0001). β > 0 was chosen only for: Arts 42 oracle C-text (β .25, K 100) −0.0013 [−.0026, +.0000] and rawtext G64 (β
.25, K 100) −0.0013 [−.0027, +.0000]; Arts 43 rawtext G64 −0.0011 [−.0025, +.0002]; Arts 44 rawtext G64 −0.0005 [−.0018, +.0008];
Instruments 42 behav G64 −0.0004 [−.0020, +.0012]. Mean over the four checkpoints: best valid gain +0.0004 (rawtext G64), test
−0.0007; the oracle +0.0002 / −0.0003. ms/user 10.1 (K_f 50) / 19.2 (K_f 100) on Arts, 8.1 / 15.1 on Instruments; the region step
itself costs < 0.1 ms.

Split (C-hit / A01-miss users, best oracle = C-text, best own = rawtext G64): on Arts 42, oracle 28 of 616 rescued (all users: 94
rescued / 123 lost), rawtext 41 of 616 (101 / 130); median target rank unchanged (22.5 → 23). Caveat: where the chosen K_f is 100
the "items above" counts mix the region term with the larger candidate set (the +6–9 items "from other regions" are K_f = 100
candidates), so they do not isolate the region term.

**Interpretation.**
- **The oracle does not help**, so the principle fails as formulated: validation HR@10 falls monotonically with β for every
  partition, including C's own level-1 codes (Arts at most +0.0005 at β = .25; Instruments drops from β = .25). No own partition
  beats the oracle except within noise (rawtext G64, the partition closest to C-text, NMI .67, is the best own one); NMI with C
  and G do not track a gain because there is none.
- **Why:** β log P(r) is constant within a region, so it cannot reorder the target against competitors in the same region —
  and E4 showed most competitors are there (the f codes above the target contain the target's C-text bucket 2.4× chance). The
  term can only push down other regions, and it pushes the target down whenever its region has less model mass than the
  competitors' region. Region mass computed from A01's own scores also adds no new information; it re-weights A01's beliefs.
- **Consequence:** fixing "right region, wrong fine code" needs a signal that discriminates **within** a region (between f codes
  that share a coarse region), not a region-level prior. E5 closes the inference-only region line; Part-1 checkpoints still run
  for completeness (23507060–65).

### 22.6 E6: are the within-region competitors the user's own history f codes? (no training)

Setup: A01's full-view log P(f) per test user (`r22_run.sbatch STEP=fdump` = `macrec/r22_e4_first.py --kind mfd` ->
`geo/r22/<D>/fdump_r21_A01_s<S>.pt`), analysed by `tools/r22_e6_report.py` -> `geo/r22_e6.json`. Checkpoints: A01 Arts 42 / 43 / 44,
Instruments 42; Instruments 43 / 44 and Games 42 / 43 / 44 when Part 1 delivers them. Test history = items[:-1], last 20, recency 1 =
most recent. Competitors = f codes A01 ranks strictly above the target f. Choices where the spec left room: the chance baseline is
analytic — the share expected if the competitors were drawn from q (the f marginal of training interactions, items[:-2]) excluding
the target f, Σ_{f ∈ H, f ≠ f*} q(f) / (1 − q(f*)); "in the target's region" = the E4 definition (the f code contains ≥ 1 item of
the target's C-text level-1 bucket); C hit = C's merged list of the same seed. User sets: all, C-hit / A01-miss, A01-hit / C-miss.

Results (fdumps 23594194–99 on H200, report 23594200; Part-1 checkpoints 23594201–05, final report 23594206 → all 9 A01 checkpoints).

**All 9 checkpoints (final report):**

| checkpoint | repeat-f share | C − A01 (repeat) | C − A01 (new-f) | new-f true-f median rank | competitors from history: all / C-hit A01-miss (chance) |
|---|---|---|---|---|---|
| Arts 42 / 43 / 44 | 0.190 | −0.0076 / −0.0045 / −0.0121 | +0.0026 / +0.0012 / +0.0014 | 40 / 41 / 39 | 0.16 / 0.26 (0.03) |
| Games 42 / 43 / 44 | 0.170 | −0.0156 / −0.0138 / −0.0109 | +0.0062 / +0.0025 / +0.0040 | 27 / 28 / 28 | 0.20 / 0.29 (0.035) |
| Instruments 42 / 43 / 44 | 0.127 | −0.0051 / −0.0051 / −0.0078 | +0.0032 / +0.0054 / +0.0046 | 44 / 43 / 43 | 0.12 / 0.15–0.17 (0.045) |

The pattern holds on every checkpoint: A01 beats C on repeat-f users and loses on new-f users. On Games the repeat-f advantage
is largest (−0.011 to −0.016). The new text below covers the first four checkpoints.

**1. Competitors from history** (mean over users with ≥ 1 competitor; chance in the last column)

| checkpoint | user set | users | any | last 1 | last 3 | last 5 | chance | history f ranked above target |
|---|---|---|---|---|---|---|---|---|
| Arts 42 | all | 22,171 | 0.162 | 0.039 | 0.100 | 0.135 | 0.031 | 0.567 |
| Arts 42 | C-hit / A01-miss | 616 | 0.256 | 0.073 | 0.165 | 0.217 | 0.029 | 0.448 |
| Arts 42 | A01-hit / C-miss | 601 | 0.310 | 0.068 | 0.197 | 0.268 | 0.030 | 0.230 |
| Arts 43 | C-hit / A01-miss | 589 | 0.267 | 0.080 | 0.187 | 0.235 | 0.030 | 0.443 |
| Arts 44 | C-hit / A01-miss | 589 | 0.259 | 0.075 | 0.168 | 0.220 | 0.029 | 0.451 |
| Instruments 42 | all | 17,112 | 0.122 | 0.026 | 0.068 | 0.096 | 0.045 | 0.558 |
| Instruments 42 | C-hit / A01-miss | 392 | 0.154 | 0.038 | 0.097 | 0.129 | 0.045 | 0.450 |
| Instruments 42 | A01-hit / C-miss | 355 | 0.236 | 0.062 | 0.158 | 0.200 | 0.043 | 0.257 |

(Arts 43 / 44 "all" rows equal Arts 42 within ±0.003.)

**2. Target f in history** (all users; C-hit / A01-miss in brackets)

| checkpoint | target f in history | most recent at position 1 / 2–3 / 4–5 | A01 f rank in history: median / top-1 / top-10 | not in history |
|---|---|---|---|---|
| Arts 42 | 0.190 (0.310) | .44 / .31 / .14 | 1 / 0.465 / 0.809 (1 / 0.330 / 0.791) | 40 / 0.038 / 0.216 (15 / 0.056 / 0.369) |
| Arts 43 | 0.190 (0.317) | .44 / .31 / .14 | 1 / 0.475 / 0.806 (1 / 0.412 / 0.786) | 41 / 0.035 / 0.214 |
| Arts 44 | 0.190 (0.309) | .44 / .31 / .14 | 1 / 0.479 / 0.813 (1 / 0.313 / 0.824) | 39 / 0.037 / 0.214 |
| Instruments 42 | 0.127 (0.158) | .34 / .35 / .17 | 1 / 0.437 / 0.689 (2 / 0.403 / 0.694) | 44 / 0.057 / 0.200 |

**3. Repeat vs new f** (test HR@10; gap = C − A01; contribution = share × gap)

| checkpoint | repeat: share / A01 / C / gap | new f: share / A01 / C / gap | contribution repeat / new | overall gap |
|---|---|---|---|---|
| Arts 42 | 0.190 / 0.377 / 0.369 / −0.0076 | 0.810 / 0.0673 / 0.0699 / +0.0026 | −0.0014 / +0.0021 | +0.0007 |
| Arts 43 | 0.190 / 0.378 / 0.373 / −0.0045 | 0.810 / 0.0682 / 0.0694 / +0.0012 | −0.0009 / +0.0009 | +0.0001 |
| Arts 44 | 0.190 / 0.377 / 0.365 / −0.0121 | 0.810 / 0.0673 / 0.0687 / +0.0014 | −0.0023 / +0.0012 | −0.0011 |
| Instruments 42 | 0.127 / 0.377 / 0.372 / −0.0051 | 0.873 / 0.0917 / 0.0949 / +0.0032 | −0.0006 / +0.0028 | +0.0022 |

**4. Region link** (share of competitors that are history f codes, in-region vs out-of-region): all users Arts 0.16 vs 0.12,
Instruments 0.12 vs 0.10; C-hit / A01-miss Arts 0.27–0.28 vs 0.16–0.17, Instruments 0.17 vs 0.12.

**Interpretation.**
- **Not under-use:** when the target f is in the history (13–19% of users), A01 ranks it at median 1 (top-10 69–81%) and **beats C**
  on these repeat users on every checkpoint (gap −0.005 to −0.012).
- **The whole A01–C gap is on "new f" users** (81–87% of users; C ahead by +0.001 to +0.003 on every checkpoint), and there the target
  f sits at median rank ~40.
- **Partial over-repeat:** history f codes are 5× over-represented among competitors over all users (Arts 0.16 vs chance 0.03) and
  ~9× on C-hit / A01-miss users (0.26 vs 0.03), concentrated on the most recent items (last 5: 0.22), and more so inside the target's
  region (0.27 vs 0.16 outside). On these users A01 ranks 45% of the user's non-target history f codes above the target f. But ~74%
  of the competitors are not history f codes at all, so over-repeat explains a minority of the within-region competitors.
- **Verdict: mostly "neither", with an over-repeat component.** A01 is good at repeats, loses on transitions to a new f, and part of
  that loss is pulling recent history f codes (often from the target's region) above the new target f. The rest of the competitors
  are other unseen f codes in the region — the E4 / E5 picture.

### 22.7 E7: structured item vector that keeps f separable (training)

`macrec/r22_e7.py` (`E7GroupedItemMFDT5` = A01's GroupedItemMFDT5 + this encoder input): A01's item vector s_j (sum of the code
embeddings present in the view) gets a zero-initialised linear term:
- **E7-a:** e_j = s_j + W [E(f); E(t1) + E(t2); E(i1) + E(i2)] + r_j, W = Linear(3d → d, no bias);
- **E7-b:** e_j = s_j + W_f E(f) + r_j, W_f = Linear(d → d, no bias).
Absent parts in the text / image views are zero vectors (no view marker). Choice: no bias, so W = 0 is exactly A01 and every
added parameter is a map of the parts (a bias would be a constant item offset, a different change). Everything else is A01's
exact config (`run_r22_train.sh VAR=E7a|E7b`: grouped 341 pairs × 3 rows, accumulation 1, β = 0.1, same schedule and early
stopping); added parameters 3 × 128² = 49,152 (a) / 16,384 (b).

Gate (`sbatch/r22/r22_e7_gate.sbatch`): `macrec/r22_e7_check.py` on A01 seed 42 — (1) step 0 equals A01: logits, encoder output
and grouped training loss with W = 0; (2) W receives gradient; (3) view parts (full view: f, text, image parts non-zero for every
item; text view: image part zero; image view: text part zero; parts sum = A01's item sum); (4) save / reload with W ≠ 0 rebuilds
E7GroupedItemMFDT5 (`mfd_eval.load_mfd_model`) with identical logits. Dry runs + config diff vs A01 (`tools/r22_config_diff.py`:
only model_class, n_params, model_config.r22_e7 may differ). **New rule: 5 real training steps** of the exact command
(`finetune_r21.py --smoke_steps 5`, `run_r22_train.sh SMOKE=1` -> `geo/gate/r22_smoke/<D>/r22_<VAR>/smoke.json`: per-step loss and
gradient norm finite, E7 weight moved off zero); also run for E1 (whose pack was submitted before the rule). The training script
refuses an E7 run unless both the check file and its smoke file pass.

Evaluation: `r21_eval.py` plain K_f = 50 (valid / test HR@1/5/10, NDCG@5/10, f diagnostics, ms/user; H200, batch 64), fdump for the
E4 information gain; `tools/r22_e7_report.py` -> `geo/r22_e7.json`: paired CIs vs A01 seed 42 on valid and test, and for the better
run the within-region split on C-hit / A01-miss users (rescued / lost; same-region competitors above the target f, A01 vs E7).
Stage (`sbatch/r22/r22_e7_stage.sbatch`, CPU): every variant with Arts seed-42 valid HR@10 above A01's (0.1435) is chained on Arts
seeds 43 / 44 (pack, eval, fdump, report). GPU order: Part-1 A01 pack, then E1, then E7 (the E7 pack starts only after both have
started).

**Result (Arts seed 42; `tools/r22_runs_report.py`, report 23650456):**

| | valid HR@10 (vs A01 0.1435) | test HR@10 / NDCG@10 (A01 0.1260 / 0.0920) | test HR@10 − A01 | ms/user |
|---|---|---|---|---|
| E7a | 0.1428 (−0.0007 [−0.0033, +0.0020]) | 0.1248 / 0.0911 | −0.0013 [−0.0038, +0.0014] | 10.1 |
| E7b | 0.1415 (−0.0020 [−0.0046, +0.0005]) | 0.1219 / 0.0897 | −0.0041 [−0.0067, −0.0014] | 10.2 |

f diagnostics are unchanged from A01 (top-1 0.120 / 0.119 vs 0.119; median rank 27; normalised IG 0.129 for all three).

E6 split:

| | repeat-f HR@10 | C − model (repeat) | new-f HR@10 | C − model (new-f) | new-f true-f median rank |
|---|---|---|---|---|---|
| A01 | 0.3769 | −0.0076 | 0.0673 | +0.0026 | 40 |
| E7a | 0.3750 | −0.0057 | 0.0662 | +0.0037 | 40 |
| E7b | 0.3727 | −0.0033 | 0.0632 | +0.0067 | 40 |

Competitors from history: 0.164 / 0.163 vs 0.162.

E4 split on C-hit / A01-miss users (616): E7a rescues 165 and E7b 154. Over all users, E7a rescues 410 and loses 438; E7b
rescues 386 and loses 477. Same-region competitors: median 5 for A01 and E7a/E7b.

**Interpretation:**
- Neither variant moves the new-f users. Their HR@10 drops slightly, and the true f's median rank stays at 40.
- f prediction is unchanged. Both variants cost a little on repeat users.
- Keeping f separable in the item vector gives the encoder nothing it did not already have from the summed vector. The f map
  alone (E7b) hurts on test.
- The stage (23594214) found no variant above A01 on validation, so nothing was chained. **E7 closed.**


### 22.8 E8: f embedding composed from its children (training)

Why (from E6): A01 already beats C on repeat-f users; the whole gap is on users moving to a new f, where the true f sits at a
median rank of about 40. E8 gives each f a representation built from its children in the MD SID tree. The t1 / i1 codebooks are
shared across f (each t1 code appears under about 30 f codes), so related f codes get related embeddings even when they are far
apart in the f codebook.

`macrec/r22_e8.py` (`E8GroupedItemMFDT5` = A01 + `E8Embedding`):
- For every f, c(f) = the mean over the catalog items under f of [E(t1) + E(t2) + E(i1) + E(i2)] (**E8-a**) or [E(t1) + E(i1)]
  (**E8-b**).
- E'(f) = E(f) + W c(f), with W = Linear(d → d, no bias) initialised to zero.
- c(f) is recomputed from the current embedding table on every forward pass, and gradients reach the child embeddings too.
- The tree comes from the locked v1 1+2+2 index of all catalog items; no interaction data is used.

E'(f) replaces E(f) in the whole tied table. That covers the encoder's item-vector sum and the tied output layer (the f logits;
the f rows of every softmax), as specified. It also covers the decoder's input f token. Choice: the spec names the first two;
the decoder input is the only other use of E(f), and switching it keeps one table everywhere. At W = 0 this is identical.

Implementation choice: E8Embedding wraps the training-time GeoEmbedding and exposes `full_weight()`. The geometry bake
(`finetune_geo.bake_and_save`) therefore folds E'(f), with the final W and c, into the plain table. The saved checkpoint has
A01's layout (`config.r22_e8` records the variant), and every evaluation tool loads it unchanged. This is exact, because c(f)
depends only on the table, which is frozen after training. The final ‖W‖ is logged in `train_stats.json` (`r21.e8`). Added
parameters: 128² = 16,384.

### 22.9 E9: mixture of softmaxes at the f step (training)

`macrec/r22_e9.py` (`E9GroupedItemMFDT5` = A01 + `MoSHead` as the tied output head) works at decoder position 0, the position
whose output is P(f) in training and in every inference path. With the final decoder state h (after T5's tied-head scaling):
- h_k = W_k h for k = 1..K;
- logits_k = h_k Eᵀ, using the tied table;
- π = softmax(W_π h);
- P = Σ_k π_k softmax(logits_k), over the full vocabulary, as A01's f softmax.

Init: W_k = I + N(0, 0.01²) and W_π = 0, so π starts uniform. The position-0 logits are replaced by log P, so the rest is
unchanged:
- the f CE is −log P(true f);
- A01's teacher KL reads `logits[:, 0, 0, f codes]`, so student and teacher are the mixture renormalised over f, as in A01, and
  the teacher is the mean over views of the mixture P(f);
- inference (`mfd_eval.score_batch` pass 1, `mfd_mv_infer.f_logprobs`) reads the full-vocabulary log-softmax at [start], which is
  log P.

In `last_logprobs` (inference reads only the last position), the mixture at position 0 is skipped for decoder inputs longer
than one token, because it would be discarded. W and W_π are saved with the model (`config.r22_e9` = K), and
`mfd_eval.load_mfd_model` rebuilds the class. Runs: K = 2 and K = 4 (added parameters K·128² + 128·K).

### 22.8 / 22.9 gate, runs and reporting

**Gate** (`sbatch/r22/r22_e89_gate.sbatch`) runs `macrec/r22_e89_check.py` on A01 seed 42.
- **E8, for a and b:**
  1. Step 0 equals A01: logits and the grouped training loss with W = 0.
  2. W receives a gradient.
  3. c(f) is finite. Bucket sizes are reported: catalog items per f, and f tokens without items, which get c = 0.
  4. Geometry is installed for real. Then:
     - 4a: a safetensors checkpoint reload (as `Trainer._load_best_model`) gives identical logits;
     - 4: the bake folds E'(f) with identical logits, and `load_mfd_model` reloads the baked model with identical logits.
- **E9, for K = 2 and 4:**
  1. The initial loss is close to A01's (|Δ| / loss < 0.02). Reported: Δloss, the maximum |Δ log P(f)|, and an unchanged check
     on the other positions.
  2. W_π and every W_k receive gradients.
  3. Inference P(f) from `last_logprobs` at [start] equals the training forward's position-0 log P, and a later position read
     through `last_logprobs` equals the training forward.
  4. Checks 4a and 4 as for E8.

The gate also does dry runs plus a config diff against A01: only model_class, n_params and model_config.r22_e8 / r22_e9 may
differ. Each of E8a, E8b, E9k2 and E9k4 then runs 5 real optimizer steps (`smoke.json`: losses and gradient norms finite, ‖W‖ > 0
for E8, ‖W_π‖ > 0 for E9). `run_r22_train.sh` refuses an E8 or E9 run unless the check file and its smoke file pass.

**Runs:** Arts seed 42, A01's exact config otherwise (`run_r22_train.sh VAR=E8a|E8b|E9k2|E9k4`). One pack runs after the
already-queued jobs (Part-1 evals, E1 eval, E7 pack and evals).

**Common reporting** (`tools/r22_runs_report.py` → `geo/r22_runs.json`) applies to every E1 / E7 / E8 / E9 run:
- valid and test HR@1/5/10 and NDCG@5/10, with paired CIs against A01 of the same seed, and ms/user;
- f diagnostics: top-1, median rank of the true f, and E4 information gain;
- the **E6 split**: for repeat-f and new-f users, the share of users, the model's and C's HR@10, C − model, and the median rank
  of the true f; also the share of competitors that are history f codes;
- the **E4 within-region split**: among C-hit / A01-miss users, how many are rescued; over all users, rescued vs lost; and the
  same-region competitors, A01 vs the model.

E1 is analysed in its own 1+3+3 f space. Its f codes are not comparable to A01's, but its competitor counts are.

**Stage** (`sbatch/r22/r22_e89_stage.sbatch`, CPU): every E8 / E9 variant whose Arts seed-42 valid HR@10 beats A01's (0.1435) is
chained on Arts seeds 43 / 44. Not on Instruments. Only E9k4 qualified. Follow-up rule (user, 2026-11-22): if E9k4 also beats A01 on
validation on BOTH Arts seeds 43 and 44, run Instruments and Games seed 42 before anything else; no promotion on Arts alone
(`sbatch/r22/r22_e9x_stage.sbatch`, decision in `geo/r22_e9x_stage.json`). It did (+0.0026 / +0.0020), so Instruments / Games seed
42 ran (gates incl. the round-22 gate, which those datasets lacked: the first pack 24090105 stopped at start on the missing
`r22_check.json`; resubmitted 24146568).

### 22.8 / 22.9 results (done 2026-11-23)

Plain K_f = 50, test unless noted; paired 95% CIs vs A01 of the same seed (`geo/r22_runs.json`, `logs/mmgen_r21_tool_*.out`).

| run | valid HR@10 (A01) | test HR@10 / NDCG@10 | test HR@10 − A01 | test NDCG@10 − A01 | ms/user |
|---|---|---|---|---|---|
| Arts E8a s42 | 0.1428 (0.1435) | 0.1235 / 0.0912 | −0.0025 [−0.0051, +0.0002] | −0.0008 [−0.0022, +0.0008] | 10.0 |
| Arts E8b s42 | 0.1411 (0.1435) | 0.1221 / 0.0908 | −0.0040 [−0.0067, −0.0014] | −0.0012 [−0.0027, +0.0002] | 10.2 |
| Arts E9k2 s42 | 0.1428 (0.1435) | 0.1267 / 0.0934 | +0.0007 [−0.0019, +0.0033] | +0.0013 [−0.0000, +0.0028] | 10.1 |
| **Arts E9k4 s42** | **0.1460** (0.1435) | 0.1260 / 0.0920 | +0.0000 [−0.0028, +0.0028] | −0.0000 [−0.0016, +0.0014] | 10.0 |
| **Arts E9k4 s43** | **0.1444** (0.1419) | 0.1269 / 0.0930 | +0.0000 [−0.0028, +0.0027] | +0.0003 [−0.0012, +0.0017] | 10.3 |
| **Arts E9k4 s44** | **0.1447** (0.1427) | 0.1267 / 0.0930 | +0.0007 [−0.0020, +0.0035] | +0.0007 [−0.0007, +0.0022] | 10.2 |
| **Instruments E9k4 s42** | **0.1609** (0.1574; +0.0035 [+0.0006, +0.0064]) | 0.1293 / 0.1006 | +0.0013 [−0.0015, +0.0043] | +0.0011 [−0.0003, +0.0026] | 8.1 |
| **Games E9k4 s42** | 0.1138 (0.1143) | 0.0991 / 0.0528 | +0.0000 [−0.0020, +0.0021] | +0.0006 [−0.0004, +0.0017] | 10.3 |

Arts 3-seed means: E9k4 valid 0.1450 vs A01 0.1427 (+0.0024, + on every seed); test 0.1265 vs A01 0.1263 (+0.0002).

**Pooled seed 42 over Arts + Instruments + Games** (the §22.10.4 selection rule; 81,542 users, stratified paired bootstrap;
`tools/r22_e9_pooled.py` → `geo/r22_e9k4_pooled.json`):

| split | E9k4 | P1a | A01 | C | E9k4 − P1a | E9k4 − A01 | E9k4 − C |
|---|---|---|---|---|---|---|---|
| valid HR@10 | 0.1324 | 0.1298 | 0.1313 | 0.1329 | **+0.0026 [+0.0009, +0.0042]** | +0.0011 [−0.0003, +0.0026] | −0.0005 [−0.0023, +0.0013] |
| valid NDCG@10 | 0.0853 | 0.0842 | 0.0849 | 0.0853 | +0.0011 [+0.0003, +0.0020] | +0.0004 [−0.0003, +0.0012] | +0.0000 [−0.0009, +0.0011] |
| test HR@10 | 0.1127 | 0.1128 | 0.1125 | 0.1144 | −0.0000 [−0.0016, +0.0016] | +0.0003 [−0.0011, +0.0017] | −0.0017 [−0.0034, +0.0000] |
| test NDCG@10 | 0.0735 | 0.0733 | 0.0729 | 0.0735 | +0.0001 [−0.0007, +0.0010] | +0.0006 [−0.0002, +0.0013] | −0.0000 [−0.0010, +0.0009] |

**E6 split** (test, C − model HR@10 on repeat-f / new-f users; median rank of the true f on new-f users; A01 in brackets):

| run | repeat-f (share) | new-f | true-f median rank, new-f |
|---|---|---|---|
| Arts E8a s42 | −0.0114 (0.19) [−0.0076] | +0.0066 [+0.0026] | 41 [40] |
| Arts E8b s42 | +0.0021 [−0.0076] | +0.0052 [+0.0026] | 41 [40] |
| Arts E9k2 s42 | −0.0140 [−0.0076] | +0.0032 [+0.0026] | 40 [40] |
| Arts E9k4 s42 / s43 / s44 | −0.0048 / −0.0024 / −0.0114 [−0.0076 / −0.0045 / −0.0121] | +0.0019 / +0.0007 / +0.0004 [+0.0026 / +0.0012 / +0.0014] | 41 / 40 / 41 [40 / 41 / 39] |
| Instruments E9k4 s42 | −0.0055 (0.13) [−0.0051] | +0.0017 [+0.0032] | 43 [44] |
| Games E9k4 s42 | −0.0124 (0.17) [−0.0156] | +0.0056 [+0.0062] | 27 [27] |

**Reading.**
- E8 (f embedding composed from its children) does not help: both variants are below A01 on validation and test (E8b CI < 0 on
  test). On the new-f users it was built for, the gap to C grows (+0.0066 / +0.0052 vs A01's +0.0026) and the true f's rank does
  not move. Closed.
- E9 (mixture of softmaxes at the f step): K = 2 is neutral. **K = 4 is the only round-22 change that raises validation
  consistently**: on all three Arts seeds (+0.0020 to +0.0026), on Instruments (+0.0035, CI > 0), and pooled (+0.0011 vs A01,
  +0.0026 vs P1a with CI > 0); Games is flat (−0.0006). By the pooled rule it beats both P1a and A01.
- **None of it reaches test.** Every test comparison is a tie: Arts +0.0000 / +0.0000 / +0.0007, Instruments +0.0013, Games
  +0.0000, pooled +0.0003 vs A01 and −0.0000 vs P1a; NDCG@10 is +0.0000 to +0.0011 everywhere. The true f's rank is unchanged on
  every dataset; E9k4 narrows C's lead on new-f users slightly on Arts (seeds 42–44) and Games, and gives back about as much on
  repeat-f users in most runs (Arts s42 / s43, Instruments, Games). This matches E10a: Instruments / Games validation is optimistic relative to test for A01-type
  changes, and here the optimism also shows on Arts.
- Cost: no change (8–10 ms/user, same as A01).
- **Not promoted, nothing further chained.** By the §22.10.4 rule (pooled validation beats both P1a and A01), E9k4 would qualify for
  seeds 43 / 44 on Instruments and Games (4 runs, one pack); run as Task 0 of round 24, see "22.9 (continued)" below.

## 22.10 E10: why does A01 help only on Arts, and can it be made general?

**Motivation.** §21.9, 3 seeds, test HR@10 A01 − P1a: Arts +0.0030 (CI > 0 on every seed), Instruments −0.0015, Games −0.0010,
pooled +0.0000 [−0.0008, +0.0009]. Seed-42 leads: grouping alone (G0) gives Arts +0.0010 and the KL another +0.0023, but on
Instruments grouping gives −0.0012 and the KL +0.0001; on Instruments A01's validation was +0.0029 while test was −0.0012; β = 0.1 was
chosen on Arts only. **Selection from here on: pooled validation over Arts + Instruments + Games** (all users of the three datasets,
stratified paired bootstrap), per-dataset numbers always reported. No promotion call.

### 22.10.1 E10a: diagnostics (no training)

Existing P1a / G0 / G0acc / A01 checkpoints, all 3 datasets × 3 seeds where they exist (G0, G0acc: Arts + Instruments seed 42).
`macrec/r22_e10_views.py` (`sbatch/r22/r22_e10a_views.sbatch`) dumps, per TEST user, the full / text / image view's log P(f) at the f
position (deployment `f_logprobs`, renormalised over the 256 catalog f codes = the `<s0_*>` set of A01's teacher);
`tools/r22_e10a_report.py` → `geo/r22_e10a.json`:
1. view disagreement: mean 3-view JS (H(p̄) − mean H(p_v), nats), mean KL(p̄ ‖ p_full) (p̄ = A01's teacher), share of users whose
   argmax p̄ ≠ argmax p_full; also on repeat-f / new-f users; cross-check full view = the E6 fdump (A01);
2. E6 split of A01 − P1a (repeat-f / new-f users, paired CI inside each group), and by P1a's view disagreement;
3. A01 − P1a on validation and on test with paired CIs (+ the E6 split on validation);
4. G0 − P1a, A01 − G0 (and G0acc) where G0 exists.

**Results (2026-11-19, `geo/r22_e10a.json`).**

| seed mean, TEST | 3-view JS (nats) | KL(p̄ ‖ p_full) | top-f(p̄) ≠ top-f(full) | H(p_full) |
|---|---|---|---|---|
| Arts P1a / A01 | 0.0356 / 0.0255 | 0.0252 / 0.0152 | 0.194 / 0.175 | 4.28 / 4.40 |
| Instruments P1a / A01 | 0.0231 / 0.0166 | 0.0156 / 0.0097 | 0.195 / 0.171 | 4.57 / 4.61 |
| Games P1a / A01 | 0.0186 / 0.0142 | 0.0116 / 0.0079 | 0.146 / 0.134 | 4.26 / 4.39 |

The full-view dump equals the E6 fdump (max |Δ| < 1e-5 on all 9 A01 checkpoints). G0 / G0acc (seed 42) are at P1a's level.

A01 − P1a test HR@10, E6 split (per seed 42 / 43 / 44):
- Arts: new-f +0.0026 / +0.0023 / +0.0030 (CI > 0 on 2 seeds), repeat-f +0.0062 / +0.0057 / +0.0019 (CIs include 0);
- Instruments: new-f −0.0010 / −0.0007 / −0.0030 (CI < 0 on s44), repeat-f −0.0023 / −0.0028 / +0.0032;
- Games: repeat-f −0.0028 / −0.0031 / −0.0091 (CI < 0 on s44), new-f −0.0016 / +0.0008 / +0.0005.

Split by P1a's view disagreement (ensemble top-f ≠ full top-f), the gain is not concentrated on the disagreeing users. The sign
flips across seeds (e.g. Arts s42 agree +0.0037, s43 disagree +0.0076).

A01 − P1a, valid vs test HR@10:
- Instruments: +0.0030 / +0.0008 / −0.0019 vs −0.0012 / −0.0010 / −0.0022;
- Games: +0.0006 / +0.0014 / −0.0010 vs −0.0018 / +0.0002 / −0.0011;
- Arts: +0.0019 / +0.0041 / +0.0022 vs +0.0033 / +0.0029 / +0.0028.

Valid − test is positive on all 6 Instruments / Games seeds (mean +0.0017), and −0.0014 to +0.0012 on Arts. Each per-seed CI is
about ±0.003, so this is a sign pattern, not a significant gap.

Grouping vs KL (seed 42, test HR@10):
- Arts: G0 − P1a +0.0009, A01 − G0 +0.0023 (CI [−0.0002, +0.0048]);
- Instruments: G0 − P1a −0.0012 (valid +0.0030), A01 − G0 +0.0001 (valid +0.0000).

G0acc gives the same picture. All of these CIs include 0.

**Interpretation.**
- Arts stands out on the size of the view disagreement, not on how often the views disagree. A01's teacher is 1.6× (Instruments)
  to 2.2× (Games) farther from the full view on Arts, while the share of users whose ensemble top f differs is the same on Arts
  and Instruments (≈0.19).
- The KL has real signal to transfer only on Arts. Its Arts gain falls mostly on new-f users, the group where A01 trails C (§22.6).
  On Instruments the KL adds nothing on top of grouping, and grouping's validation gain does not reach test.
- On Games, A01 mainly loses repeat-f users.
- Instruments / Games validation is consistently a little optimistic for A01 relative to test. This argues for pooled-validation
  selection.
- E10b (larger β where the teacher is close to the full view) and E10c (the KL without grouping) test the two remaining
  explanations.

### 22.10.2 E10c: A01's KL without grouping (training)

P1a's exact data layout and optimisation path (`--r21_mode E10c`, `macrec/r22_e10c.py`): `MVMFDDataset` unchanged (3 independent
view-examples per pair per epoch, shuffled across batches), 256 rows × 4 micro-batches, same clipping. Full-view rows also carry the
text / image history strings of the same pair (inside `input_ids`, since the HF Trainer drops dataset keys that are not `forward()`
arguments); the collator builds P1a's batch unchanged plus the extra inputs. For each full-view row, two extra forwards of the same model
(train mode) under `torch.no_grad()`, decoder input [start] only (position 0 of a causal decoder = the full sequence's position 0), give
p_text / p_image; p̄ = (stopgrad(p_full) + p_text + p_image) / 3; **loss = P1a's micro-batch CE + (1 / R) Σ_full rows 3β · KL(p̄ ‖ p_full)**
(R = rows in the micro-batch, text / image rows weight 0). Full rows are 1/3 of the rows in expectation, so the expected per-pair weight
is β, as in A01 (mean of the 3 view CEs + β · KL per pair). The main forward runs first, so its dropout masks are P1a's for the same RNG
state. As every 256 × 4 run here, the 4 micro-batch losses are summed, not averaged (§6 gotcha); the KL is inside each micro-batch, so
its weight relative to the CE is the same as A01's. β = 0.1; Arts, Instruments, Games seed 42.
**Gate** (`sbatch/r22/r22_e10_gate.sbatch`, `macrec/r22_e10c_check.py` on P1a seed 42): 0 data layout = P1a's (strings, collated
tensors, the extra views = P1a's own text / image rows of the pair); 1 β = 0: loss and every gradient equal P1a's (dropout on, same
seed); 2 p_text / p_image have no autograd graph and the gradient equals P1a's CE + the KL with a constant teacher from an independent
copy; 3 the KL term equals a float64 recomputation from P1a's own full / text / image rows; 4 the training class path (Geo + geometry)
reaches the KL, bake / reload as `ItemMFDT5`; 5 cost per micro-batch (info). Dry run + config diff vs P1a's dry run (model_class only);
5-step smoke run (β, batch 256, accumulation 4 checked; KL active on full rows; pre-clip norms printed). Clipping and wall time per
epoch come from the run's stats.

**Results (done 2026-11-21; pack 23745120, mean GPU utilisation 72%; `geo/r22_e10.json`, `logs/mmgen_r22_e10stage_23745180.out`).**
Gate passed on all three datasets (β = 0 equals P1a exactly; the KL equals an independent float64 recomputation). Training kept P1a's
regime: every step clipped (pre-clip median 2.3–2.6, P1a 2.7), 57–77 epochs.

| seed 42 | valid HR@10: E10c / P1a / A01 | valid E10c − P1a | test HR@10 / NDCG@10 | test − P1a | test − A01 |
|---|---|---|---|---|---|
| Arts | 0.1445 / 0.1415 / 0.1435 | +0.0029 [+0.0001, +0.0057] | 0.1244 / 0.0913 | +0.0016 [−0.0011, +0.0043] | −0.0017 [−0.0044, +0.0009] |
| Instruments | 0.1560 / 0.1545 / 0.1574 | +0.0016 [−0.0013, +0.0043] | 0.1300 / 0.1007 | +0.0008 [−0.0019, +0.0037] | +0.0020 [−0.0006, +0.0047] |
| Games | 0.1123 / 0.1138 / 0.1143 | −0.0014 [−0.0036, +0.0010] | 0.1002 / 0.0524 | −0.0007 [−0.0029, +0.0016] | +0.0011 [−0.0013, +0.0034] |
| **pooled** | 0.1302 / 0.1298 / 0.1313 | +0.0004 [−0.0012, +0.0019]; − A01 −0.0011 [−0.0027, +0.0005] | 0.1130 | +0.0003 [−0.0013, +0.0017] | +0.0006 [−0.0009, +0.0020] |

E6 split, C − model on test (P1a / A01 in brackets): Arts repeat-f −0.0048 (−0.0014 / −0.0076), new-f +0.0040 (+0.0052 / +0.0026);
Instruments repeat-f −0.0110 (−0.0074 / −0.0051), new-f +0.0018 (+0.0022 / +0.0032); Games repeat-f −0.0160 (−0.0184 / −0.0156),
new-f +0.0049 (+0.0046 / +0.0062). ms/user 8.1–10.2, as P1a.

Reading: the KL alone, on P1a's exact optimisation path, recovers about half of A01's Arts gain over P1a (test +0.0016 vs A01's
+0.0033) and none elsewhere (pooled test +0.0003). It does not beat A01 on pooled validation, so it was not chained. Together with
E10a (on Instruments the KL adds nothing on top of grouping), the Arts-only gain is the KL transferring a large view disagreement
that exists mainly on Arts, not an artefact of grouping or clipping.

### 22.10.3 E10b: per-dataset β (training)

A01 exactly (grouped, 341 × 1) with β ∈ {0.05, 0.2, 0.5} (`run_r22_train.sh VAR=E10b005|E10b02|E10b05`), Instruments and Games seed
42 (β = 0.1 = A01 exists). β per dataset chosen on seed-42 validation HR@10 (tie NDCG@10); its test result reported. Arts keeps 0.1.
Gate: dry run + config diff vs A01 (no difference allowed; β is checked in the smoke run) + 5-step smoke.

**Results (done 2026-11-21; packs 23745172 / 23745173; `logs/mmgen_r22_e10stage_23745193.out`).** Seed 42, plain K_f = 50:

| β | Instruments valid HR@10 / NDCG@10 | Instruments test HR@10 (− A01) | Games valid HR@10 / NDCG@10 | Games test HR@10 (− A01) |
|---|---|---|---|---|
| 0.05 | 0.1558 / 0.1194 | 0.1278 (−0.0002 [−0.0028, +0.0026]) | 0.1113 / 0.0590 | 0.0993 (+0.0003 [−0.0018, +0.0024]) |
| **0.1 (A01, chosen)** | **0.1574 / 0.1202** | 0.1280 | **0.1143 / 0.0609** | 0.0991 |
| 0.2 | 0.1564 / 0.1197 | 0.1294 (+0.0015 [−0.0012, +0.0041]) | 0.1108 / 0.0590 | 0.0993 (+0.0002 [−0.0020, +0.0024]) |
| 0.5 | 0.1552 / 0.1192 | 0.1258 (−0.0022 [−0.0045, +0.0002]) | 0.1118 / 0.0592 | 0.0993 (+0.0002 [−0.0018, +0.0025]) |

β = 0.1 has the best validation on both datasets, so the per-dataset choice is A01 everywhere (pooled valid 0.1313 vs P1a +0.0014
[−0.0001, +0.0030]; pooled test 0.1125 vs P1a −0.0003). No other β beats A01 on validation; on test every β is within ±0.0022 of A01
(only β = 0.5 on Instruments is below P1a, −0.0033, CI < 0). Not chained: β is not what limits A01 on Instruments / Games.

### 22.10.4 Evaluation, selection and chaining

Every E10b / E10c run: plain K_f = 50 (H200, batch 64), val / test HR@1/5/10 and NDCG@5/10, paired CIs vs P1a and vs A01 of the same
seed, E6 split, f diagnostics, ms/user (`tools/r22_e10_report.py` → `geo/r22_e10.json`). Stage (`sbatch/r22/r22_e10_stage.sbatch`
STAGE=e10c|e10b): if E10c, or A01 with the per-dataset β of E10b, beats **both** P1a and A01 on pooled seed-42 validation HR@10, it is
chained on seeds 43 / 44 for all three datasets, then the 3 × 3 table with the pooled paired bootstrap vs P1a, A01 and C
(`r22_e10_report.py --final`). Priority: E10a now; E10c pack ahead of the E8 / E9 pack; E10b packs after.

### 22.9 (continued) E9k4, 3 datasets × 3 seeds (Task 0 of round 24, done 2026-11-24)

Seeds 43 / 44 on Instruments and Games added (gates passed; pack 24196133; evals 24196134/35 and 24386643–54; 3 × 3 table 24386657 →
`geo/r22_e10_E9k4_final.json`; E6 splits in job 24386656). C is at its own settings (lr 5e-4; see §24.4).

| test HR@10 / NDCG@10, mean of seeds 42–44 | P1a | A01 | E9k4 | C |
|---|---|---|---|---|
| Arts | 0.1233 / 0.0909 | 0.1263 / 0.0923 | 0.1265 / 0.0927 | 0.1262 / 0.0898 |
| Instruments | 0.1294 / 0.1010 | 0.1279 / 0.0991 | 0.1297 / 0.1006 | 0.1310 / 0.1006 |
| Games | 0.1004 / 0.0531 | 0.0994 / 0.0528 | 0.0988 / 0.0524 | 0.1007 / 0.0537 |

| pooled over datasets and seeds | E9k4 − P1a | E9k4 − A01 | E9k4 − C |
|---|---|---|---|
| valid HR@10 | **+0.0020 [+0.0010, +0.0029]** | +0.0009 [−0.0000, +0.0019] | −0.0013 [−0.0026, −0.0000] |
| valid NDCG@10 | **+0.0007 [+0.0002, +0.0012]** | +0.0005 [−0.0000, +0.0009] | −0.0003 [−0.0010, +0.0004] |
| test HR@10 | +0.0001 [−0.0008, +0.0010] | +0.0001 [−0.0008, +0.0010] | −0.0011 [−0.0023, +0.0000] |
| test NDCG@10 | +0.0001 [−0.0005, +0.0006] | +0.0002 [−0.0003, +0.0006] | +0.0001 [−0.0006, +0.0007] |

Per seed, test HR@10 E9k4 − C: Arts −0.0007 / −0.0001 / +0.0018, Instruments −0.0008 / −0.0014 / −0.0016 (all CIs include 0), Games **−0.0025
[−0.0050, −0.0001]** / −0.0009 / −0.0022. E6 (C − model, test; A01 in brackets): Instruments s43 / s44 repeat-f −0.0018 / −0.0041 [−0.0051 / −0.0078],
new-f +0.0019 / +0.0025 [+0.0054 / +0.0046]; Games s43 / s44 repeat-f −0.0109 / −0.0088 [−0.0138 / −0.0109], new-f +0.0033 / +0.0044
[+0.0025 / +0.0040]; true-f median rank on new-f users 44 / 44 and 27 / 27 [43 / 43, 28 / 28].

Reading: with three seeds the validation gain over P1a is significant (+0.0020) and does not reach test (+0.0001 vs P1a and vs A01). On
Games seed 42 it is significantly below C. It does not meet the round-24 target. No promotion call; the line is closed unless reopened.

### 22.11 Round 22 summary (2026-11-23)

- Inference-only probes (E3 codebook smoothing, E5 region mass) and the structural changes E1 (1+3+3), E2 (aux heads), E7 (item
  vector), E8 (child-composed f) do not improve A01; E2, E7b and E8b hurt (test CI < 0).
- The diagnosis is stable across every checkpoint (E2 step 1, E4, E6): the miss against C is choosing f on users who move to a new
  f, where the true f sits around rank 40; f is as predictable as C's first level, just finer and cutting across C's buckets.
- A01's gain over P1a is Arts-only because the view disagreement it distils is large only on Arts (E10a), and the KL alone carries
  half of it (E10c); retuning β does not move Instruments / Games (E10b).
- E9k4 is the only change that raises validation consistently (pooled +0.0011 vs A01, +0.0026 vs P1a), but test ties A01, P1a and
  (on HR@10, within CI) C everywhere. Validation-to-test optimism, not model quality, is the limiting factor for this line.
- No round-22 variant is promoted; P1a (K_f = 50) remains the main method, A01 the Arts-favoured ablation (§21.9).

## 23. Round 23: inference speed of P1a vs the baselines (measurement only)

**Question.** How much faster is P1a than the generative baselines, and why? How much of the gap is algorithmic (fewer
sequential decoder steps, shorter encoder memory, exact scoring instead of beam search) and how much is implementation (Python
trie callbacks and beam bookkeeping)? No training. No model code path changes. The timed calls are the evaluated ones.

**Earlier latency work ("round 21b").** It was never run. No stage breakdown, FLOP count or C-fast exists in the repo, the
logs or `mmgen_runs`. The only earlier cost numbers are:
- the `ms_per_user` fields of every eval: `cost_*.json` from `eval_split.py`, and `cost.ms_per_user` from `mfd_eval.py` and
  `r21_eval.py`;
- the C timing job `sbatch/mfd/timing_h200.sbatch` (→ `mmgen_runs/timing/<D>/mql/`, about 21.7 ms/user per list, H200).

Those runs used different jobs, GPUs and contention, so nothing is reused for the numbers below; everything is re-measured
under the protocol. They serve only as a plausibility check.

### 23.1 Methods, code, protocol

Code: `macrec/r23_cfast.py`, `r23_timing.py`, `r23_prep.py`; jobs `sbatch/r23/r23_job.sbatch` and `r23_submit.sh`;
report `sbatch/tools/r23_report.py`. Outputs go to `mmgen_runs/timing/r23/`, and job IDs to `mmgen_runs/logs/round23_jobs.txt`.

| method | checkpoint (seed 42) | inference timed |
|---|---|---|
| P1a K_f 20 / 50 / 100 | `mfd/<D>/mfd122_mv_geoP1a` | `mfd_mv_infer.infer`, plain full view, w = 1/.5/.5 (r21_eval's timed path); then the top 10 via `mfd_eval.rank_lists` |
| A01 K_f 50 (Arts only) | `mfd/Arts/r21_A01` | same path as P1a (same architecture and cost; timed to confirm) |
| C merged | `baselines/<D>/mql` | HF `generate` exactly as `test_ddp_save.py` (20 beams, 20 returned, `max_new_tokens` 10, `early_stopping`, `output_scores`, Python-trie `prefix_allowed_tokens_fn`) for seqrec and seqimage; string decode; MQL4GRec merge (`ensemble.py` rule) |
| D merged | `baselines/<D>/macrecpaper` | same as C |
| TIGER-text (A) | `baselines/<D>/tiger_text` | one constrained beam search; top 10 of the 20 beams (`get_topk_results` with `filter_items`) |
| MD chain 1+2+2 | `baselines/<D>/md122_a05_ep500_reassign` | same as TIGER (5 code tokens + EOS = 6 decoding steps) |
| C-fast | C's model | as C, but `logits_processor=[GPUTrieProcessor]` instead of the Python trie |

**C-fast** (`r23_cfast.py`):
- It is built from the same `Trie` object, flattened once into GPU tensors: a sorted edge table (key = node · V + token) and
  a CSR table of children.
- Each step, every beam row's trie node is found with one batched `searchsorted` per decoder position.
- The allowed (row, token) pairs come from `repeat_interleave` over the CSR. The mask arithmetic is HF's own: `full_like(−inf)`,
  allowed entries set to 0, then `scores + mask`.
- So the processed scores are bitwise identical whenever the allowed sets are. One device→host sync per step remains (the
  output size of `repeat_interleave`, and HF's empty-set error).
- Everything else is unchanged: HF's Python beam scorer, the KV-cache reorder, string decode and merge. C-fast therefore
  bounds the cost of the constraint callbacks only, not all implementation overhead (§23.7).

**Verification before timing** (`r23_prep.py`, one GPU job per dataset; the timing jobs depend on it with `afterok`):
- (0) Every method's test set has the same users, in the same order, with the same target item.
- (1) C-fast vs C on the full test set, in `test_ddp_save`'s user order at batch 64: the 20 returned sequences and their
  scores compared bitwise for both lists, and the merged top 10 per user. The harness's original C is also compared with the
  reported save files (strings and scores).
- (2) `merge_top10` / `single_top10` vs MACRec's `get_topk_results_ensemble` / `get_topk_results` on the reported save files
  of C, D, TIGER and chain.
- (3) The stage-timed copies equal the plain paths.
- (4) Exact P1a reference ranks (all f scored) at K_f 20/50/100 for seeds 42/43/44: the HR@10 reference for K_f 20, which
  was never reported at w = 1/.5/.5, and the 3-seed means for the figure.

**Protocol.**
- Precision: fp32 for every method (checkpoint dtype). TF32 matmul is off (torch default). No `torch.compile`, no CUDA graphs.
- Decoding: HF beam search keeps its KV cache, and MFD re-runs its short decoder sequences, each as evaluated.
- Data: inputs are pre-tokenised on the CPU before timing, identically for every method, so tokenisation is excluded.
- Timed region per batch: host→device copy, inference, and the top-10 item ids on the host (for C/D this includes the string
  decode and the merge).
- Warm-up on the first ≥ 200 users, then 3 full timed passes. `torch.cuda.synchronize()` at both ends of each pass; ms/user =
  pass seconds / users. We report mean ± std over the 3 passes.
- Batch sizes 64 and 256 use the full test set; batch 1 uses a fixed 2,000-user subset per dataset (numpy `default_rng(0)`,
  the same users for every method). On OOM, 256 falls back to 192 / 128, reported.
- User order: test_ddp_save's sampler order for the beam methods (batch 64 then reproduces the evaluated batches), dataset
  order for MFD (as in r21_eval).
- After timing, test HR@10 is recomputed from the batch-64 lists and compared with the reported number.

**Deviation: several jobs instead of one.** The protocol asks for one sbatch job on one GPU. That does not fit this cluster:
- The whole measurement is about 35 GPU-hours, against a 48 h limit.
- The cluster cancels any job whose mean GPU utilisation stays below about 60% for 2 h (AGENTS.md §4). The Python-trie beam
  searches keep the GPU about 12% busy (§6 gotcha).

So the measurement is split into jobs of under 2 h each:
- one job per (dataset, method[, batch size]), all on the same GPU type (`--partition=h200_tandon --gres=gpu:h200:1`,
  exclusive GPU, 8 CPU cores);
- run as one serial chain per dataset, so no two of our jobs overlap within a dataset;
- each job records host, GPU, driver, CUDA, torch and CPU model;
- each job repeats a fixed **anchor**: P1a K_f 50 at batch 64 on 2,048 users, plus C (both lists and the merge) at batch 64 on
  512 users. The spread of the anchor across jobs shows how comparable the jobs are (§23.2);
- on Games, one pass of C, D or C-fast over the 42,259 test users takes about 45 min at batch 64 or 256, so each of the three
  passes is its own job (with its own warm-up and anchor) and the report pools the three passes into mean ± std;
- C-fast at batch 64 and at batch 256 are separate jobs on every dataset (about 1 h each on Arts);
- the stage breakdown (Arts) is one profile job per method: batch 64 on the first 2,560 test users (sampler order), batch 1 on
  the first 500 users of the fixed batch-1 subset; device kernel times come from `torch.profiler` on 640 users at batch 64 and 200
  at batch 1 for P1a (256 / 100 for the beam searches, whose Python trie makes about a million profiler events per 256 users).
  Counts and FLOPs use the first 256 test users of each method.

Speedups are computed only within a dataset, from these jobs, and never against earlier numbers.

### 23.2 Checks, hardware, comparability between jobs

**Hardware and software (every job).** NVIDIA H200 (143,771 MiB), driver 610.43.02, torch 2.6.0+cu124 (CUDA 12.4, cuDNN
9.1.0), transformers 4.47.0, Python 3.10.20, host CPU Intel Xeon Platinum 8592+, 8 cores per job, fp32 with TF32 off, no
`torch.compile`, no CUDA graphs. Hosts gh116–gh134 of `h200_tandon`; every job's host, GPU UUID and job ID are in
`r23_report.json` (`envs`).

**Verification before timing: all checks pass on the full test set of all three datasets** (`<D>/prep.json`):

| check | Arts (22,171 users) | Instruments (17,112) | Games (42,259) |
|---|---|---|---|
| (0) same users / targets for every method | pass | pass | pass |
| (1) C-fast vs C: same 20 sequences, bitwise same scores, both lists | 22,171 / 22,171 | 17,112 / 17,112 | 42,259 / 42,259 |
| (1) **C-fast match rate (merged top 10)** | **1.0** | **1.0** | **1.0** |
| (1b) harness C == reported save files (strings, scores) | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| (2) top-10 / merge reimplementation == MACRec's, C D TIGER chain | all users | all users | all users |
| (3) stage-timed copies == plain paths | pass | pass | pass |
| (4) P1a exact ranks == reported (K_f 50 r21_eval, K_f 100 eval_ii) | pass | pass | pass |

Games' prep ran as two jobs (the C-fast step alone takes about 1.5 h on 42k users): checks 0/2/3/4 in 23925376, which hit its
time limit after writing them, and checks 1/1b in 23967710 (`r23_prep.py --resume`).

**HR@10 recomputed from the timed batch-64 / 256 lists equals the reported test HR@10 for every method and dataset** (P1a K_f
20 / 50 / 100, A01, C, C-fast, D, TIGER, chain, P1a-opt; 0 mismatches; tolerance half a user).

**Anchors.** Each timing job repeated P1a K_f 50 (batch 64, 2,048 users) and C (batch 64, 512 users) on its own dataset:

| dataset | jobs | P1a K_f 50 anchor (ms/user) | C anchor (ms/user) |
|---|---|---|---|
| Arts | 13 | 10.43 – 10.52 | 62.3 – 64.6 (one outlier: 70.4 in the P1a-opt timing job) |
| Instruments | 12 | 8.29 – 8.36 | 61.6 – 64.2 |
| Games | 25 | 10.61 – 10.72 | 61.6 – 64.3 |

The P1a anchor varies by ≤ 1% across all 50 jobs and hosts; the C anchor by about ±2% (its Python share depends on the host
CPU). The 70.4 outlier is a C anchor inside the Arts P1a-opt job (whose own P1a anchor is normal, 10.52); C and C-fast were
timed in their own jobs, so no reported number depends on it. Speedups below are therefore comparable across jobs within a
dataset to about ±2%.

### 23.3 P1a-opt: an exact faster implementation of P1a's inference

P1a's reference inference (`mfd_model.last_logprobs`, used by every evaluation so far) is simple but wasteful: every decoder
call recomputes all positions of every row without a KV cache, copies the user's encoder memory into every candidate row (and
recomputes its cross-attention keys / values per row), and applies the full-vocabulary output projection at every position
although only the last one is used. P1a-opt (`macrec/r23_p1aopt.py`) evaluates the same decoder, with the same weights, as a
prefix tree with one new token per node:

| depth | decoder input | nodes per user (Arts, K_f 50) | output used |
|---|---|---|---|
| 0 | [start] | 1 | log P(f) |
| 1 | [start, f] | K_f = 50 | — |
| 2 | [start, f, ⟨T⟩ \| ⟨I⟩] | 2 K_f = 100 | log P(t1 \| f), log P(i1 \| f) |
| 3 | [start, f, ⟨T⟩ \| ⟨I⟩, c1] | 3,425 (catalog prefixes under the kept f) | log P(t2 \| f, t1), log P(i2 \| f, i1) |

- **KV cache over the tree:** each node's self-attention keys / values are computed once and read by its descendants.
- **Cross-attention once per user:** the encoder memory's keys / values are computed once per user; every row attends to its
  user's memory in a per-user batched matmul (no per-row copies).
- **Output projection only where used:** at the node's own position, only at depths 0, 2, 3. The normaliser stays the
  **full vocabulary**, as in P1a. Restricting the softmax to the current level's codes would change every row's normaliser by
  its own log-mass outside those codes; that variant (P1aoptr) is not ranking-exact (95–99% top-10 match below) and is
  excluded from every result.
- **Fewer calls:** depths 1 and 2 run as one decoder call (two new positions per row, causal); depth 3 of both branches is
  one call; fused q/k/v and cross-attention key/value projections. Candidate enumeration, exact scoring and top 10 are P1a's.
- **Deduplication:** depth-3 rows are the distinct catalog prefixes (f, c1) under each kept f, already unique per user, and
  rows of different users have different encoder memories, so there is nothing to deduplicate (counted on every batch: 0
  duplicates).
- Implementation variants (einsum vs elementwise attention, `log_softmax` vs `logsumexp`, chunk size) were chosen once on Arts
  by `r23_p1aopt_bench.py`; all are exact.

**Exactness** (`r23_p1aopt_verify.py`, full test set, batch 64; per batch the encoder output is computed once and decoded by
P1a's reference path and by P1a-opt, so the comparison isolates the decoder):

| dataset | K_f | same kept f / candidates / target rank | top-10 match rate | differing users | max ref-score gap in differing lists | max \|Δscore\| | HR@10 / NDCG@10 ref = opt |
|---|---|---|---|---|---|---|---|
| Arts | 20 | 1.0 / 1.0 / 1.0 | 0.99991 | 2 | 7.2e−7 | 1.5e−5 | 0.1214 / 0.0899 |
| Arts | 50 | 1.0 / 1.0 / 1.0 | 0.99986 | 3 | 1.4e−6 | 1.5e−5 | 0.1227 / 0.0904 |
| Arts | 100 | 1.0 / 1.0 / 1.0 | 1.0 | 0 | — | 1.5e−5 | 0.1227 / 0.0904 |
| Instruments | 20 | 1.0 / 1.0 / 1.0 | 1.0 | 0 | — | 1.5e−5 | 0.1270 / 0.0999 |
| Instruments | 50 | 1.0 / 1.0 / 1.0 | 1.0 | 0 | — | 1.5e−5 | 0.1291 / 0.1006 |
| Instruments | 100 | 1.0 / 1.0 / 1.0 | 0.99994 | 1 | 1.9e−6 | 1.5e−5 | 0.1291 / 0.1006 |
| Games | 20 | 1.0 / 1.0 / 1.0 | 0.99995 | 2 | 4.8e−7 | 1.9e−5 | 0.1002 / 0.0531 |
| Games | 50 | 1.0 / 1.0 / 1.0 | 0.99998 | 1 | 1.2e−6 | 1.6e−5 | 0.1009 / 0.0533 |
| Games | 100 | 1.0 / 1.0 / 1.0 | 0.99995 | 2 | 3.3e−6 | 1.7e−5 | 0.1009 / 0.0534 |

- Every user has the same kept f codes, the same candidate set and the same target rank, so HR@10 and NDCG@10 are identical.
- The 13 differing top-10 lists (of 244,626 user × K_f lists) swap two items whose reference scores differ by at most
  3.3e−6, i.e. fp32 rounding ties (scores are sums of log-probabilities around −20).
- Noise floor: P1a itself, re-run with a fresh encoder pass (its item-level `scatter_add` is not bit-reproducible), matches
  its own top 10 for 0.99991 (Arts), 1.0 (Instruments), 0.99988 (Games) of users at K_f 50; P1a-opt vs P1a is within that.
- The restricted-normaliser variant (excluded) matches 0.955 – 0.986 of top-10 lists.

### 23.4 Headline: end-to-end latency, P1a-opt vs C-fast and C

ms/user, mean ± std over 3 full passes (batch 64 / 256: full test set; batch 1: the fixed 2,000-user subset). Speedup =
baseline ms / P1a-opt ms at the same batch size. C-fast returns exactly C's outputs (§23.2), so it is the faster of the two
implementations of the same baseline. Test HR@10 = 3-seed mean (P1a-opt has P1a's rankings, §23.3).

| dataset | batch | P1a-opt K_f 20 | **P1a-opt K_f 50** | P1a-opt K_f 100 | C-fast | C (official) | K_f 50 vs C-fast | K_f 50 vs C |
|---|---|---|---|---|---|---|---|---|
| Arts | 1 | 14.90 ± 0.04 | **15.31 ± 0.05** | 16.43 ± 0.09 | 111.91 ± 0.41 | 118.24 ± 0.04 | **7.3×** | 7.7× |
| Arts | 64 | 1.189 ± 0.002 | **2.511 ± 0.012** | 4.649 ± 0.004 | 52.44 ± 0.28 | 64.31 ± 0.11 | **20.9×** | 25.6× |
| Arts | 256 | 1.053 ± 0.012 | **2.380 ± 0.001** | 4.519 ± 0.001 | 52.48 ± 0.48 | 63.28 ± 0.03 | **22.0×** | 26.6× |
| Instruments | 1 | 13.42 ± 0.02 | **13.97 ± 0.05** | 14.85 ± 0.03 | 115.73 ± 0.17 | 121.60 ± 0.21 | **8.3×** | 8.7× |
| Instruments | 64 | 0.941 ± 0.007 | **1.985 ± 0.001** | 3.598 ± 0.000 | 51.81 ± 0.08 | 64.79 ± 0.07 | **26.1×** | 32.6× |
| Instruments | 256 | 0.810 ± 0.000 | **1.866 ± 0.001** | 3.499 ± 0.009 | 52.27 ± 0.44 | 62.95 ± 0.20 | **28.0×** | 33.7× |
| Games | 1 | 12.67 ± 0.01 | **13.71 ± 0.04** | 14.79 ± 0.00 | 116.47 ± 0.25 | 122.91 ± 0.56 | **8.5×** | 9.0× |
| Games | 64 | 1.085 ± 0.003 | **2.481 ± 0.003** | 4.789 ± 0.006 | 53.14 ± 0.62 | 65.05 ± 0.15 | **21.4×** | 26.2× |
| Games | 256 | 0.979 ± 0.001 | **2.377 ± 0.000** | 4.686 ± 0.003 | 52.74 ± 0.30 | 63.80 ± 0.52 | **22.2×** | 26.8× |

| dataset | test HR@10 (3 seeds): P1a K_f 20 / 50 / 100 | C | throughput at batch 256, users/s: P1a-opt K_f 50 / C-fast / C |
|---|---|---|---|
| Arts | 0.1225 / 0.1233 / 0.1233 | 0.1262 | 420 / 19 / 16 |
| Instruments | 0.1274 / 0.1294 / 0.1293 | 0.1310 | 536 / 19 / 16 |
| Games | 0.0992 / 0.1004 / 0.1004 | 0.1007 | 421 / 19 / 16 |

- At the main setting (K_f 50), P1a-opt is **7.3–8.5× faster than C-fast at batch 1** (13.7–15.3 vs 112–116 ms/user) and
  **21–28× faster at batch 64 / 256** (1.9–2.5 vs 52–53 ms/user), at 0.0003–0.0029 lower 3-seed test HR@10 than C (§20.5 /
  §21.9: the per-seed paired CIs vs C include 0).
- K_f 20 halves P1a-opt's batch-64 cost again (0.9–1.2 ms/user, 44–55× vs C-fast) for −0.0008 to −0.0020 HR@10; K_f 100 adds
  nothing over K_f 50 in accuracy at twice the cost.
- Batch 256 is no faster per user than batch 64 for any beam method (their cost is per-row Python, §23.8), and only 5–14% faster
  for P1a-opt.
- Peak GPU memory: P1a-opt 9.8–10.6 GB at batch 64 and 10.4–13.6 GB at batch 256 (the 32,768-row output-projection chunk;
  smaller chunks trade speed for memory, §23.3), 0.5–2.3 GB at batch 1; C / C-fast 3.0 GB at batch 64, 11.9 GB at batch 256,
  0.12 GB at batch 1.

### 23.5 All methods, end to end

ms/user (mean over 3 passes; std ≤ 0.8 ms for every beam row, ≤ 0.2 ms for every MFD row; full values with std, users/s and
peak memory in `r23_report.json` → `e2e`).

| method | Arts b1 | Arts b64 | Arts b256 | Instr. b1 | Instr. b64 | Instr. b256 | Games b1 | Games b64 | Games b256 |
|---|---|---|---|---|---|---|---|---|---|
| P1a-opt K_f 50 | 15.3 | 2.51 | 2.38 | 14.0 | 1.99 | 1.87 | 13.7 | 2.48 | 2.38 |
| P1a (reference impl.) K_f 20 | 20.7 | 4.40 | 4.33 | 21.0 | 3.49 | 3.41 | 21.8 | 4.24 | 4.16 |
| P1a (reference impl.) K_f 50 | 23.3 | 10.04 | 10.10 | 22.9 | 7.96 | 7.99 | 24.1 | 10.24 | 10.24 |
| P1a (reference impl.) K_f 100 | 30.6 | 19.11 | 19.32 | 27.2 | 14.86 | 15.01 | 32.1 | 20.12 | 20.23 |
| A01 K_f 50 (reference impl.) | 23.2 | 10.09 | 10.14 | — | — | — | — | — | — |
| C merged | 118.2 | 64.31 | 63.28 | 121.6 | 64.79 | 62.95 | 122.9 | 65.05 | 63.80 |
| C-fast | 111.9 | 52.44 | 52.48 | 115.7 | 51.81 | 52.27 | 116.5 | 53.14 | 52.74 |
| D merged | 118.1 | 64.55 | 63.47 | 123.4 | 63.98 | 63.40 | 121.7 | 64.16 | 63.77 |
| TIGER-text | 56.2 | 29.47 | 29.34 | 58.3 | 28.94 | 28.25 | 58.5 | 28.91 | 29.48 |
| MD chain 1+2+2 | 67.2 | 35.47 | 36.07 | 70.0 | 36.19 | 36.30 | 69.1 | 36.17 | 35.14 |

- A01 costs the same as P1a (10.09 vs 10.04 ms/user), as expected from the same architecture and inference.
- P1a-opt vs P1a's reference implementation (same rankings): 4.0–4.3× at batch 64 / 256, 1.5–1.8× at batch 1.
- D costs the same as C; TIGER-text and the chain are about half of C (one list instead of two; the chain has one more step).

### 23.6 Accuracy–latency figure

`mmgen_runs/timing/r23/r23_acc_latency_{Arts,Instruments,Games}.png` and `r23_acc_latency.csv`: x = ms/user at batch 64 (H200,
log scale), y = test HR@10, 3-seed mean where available (P1a / P1a-opt K_f 20/50/100 from r23_prep's exact ranks of seeds 42–44;
C, D, TIGER-text from the 3 baseline seeds; A01 and the chain are seed 42 only, marked in the CSV's `n_seeds`). P1a-opt is
drawn as a solid line with P1a's reference implementation dashed (same accuracy, about 4× the time); C and C-fast are one accuracy
at two costs.

### 23.7 Where the speedup comes from

Measured on Arts at K_f 50 (stage times from the profile jobs; their per-stage synchronisation inflates totals slightly):

| | batch 64 | batch 1 |
|---|---|---|
| C (official), end to end | 64.3 | 118.2 |
| C-fast (GPU-side trie mask), end to end | 52.4 | 111.9 |
| of which C-fast's model forwards (encoder + 10 decoder steps) | 0.86 | 50.5 |
| of which HF beam scorer (process + finalize + cache reorder) | 25.1 | 38.7 |
| of which beam → text decoding (`batch_decode`, both lists) | 22.1 | 23.5 |
| of which other `generate` overhead + residual trie step | 4.0 | 25.4 |
| C-opt: C's model forwards replayed alone at the real beam shapes (§23.10) | 0.65 | 41.1 |
| P1a-opt K_f 50, end to end | 2.51 | 15.3 |
| of which P1a-opt's model forwards (encoder, depth 0, depths 1+2, depth 3) | 2.49 | 16.1 |
| of which candidate enumeration, exact scoring, top 10 | 0.03 | 2.2 |

The speedup over C-fast splits into an algorithmic and an implementation part, and the split depends on the batch size:
**(a) Fewer sequential decoder steps** — P1a makes 3 sequential decoder calls (plus the encoder) where C makes 10 (5 per list,
plus 2 encoders). At batch 1 every call costs about 3–5 ms of fixed launch latency regardless of its rows, so this is what
survives any implementation of C: P1a-opt (15.3 ms) is 2.7× faster than C-opt (41.1 ms), the time C's model forwards alone
need. **(b) Shorter encoder memory** — 8.3 item positions instead of 27.7 code tokens per list (encoder 0.08 vs 0.66
GFLOP/user); it saves at most C's encoder time, 0.10 ms/user at batch 64 and 3–6 ms at batch 1, a minor part. **(c) Exact
scoring instead of beam search** — it costs MORE arithmetic (P1a-opt 47 GFLOP/user, mostly the full-vocabulary output projection
over 3,425 prefix rows, vs C's 5.9), but it replaces beam search's sequential, per-row bookkeeping (HF's beam scorer, 25 ms/user
at batch 64, and the beam → text decoding, 22 ms/user) with one batched gather, sum and sort (0.03 ms/user). **(d)
Implementation** — C → C-fast removes the Python trie (18%); everything else in C-fast's 52 ms at batch 64 is HF `generate`'s
Python beam bookkeeping and string decoding, which C-opt shows its model needs only 0.65 ms of. So the bound is: at batch 64,
the 21× over C-fast is entirely (c)+(d) — HF's beam-search implementation against P1a's batched exact scoring — and against an
idealised beam search that costs only its forwards (C-opt) P1a-opt would be 3.9× slower (2.51 vs 0.65 ms/user), because it
does 8× the FLOPs; at batch 1, about 2.7× of the 7.3× over C-fast is algorithmic (a, with a small part of b) and the remaining
2.7× is C-fast's implementation overhead (111.9 / 41.1). The latency claim that does not depend on how C is implemented is
the batch-1 one; the throughput claim at large batches is a claim about practical beam-search implementations.

### 23.8 Appendix A: stage breakdown (Arts)

Instrumented ms/user (`torch.cuda.synchronize()` at every stage boundary) and share of the instrumented total; device kernel
time from `torch.profiler` in `profile_*.json`. Batch 64: first 2,560 test users; batch 1: first 500 users of the fixed subset.

**P1a-opt and P1a (reference implementation), K_f 50:**

| stage | P1a-opt b64 | P1a-opt b1 | P1a b64 | P1a b1 |
|---|---|---|---|---|
| input copy | 0.00 (0%) | 0.07 (0%) | 0.00 (0%) | 0.08 (0%) |
| encoder (+ cross-attention K/V for P1a-opt) | 0.06 (2%) | 3.71 (20%) | 0.05 (0%) | 3.53 (13%) |
| f step (depth 0) | 0.05 (2%) | 2.94 (16%) | 0.06 (1%) | 4.42 (16%) |
| branch step 1 (depths 1+2: t1, i1) | 0.12 (5%) | 3.93 (21%) | 0.27 (3%) | 5.30 (19%) |
| prefix enumeration | 0.01 (0%) | 0.83 (4%) | 0.01 (0%) | 0.84 (3%) |
| branch step 2 (depth 3: t2, i2, both branches) | 2.26 (89%) | 5.53 (30%) | 10.09 (96%) | 12.23 (44%) |
| candidate enumeration + exact scoring | 0.01 (0%) | 0.75 (4%) | 0.01 (0%) | 0.76 (3%) |
| top 10 (sort, host copy) | 0.01 (0%) | 0.59 (3%) | 0.01 (0%) | 0.58 (2%) |
| total | 2.54 | 18.70 | 10.51 | 28.05 |

Model compute (encoder + decoder steps) is 99% of P1a-opt's time at batch 64 and 87% at batch 1; enumeration / scoring / top
10 are 0.03 ms at batch 64 and 2.2 ms at batch 1 (launch-bound small ops). At batch 64 the depth-3 step is 89%: its GPU time
is 43% the full-vocabulary output matmul and 15% the fused log-softmax (profiler, `r23_p1aopt_bench.py`). **Why batch 1 costs
13–16 ms at every K_f:** each of the four model calls costs about 3–5 ms of fixed kernel-launch and Python latency (about
150 small kernels per call; device time is about a third of wall time), independent of its row count; only depth 3 grows
with K_f (4.9 / 5.5 / 6.5 ms at K_f 20 / 50 / 100). The same holds for P1a's reference implementation (5 calls, 21–31 ms).

**C and C-fast (two lists, merge):**

| stage | C b64 | C-fast b64 | C b1 | C-fast b1 |
|---|---|---|---|---|
| encoder (2 lists) | 0.10 (0%) | 0.10 (0%) | 6.43 (4%) | 6.17 (4%) |
| decoder forwards, 5 steps × 2 lists | 0.80 (1%) | 0.76 (1%) | 45.73 (31%) | 44.28 (32%) |
| constraint: Python trie (C) / GPU mask (C-fast) | 11.33 (18%) | 0.15 (0%) | 15.54 (11%) | 9.03 (7%) |
| — of which trie callbacks on the CPU (C) | 3.40 | — | 4.27 | — |
| — of which per-row mask writes (C) | 7.64 | — | 9.72 | — |
| beam scorer `process` | 19.06 (30%) | 18.42 (35%) | 25.41 (17%) | 25.44 (18%) |
| beam scorer `finalize` | 6.45 (10%) | 6.23 (12%) | 8.07 (5%) | 7.97 (6%) |
| KV-cache reorder | 0.47 (1%) | 0.40 (1%) | 5.42 (4%) | 5.25 (4%) |
| other `generate` overhead | 4.02 (6%) | 3.86 (7%) | 16.95 (11%) | 16.36 (12%) |
| beam → text decoding (both lists) | 21.91 (34%) | 22.07 (42%) | 23.67 (16%) | 23.47 (17%) |
| merge (`ensemble.py` rule) | 0.03 (0%) | 0.03 (0%) | 0.13 (0%) | 0.12 (0%) |
| total | 64.18 | 52.03 | 147.73 | 138.47 |

C's model forwards are 1.4% of its batch-64 time and 35% at batch 1 (where every forward is launch-bound, about 4.5 ms per
decoder step). C-fast's GPU mask takes the constraint from 11.3 to 0.15 ms/user at batch 64; at batch 1 its remaining 9 ms are
its per-step `searchsorted` / `repeat_interleave` launches and the one host sync per step. D's breakdown equals C's (64.18 vs
63.92 ms total); TIGER-text and the chain are one list (29.3 / 35.5 ms at batch 64; model forwards 1.4% in both).

### 23.9 Appendix B: hardware-independent counts and FLOPs per user

Measured with `torch.utils.flop_counter.FlopCounterMode` (matmul / bmm / addmm / attention ops, 2 FLOP per multiply–add) on
the first 256 test users at batch 64, split by forward hooks on the encoder / decoder / output projection (P1a-opt: its own
decoder and output functions). Sequential decoder forwards = decoder calls one after another per user; memory length = mean
number of encoder positions each decoder row cross-attends to.

| method | seq. encoder calls | seq. decoder forwards | memory length | decoder rows per forward | decoder positions computed | GFLOP encoder | GFLOP decoder (of which output proj.) |
|---|---|---|---|---|---|---|---|
| P1a-opt K_f 20 / 50 / 100 (Arts) | 1 | 3 | 8.3 items | 1 / 150 / 3,425 (K_f 50) | 3,626 (K_f 50) | 0.08 | 20.1 (12.9) / 46.8 (30.1) / 89.6 (57.6) |
| P1a reference K_f 20 / 50 / 100 (Arts) | 1 | 3 | 8.3 items | 1 / 100 / 3,425 (K_f 50) | 14,003 (K_f 50) | 0.08 | 102.9 (51.4) / 239.6 (119.7) / 458.0 (228.7) |
| C, D (Arts) | 2 | 10 (5 per list) | 27.7 tokens per list | 20 beams × 1 new token | 200 | 0.66 | 5.21 (1.73) |
| TIGER-text (Arts) | 1 | 5 | 27.7 tokens | 20 × 1 | 100 | 0.33 | 2.58 (0.84) |
| MD chain 1+2+2 (Arts) | 1 | 6 | 34.4 tokens | 20 × 1 | 120 | 0.42 | 3.19 (1.03) |
| P1a-opt K_f 50 (Instruments / Games) | 1 | 3 | 8.8 / 10.6 items | 1 / 150 / 2,679 (Instr.), 3,451 (Games) | — | 0.08 | 37.0 (23.8) / 47.2 (30.3) |
| C, D (Instruments / Games) | 2 | 10 | 28.7 / 28.7 tokens per list | 20 × 1 | 200 | 0.65 / 0.68 | 5.17 / 5.27 |

The analytic decomposition agrees: at d_model 128 and a 33,378-token vocabulary, one output-projection row costs 8.5 MFLOP and
one decoder position about 5 MFLOP, so P1a-opt's 3,526 output rows ≈ 30 GFLOP. Hardware-independent statement: P1a needs
3 sequential decoder forwards instead of 10 (C, D) / 5 (TIGER) / 6 (chain) and a 3× shorter encoder memory, but about 8× C's
arithmetic (47 vs 5.9 GFLOP/user at K_f 50; 3.4× at K_f 20 with 20 GFLOP) — its speed comes from parallel, not from less, work.

### 23.10 Appendix C: C-opt, a lower bound for any implementation of C's beam search (internal reference)

C-opt replays only the model forwards of C's beam search at the real shapes: per list the encoder on the batch users, then 5
decoder forwards with KV cache on the batch × 20 beam rows (the number of forwards counted from a real `generate` call).
Excluded: the trie, log-softmax / top-k, HF's beam scorer, cache reordering, text decoding and the merge. Its measured model
FLOPs equal those of the real beam search exactly (C: 0.657 + 5.205 GFLOP/user; chain 0.421 + 3.185). Same job, same GPU, as
P1a K_f 50 (reference implementation; P1a-opt from §23.4 for the ratio):

| dataset | batch | C-opt | C-opt + top-k | D-opt | TIGER-opt | chain-opt | P1a-opt K_f 50 | P1a-opt vs C-opt |
|---|---|---|---|---|---|---|---|---|
| Arts | 1 | 41.06 | 43.40 | 44.21 | 21.67 | 25.46 | 15.31 | 2.7× faster |
| Arts | 64 | 0.646 | 0.705 | 0.702 | 0.348 | 0.401 | 2.511 | 3.9× slower |
| Instruments | 1 | 39.53 | 41.26 | 39.62 | 19.67 | 23.14 | 13.97 | 2.8× faster |
| Instruments | 64 | 0.632 | 0.715 | 0.629 | 0.321 | 0.391 | 1.985 | 3.1× slower |
| Games | 1 | 40.36 | 41.24 | 39.54 | 20.03 | 23.47 | 13.71 | 2.9× faster |
| Games | 64 | 0.650 | 0.716 | 0.635 | 0.321 | 0.399 | 2.481 | 3.8× slower |

C-opt is not a working recommender (no constraint, no beam selection), so it is a bound, not a baseline: no implementation of
C's beam search can be faster than its forwards. It is reported for the attribution in §23.7 only; the headline compares
working implementations (§23.4).

### 23.11 Training cost (seed 42, from the existing training logs)

All runs were trained packed several per GPU (§4 policy), so wall-clock is that of the shared pack; GPU-h share = pack wall
time / runs in the pack (approximate: packed runs slow each other). Steps = optimizer steps; to best = the checkpoint chosen by
early stopping (wall to best estimated proportionally).

| dataset | method | optimizer steps (to best) | epochs (best) | wall h, pack (to best) | runs in pack | ≈ GPU-h share | GPU | train job |
|---|---|---|---|---|---|---|---|---|
| Arts | P1a | 20,856 (17,696) | 66 (56) | 2.84 (2.41) | 8 | 0.35 | H100 | 21971478 |
| Arts | C | 39,960 (36,630) | 120 (110) | 5.00 (4.58) | 6 | 0.83 | H100 | 20839400 |
| Arts | D | 12,210 (11,110) | 111 (101) | 7.96 (7.24) | 6 | 1.33 | H100 | 20839400 |
| Arts | TIGER-text | 11,342 (10,282) | 107 (97) | 4.67 (4.23) | 9 | 0.52 | A100 | 20981379 |
| Arts | MD chain | 19,716 (18,656) | 186 (176) | 1.43 (1.35) | 4 | 0.36 | H100 | 21258335 |
| Instruments | P1a | 14,136 (11,656) | 57 (47) | 1.25 (1.03) | 6 | 0.21 | H100 | 22071268 |
| Instruments | C | 26,622 (24,012) | 102 (92) | 2.20 (1.98) | 5 | 0.44 | H100 | 20637308 |
| Instruments | D | 9,116 (8,256) | 106 (96) | 3.40 (3.08) | 5 | 0.68 | H100 | 20637308 |
| Instruments | TIGER-text | 9,711 (8,881) | 117 (107) | 1.17 (1.07) | 5 | 0.23 | H100 | 20637308 |
| Instruments | MD chain | 16,019 (15,189) | 193 (183) | 1.18 (1.12) | 4 | 0.30 | H100 | 21164568 |
| Games | P1a | 54,225 (46,995) | 75 (65) | 3.16 (2.74) | 6 | 0.53 | H100 | 22071268 |
| Games | C | 111,750 (104,250) | 149 (139) | 14.89 (13.89) | 6 | 2.48 | H100 | 20839401 |
| Games | D | 29,393 (26,923) | 119 (109) | 18.83 (17.25) | 6 | 3.14 | H100 | 20839401 |
| Games | TIGER-text | 23,136 (20,726) | 96 (86) | 3.88 (3.48) | 8 | 0.49 | H100 | 20980527 |
| Games | MD chain | 33,499 (31,089) | 139 (129) | 1.94 (1.80) | 4 | 0.49 | H100 | 21258335 |

P1a needs about half of C's optimizer steps at the same effective batch (1,024) and 0.2–0.5× C's GPU-hours; D runs fewer
but much slower steps (its contrastive training). P1a-opt changes inference only; training is P1a's.

### 23.12 Files and reproduction

- Code (commit `8c7caee` for the P1a-opt jobs; `cad4463` / `cc20eeb` for the rest; frozen snapshots in
  `mmgen_runs/timing/r23/code_<commit>`): `macrec/r23_cfast.py`, `r23_timing.py`, `r23_prep.py`, `r23_p1aopt.py`,
  `r23_p1aopt_verify.py`, `r23_p1aopt_bench.py`; jobs `sbatch/r23/r23_job.sbatch` (STEPs), `r23_submit.sh`; report
  `sbatch/tools/r23_report.py`.
- Outputs: `mmgen_runs/timing/r23/<D>/{prep,p1aopt_verify}.json`, `time_<TAG>.json` (per job: env, anchor, every pass),
  `profile_<TAG>.json` (stages, counts, FLOPs), `lists/` (batch-64 top-10 lists), `r23_report.json` (all tables),
  `r23_acc_latency*.{png,csv}`; job IDs in `mmgen_runs/logs/round23_jobs.txt`.

## 24. Round 24: general-metric gains for P1a (A: tuning and capacity, B: item-level semantic tasks)

**Goal (professor sync, 2026-11-23).** A general metric win over C: pooled over Instruments, Arts and Games and over 3 seeds,
HR@10 and NDCG@10 above C with CI > 0, and no single dataset significantly below C. Current pooled seed-42 test gap −0.0017
HR@10 (§22.9). Exploratory: which directions move the metric; nothing is promoted in this round. Screening = pooled validation
over Arts + Instruments (seed 42); per-dataset and test numbers always reported. Rules as before (locked v1 1+2+2 SIDs, select on
validation, test once per selected config, H200 batch-64 eval at K_f = 50 plain full view, dependency chains, gate with ≥ 5 real
steps before every pack). Job IDs: `mmgen_runs/logs/round24_jobs.txt`.

> **Status (2026-11-26).** The learning-rate grid of the baselines is done (§24.4): C (MQL4GRec) and D (MACRec) are each best at their
> **own** settings, so the C and D used in §24.1–24.2 ("C own settings") ARE the validation-selected baselines, and the seed-42 Arts +
> Instruments comparisons against them stand. One addition is still running: C at lr 3e-4 (§24.5, the downward side of the grid); it can
> only change C's selected configuration if it beats C's own settings on validation. Earlier wording "C untuned" below = C at its own settings.
>
> **3 datasets × 3 seeds done (2026-11-26, §24.1.4): the goal is met on test.** P1a at lr 2e-3 minus C, pooled over Arts, Instruments, Games
> and seeds 42 / 43 / 44: test HR@10 **+0.0019 [+0.0007, +0.0030]**, NDCG@10 **+0.0013 [+0.0007, +0.0020]**; no dataset is significantly below
> C on any seed (HR@10). On validation the same difference is **not** significant (HR@10 +0.0004 [−0.0009, +0.0017], NDCG@10 +0.0007
> [−0.0000, +0.0014]); Games validation is below C. Exploratory round: no promotion call.
>
> **Main method from 2026-11-29: P1a at lr 2e-3 (§24.7; §19 = previous, lr 5e-4).** 3 × 3 pooled test vs **D** (paired, new):
> HR@10 **+0.0014 [+0.0002, +0.0025]**, NDCG@10 **+0.0013 [+0.0006, +0.0020]**, so M beats both C and D on test; validation ties both.
> **§24.8 4a:** 1c on M adds nothing on test HR@10 (−0.0001 [−0.0006, +0.0004]; NDCG +0.0003, CI > 0); the main method stays plain.
> §24.5 done: C at lr 3e-4 is below C's own lr, so C stays at its own settings (no change to any comparison). Latency: P1a-opt on the
> lr 2e-3 checkpoint 13.73 / 2.48 ms/user (batch 1 / 64) vs 13.71 / 2.47 on P1a's, so §23 carries over.
> **§24.6 on 3 datasets (§24.6.1):** only full P1a gains from lr 2e-3 pooled (+0.0034 test HR@10); P1a's gain − each other model's
> gain CI > 0 everywhere. Exception: V2-MFD gains on Games (+0.0044, CI > 0) while losing 0.018 on Arts / Instruments.
> **§24.8 4b done (2026-12-01):** A01 / C033 / E9k4 at lr 2e-3 are all below M on pooled Arts + Instruments seed-42 validation
> (−0.0039 / −0.0012 / −0.0037 HR@10; A01 and E9k4 CI < 0), so none qualifies and nothing was chained; on test C033 and E9k4 tie M
> (−0.0005 / −0.0002), A01 is below (−0.0025, CI < 0). The lr change absorbs their earlier gains over P1a. Round 24 is complete.
>
> **§24.6 done (2026-11-29):** only full P1a gains from lr 2e-3 (+0.0060 test HR@10). P1a without codebook init (−0.0057), V2-MFD (−0.0183)
> and the MD chain decoder (−0.0243) all lose, and every difference in gains vs P1a has CI > 0. §24.5: C lr 3e-4 is below C's own lr on Arts;
> the Instruments eval is re-running.

### 24.0 Task 0: E9k4 seeds 43 / 44 on Instruments and Games

E9k4 qualified under the round-22 pooled-validation rule (§22.9). Four runs (Instruments, Games × seeds 43 / 44), the seed-42 config
(`run_r22_train.sh VAR=E9k4`), after the E8 / E9 gate on both datasets; same evaluation (plain K_f = 50, E6 split via
`tools/r22_runs_report.py E9`), then the 3 × 3 table of E9k4 vs P1a, A01 and C with the pooled stratified bootstrap on validation and
test (`tools/r22_e10_report.py --final E9k4` → `geo/r22_e10_E9k4_final.json`). **Done 2026-11-24, results in "22.9 (continued)".** No promotion call.

### 24.1 Track A: tuning and capacity of P1a (setup)

P1a's hyperparameters were inherited from TIGER / MACRec (lr 5e-4, weight decay 0.01, dropout 0.1, max_grad_norm 1.0 with every
step clipped, §21.3; d_model 128, 4 + 4 layers). Arts + Instruments seed 42, everything else exactly §19 (data, multi-view
history, codebook init, item-level encoder, 256 × 4, cosine schedule with warmup 0.01, ≤ 400 epochs, early stopping on validation
loss with patience 10).
- **A1, one factor at a time** (6 runs per dataset): lr 3e-4 / 1e-3 (`lr3e4`, `lr1e3`); dropout 0.2 / 0.3 (`do02`, `do03`);
  weight decay 0.1 = 10 × (`wd01`); max_grad_norm 5 (`gn5`).
- **A2, capacity** (after A1; 4 runs): d_model 256 with d_ff 2048 and 12 heads (per-head dimension 64 unchanged; `dm256`), and
  6 + 6 layers at d_model 128 (`l6`), each with the A1 settings carried forward. **Carry rule (user, 2026-11-23): learning rate is
  part of A-best.** The best qualifying lr (`lr3e4` / `lr1e3`) and the best qualifying regularisation (`do02`, `do03`, `wd01`,
  `gn5`), each by pooled Arts + Instruments validation HR@10 (NDCG@10 tie-break) and only if it beats P1a, are carried into A2 and
  into the A+B combination; if both exist they are used together (e.g. `dm256_lr1e3_do02`), a combination A1 never tested
  directly, reported as such. The stage logs every A1 setting's pooled validation and why it was or was not carried
  (`geo/r24_stage_a1.json` → `reasons`; `round24_jobs.txt`). If A-best has no lr token, the carried lr is added to the A+B
  combination.
- **A1 additions (user, 2026-11-24):** lr 1e-3 was the top of the tested range and had the lowest validation loss, so lr 2e-3
  (`lr2e3`) and the pair lr 1e-3 + dropout 0.2 (`lr1e3_do02`) were added on Arts + Instruments, same gate, evals and E6 dumps, and enter
  the A1 decision. Carry rule with a measured pair (my reading of the user's rule, stated here): (1) if the pair is the best A1 run by
  pooled validation HR@10, it is carried; (2) if best lr + best regularisation is exactly this pair but a single setting measured
  better, that single setting is carried; (3) otherwise best lr + best regularisation are carried together, as before (untested). The
  decision stops instead of proceeding when any A1 result is missing.
- **Time limits (2026-11-24):** the waiting evals were resubmitted with 2 h (eval) / 30 min (E6 dump) instead of 6 h
  (`sbatch/r24/r24_wave2.sh`); later stages use the same limits. A2 runs are also timed end to end on the
  P1a-opt path (round-23 harness, H200, batch 1 and 64, with P1a-opt K_f 50 in the same job), after a P1a-opt equality check on
  4,096 test users of each A2 checkpoint.

Implementation: `macrec/finetune_r24.py` (P1a's exact command through finetune_geo / finetune_mfd; `--r24_max_grad_norm` overrides
the HF default, the other factors are P1a's flags or an edited copy of `config/ckpt` given as `--base_model`); `sbatch/r24/run_r24_train.sh`
(VAR = tokens joined by "_", e.g. `dm256_do02`; `P1aref` = P1a's exact command). Every run logs the pre-clipping gradient norm of
every step.

#### 24.1.1 A1 results (2026-11-25; seed 42; C untuned, see the status note above)

Pooled Arts + Instruments (39,283 users), stratified paired bootstrap; **bold** = 95% CI excludes 0 (`geo/r24_report.json`):

| run | pooled valid HR@10 / NDCG@10 | valid HR@10 − P1a | valid HR@10 − C | pooled test HR@10 / NDCG@10 | test HR@10 − P1a | test HR@10 − C | test NDCG@10 − C |
|---|---|---|---|---|---|---|---|
| P1a (lr 5e-4, dropout 0.1) | 0.1472 / 0.1098 | – | – | 0.1255 / 0.0948 | – | – | – |
| C (own settings, **untuned**) | 0.1518 / 0.1104 | – | – | 0.1282 / 0.0941 | – | – | – |
| lr 3e-4 | 0.1470 / 0.1093 | −0.0002 [−0.0021, +0.0018] | **−0.0048 [−0.0072, −0.0025]** | 0.1245 / 0.0940 | −0.0010 [−0.0030, +0.0010] | **−0.0037 [−0.0060, −0.0014]** | −0.0001 [−0.0014, +0.0012] |
| lr 1e-3 | 0.1504 / 0.1114 | **+0.0033 [+0.0012, +0.0053]** | −0.0014 [−0.0036, +0.0008] | 0.1284 / 0.0968 | **+0.0028 [+0.0010, +0.0048]** | +0.0002 [−0.0020, +0.0023] | **+0.0028 [+0.0015, +0.0040]** |
| lr 2e-3 | 0.1553 / 0.1136 | **+0.0081 [+0.0061, +0.0102]** | **+0.0034 [+0.0011, +0.0059]** | 0.1316 / 0.0979 | **+0.0060 [+0.0039, +0.0080]** | **+0.0034 [+0.0012, +0.0055]** | **+0.0038 [+0.0025, +0.0050]** |
| dropout 0.2 | 0.1503 / 0.1109 | **+0.0031 [+0.0010, +0.0051]** | −0.0016 [−0.0039, +0.0007] | 0.1281 / 0.0952 | **+0.0026 [+0.0007, +0.0045]** | −0.0001 [−0.0023, +0.0020] | +0.0012 [−0.0000, +0.0023] |
| dropout 0.3 | 0.1446 / 0.1051 | **−0.0026 [−0.0049, −0.0004]** | **−0.0073 [−0.0094, −0.0049]** | 0.1217 / 0.0893 | **−0.0038 [−0.0058, −0.0018]** | **−0.0065 [−0.0086, −0.0044]** | **−0.0048 [−0.0061, −0.0036]** |
| weight decay 0.1 | 0.1481 / 0.1098 | +0.0009 [−0.0011, +0.0029] | **−0.0037 [−0.0061, −0.0014]** | 0.1250 / 0.0951 | −0.0005 [−0.0024, +0.0014] | **−0.0032 [−0.0054, −0.0009]** | +0.0010 [−0.0003, +0.0022] |
| max_grad_norm 5 | 0.1479 / 0.1100 | +0.0007 [−0.0013, +0.0028] | **−0.0040 [−0.0062, −0.0017]** | 0.1258 / 0.0948 | +0.0002 [−0.0017, +0.0022] | **−0.0024 [−0.0047, −0.0001]** | +0.0007 [−0.0006, +0.0019] |
| lr 1e-3 + dropout 0.2 | 0.1532 / 0.1124 | **+0.0060 [+0.0039, +0.0081]** | +0.0013 [−0.0009, +0.0037] | 0.1310 / 0.0970 | **+0.0055 [+0.0035, +0.0076]** | **+0.0029 [+0.0007, +0.0049]** | **+0.0029 [+0.0016, +0.0041]** |

Per dataset (E6 split on test):

| run | dataset | valid HR@10 | test HR@1 / 5 / 10 | test NDCG@5 / 10 | test HR@10 − P1a | test HR@10 − C | repeat-f HR@10 (C − model) | new-f HR@10 (C − model) | true-f median rank, new-f | best / run epochs | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a | Arts | 0.1415 | 0.0665 / 0.0975 / 0.1227 | 0.0822 / 0.0904 | – | – | 0.3707 (−0.0014) | 0.0647 (+0.0052) | 41 | – | – |
| lr 3e-4 | Arts | 0.1409 | 0.0659 / 0.0988 / 0.1222 | 0.0826 / 0.0901 | −0.0005 [−0.0033, +0.0022] | **−0.0045 [−0.0077, −0.0014]** | 0.3722 (−0.0029) | 0.0637 (+0.0062) | 42 | 80 / 90 | 28,440 |
| lr 1e-3 | Arts | 0.1435 | 0.0680 / 0.1000 / 0.1248 | 0.0842 / 0.0921 | +0.0020 [−0.0005, +0.0046] | −0.0019 [−0.0049, +0.0011] | 0.3681 (+0.0012) | 0.0678 (+0.0021) | 41 | 41 / 51 | 16,116 |
| lr 2e-3 | Arts | 0.1506 | 0.0668 / 0.1038 / 0.1307 | 0.0858 / 0.0944 | **+0.0079 [+0.0051, +0.0108]** | **+0.0040 [+0.0008, +0.0071]** | 0.3779 (−0.0086) | 0.0728 (−0.0029) | 39 | 39 / 49 | 15,484 |
| dropout 0.2 | Arts | 0.1428 | 0.0645 / 0.0997 / 0.1253 | 0.0825 / 0.0907 | +0.0025 [−0.0001, +0.0051] | −0.0014 [−0.0044, +0.0016] | 0.3779 (−0.0086) | 0.0661 (+0.0038) | 40 | 134 / 144 | 45,504 |
| dropout 0.3 | Arts | 0.1333 | 0.0549 / 0.0914 / 0.1159 | 0.0735 / 0.0814 | **−0.0069 [−0.0095, −0.0040]** | **−0.0108 [−0.0137, −0.0079]** | 0.3534 (+0.0159) | 0.0603 (+0.0096) | 39 | 328 / 338 | 106,808 |
| weight decay 0.1 | Arts | 0.1413 | 0.0687 / 0.0981 / 0.1234 | 0.0835 / 0.0917 | +0.0007 [−0.0021, +0.0033] | **−0.0033 [−0.0064, −0.0002]** | 0.3715 (−0.0021) | 0.0653 (+0.0046) | 41 | 50 / 60 | 18,960 |
| max_grad_norm 5 | Arts | 0.1423 | 0.0666 / 0.0986 / 0.1251 | 0.0828 / 0.0912 | +0.0023 [−0.0003, +0.0050] | −0.0016 [−0.0047, +0.0014] | 0.3755 (−0.0062) | 0.0665 (+0.0035) | 41 | 58 / 68 | 21,488 |
| lr 1e-3 + dropout 0.2 | Arts | 0.1463 | 0.0654 / 0.1018 / 0.1282 | 0.0838 / 0.0923 | **+0.0055 [+0.0028, +0.0082]** | +0.0015 [−0.0013, +0.0045] | 0.3762 (−0.0069) | 0.0702 (−0.0003) | 40 | 107 / 117 | 36,972 |
| P1a | Instruments | 0.1545 | 0.0798 / 0.1074 / 0.1291 | 0.0936 / 0.1006 | – | – | 0.3791 (−0.0074) | 0.0927 (+0.0022) | 45 | – | – |
| lr 3e-4 | Instruments | 0.1549 | 0.0784 / 0.1044 / 0.1276 | 0.0916 / 0.0990 | −0.0016 [−0.0044, +0.0013] | −0.0026 [−0.0058, +0.0008] | 0.3768 (−0.0051) | 0.0913 (+0.0037) | 45 | 69 / 79 | 19,592 |
| lr 1e-3 | Instruments | 0.1594 | 0.0811 / 0.1090 / 0.1330 | 0.0952 / 0.1029 | **+0.0039 [+0.0011, +0.0069]** | +0.0029 [−0.0005, +0.0061] | 0.3842 (−0.0124) | 0.0964 (−0.0015) | 43 | 32 / 42 | 10,416 |
| lr 2e-3 | Instruments | 0.1613 | 0.0804 / 0.1089 / 0.1327 | 0.0947 / 0.1023 | **+0.0036 [+0.0007, +0.0066]** | +0.0026 [−0.0004, +0.0057] | 0.3755 (−0.0037) | 0.0973 (−0.0024) | 42 | 28 / 38 | 9,424 |
| dropout 0.2 | Instruments | 0.1600 | 0.0787 / 0.1074 / 0.1318 | 0.0932 / 0.1011 | +0.0026 [−0.0003, +0.0058] | +0.0016 [−0.0014, +0.0047] | 0.3819 (−0.0101) | 0.0953 (−0.0004) | 43 | 108 / 118 | 29,264 |
| dropout 0.3 | Instruments | 0.1592 | 0.0780 / 0.1049 / 0.1293 | 0.0917 / 0.0995 | +0.0001 [−0.0029, +0.0033] | −0.0009 [−0.0040, +0.0022] | 0.3778 (−0.0060) | 0.0931 (+0.0019) | 42 | 254 / 264 | 65,472 |
| weight decay 0.1 | Instruments | 0.1570 | 0.0795 / 0.1050 / 0.1270 | 0.0924 / 0.0995 | −0.0021 [−0.0048, +0.0008] | **−0.0031 [−0.0064, −0.0001]** | 0.3713 (+0.0005) | 0.0915 (+0.0035) | 45 | 42 / 52 | 12,896 |
| max_grad_norm 5 | Instruments | 0.1550 | 0.0788 / 0.1061 / 0.1266 | 0.0927 / 0.0993 | −0.0025 [−0.0051, +0.0003] | **−0.0035 [−0.0066, −0.0003]** | 0.3796 (−0.0078) | 0.0898 (+0.0052) | 44 | 49 / 59 | 14,632 |
| lr 1e-3 + dropout 0.2 | Instruments | 0.1621 | 0.0800 / 0.1086 / 0.1347 | 0.0946 / 0.1030 | **+0.0056 [+0.0027, +0.0086]** | **+0.0046 [+0.0013, +0.0078]** | 0.3782 (−0.0064) | 0.0992 (−0.0043) | 41 | 128 / 138 | 34,224 |

Training curves (stability):

| run | dataset | best valid loss | largest epoch-to-epoch rise (epoch) | last − best | non-finite losses / grad norms | grad-norm median first → last third (max) | clipped steps |
|---|---|---|---|---|---|---|---|
| lr 3e-4 | Arts | 2.2979 | 0.005 (81) | 0.009 | 0 / 0 | 4.16 → 3.00 (7.1) | 100.0% |
| lr 1e-3 | Arts | 2.2347 | 0.006 (48) | 0.018 | 0 / 0 | 2.64 → 1.88 (6.4) | 100.0% |
| lr 2e-3 | Arts | 2.2039 | 0.013 (40) | 0.026 | 0 / 0 | 1.84 → 1.63 (6.1) | 99.9% |
| dropout 0.2 | Arts | 2.2444 | 0.006 (135) | 0.003 | 0 / 0 | 2.38 → 2.43 (24.0) | 100.0% |
| dropout 0.3 | Arts | 2.3517 | 0.005 (182) | 0.000 | 0 / 0 | 2.25 → 3.13 (76.7) | 100.0% |
| weight decay 0.1 | Arts | 2.2800 | 0.007 (52) | 0.001 | 0 / 0 | 3.78 → 3.32 (6.8) | 100.0% |
| max_grad_norm 5 | Arts | 2.2705 | 0.008 (67) | 0.015 | 0 / 0 | 3.56 → 2.49 (6.3) | 2.5% |
| lr 1e-3 + dropout 0.2 | Arts | 2.2297 | 0.007 (52) | 0.002 | 0 / 0 | 1.93 → 2.17 (12.7) | 100.0% |
| lr 3e-4 | Instruments | 2.1421 | 0.008 (70) | 0.021 | 0 / 0 | 4.20 → 2.67 (8.5) | 100.0% |
| lr 1e-3 | Instruments | 2.0602 | 0.006 (39) | 0.013 | 0 / 0 | 2.87 → 1.55 (7.9) | 100.0% |
| lr 2e-3 | Instruments | 2.0230 | 0.007 (29) | 0.010 | 0 / 0 | 1.86 → 1.16 (7.8) | 100.0% |
| dropout 0.2 | Instruments | 2.0639 | 0.007 (117) | 0.005 | 0 / 0 | 2.35 → 1.95 (9.1) | 100.0% |
| dropout 0.3 | Instruments | 2.1010 | 0.003 (249) | 0.000 | 0 / 0 | 1.97 → 2.33 (110.7) | 100.0% |
| weight decay 0.1 | Instruments | 2.1181 | 0.008 (52) | 0.015 | 0 / 0 | 3.86 → 2.62 (8.1) | 100.0% |
| max_grad_norm 5 | Instruments | 2.1103 | 0.011 (54) | 0.017 | 0 / 0 | 3.68 → 2.22 (8.1) | 5.3% |
| lr 1e-3 + dropout 0.2 | Instruments | 2.0216 | 0.005 (104) | 0.006 | 0 / 0 | 1.73 → 1.77 (35.4) | 100.0% |

- **Learning rate is the main lever.** Pooled results rise from 3e-4 to 2e-3; lr 2e-3 is +0.0081 valid / +0.0060 test HR@10 over P1a (both
  CIs > 0). It is the top of the A1 range. The rise is not uniform: on Instruments test, 1e-3 and 2e-3 are equal (0.1330 / 0.1327).
- **Dropout 0.2 adds to learning rate.** On pooled test, lr 1e-3 alone +0.0028, dropout 0.2 alone +0.0026, both +0.0055 over P1a. lr 2e-3 is best on
  Arts, lr 1e-3 + dropout 0.2 on Instruments. Dropout 0.3 hurts (Arts −0.0069 test), needs 254–328 epochs and has gradient-norm spikes
  (max 77–111).
- **Weight decay × 10 and max_grad_norm 5 do nothing.** gn5 clips 2.5–5.3% of steps instead of 100%, so clipping (§21.3) is not what limits P1a.
- **New-f users.** At lr 2e-3 the new-f gap to (untuned) C turns from +0.0052 to −0.0029 on Arts and from +0.0022 to −0.0024 on Instruments, while
  the true f's median rank moves little (41 → 39, 45 → 42). Part of the gap that §20 / §22 attributed to choosing f was under-training.
- **Stability.** No non-finite value in any run. At lr 2e-3 the largest epoch-to-epoch rise of the validation loss is 0.013 (Arts) / 0.007
  (Instruments), and it reaches its best epoch earlier (39 vs 56, 28 vs 47).
- **Caveats.** The A1 runs trained on A100 or H100 as scheduled (P1a: H100); lr 2e-3 is the best of 8 tuned configurations on one seed, so
  its margin is optimistically selected on validation (test was not used to choose).

#### 24.1.2 A1 decision (STAGE a1 24386790, 2026-11-25; pooled validation only)

Carried to A2: **lr 2e-3 + dropout 0.2** (rule 3: best lr and best regularisation; neither the pair lr 1e-3 + dropout 0.2 nor any other run
beat lr 2e-3 alone). Every setting and its reason: `geo/r24_stage_a1.json`, `round24_jobs.txt`. Two flags: the carried pair was never tested
at P1a's size in A1, and lr 2e-3 is at the edge of the tested range. A2 (`dm256_lr2e3_do02`, `l6_lr2e3_do02`; gates 24545132/33 passed, pack
24545134) is training.

**Additions (wave 3, 2026-11-25):** lr 3e-3, lr 4e-3 (peak) and lr 2e-3 + dropout 0.2 at P1a's size (so a capacity gain can be separated from
this untested pair), Arts + Instruments seed 42. STAGE ab (A-best / B-best / combination) now waits for them and for A2, and stops if any
result is missing, so A-best is the best of all Track A runs.

#### 24.1.3 Learning-rate peak, A2 capacity, A+B combination, best config (2026-11-25 / 26; seed 42)

Pooled Arts + Instruments (39,283 users), stratified paired bootstrap; C = C at its own settings, which is also C's validation-selected
configuration (§24.4); **bold** = 95% CI excludes 0 (`geo/r24_report.json`):

| run | pooled valid HR@10 / NDCG@10 | valid HR@10 − P1a | valid HR@10 − C | pooled test HR@10 / NDCG@10 | test HR@10 − P1a | test HR@10 − C | test NDCG@10 − C |
|---|---|---|---|---|---|---|---|
| P1a (lr 5e-4) | 0.1472 / 0.1098 | – | – | 0.1255 / 0.0948 | – | – | – |
| lr 1e-3 | 0.1504 / 0.1114 | **+0.0033 [+0.0012, +0.0053]** | −0.0014 [−0.0036, +0.0008] | 0.1284 / 0.0968 | **+0.0028 [+0.0010, +0.0048]** | +0.0002 [−0.0020, +0.0023] | **+0.0028 [+0.0015, +0.0040]** |
| **lr 2e-3** | **0.1553 / 0.1136** | **+0.0081 [+0.0061, +0.0102]** | **+0.0034 [+0.0011, +0.0059]** | **0.1316 / 0.0979** | **+0.0060 [+0.0039, +0.0080]** | **+0.0034 [+0.0012, +0.0055]** | **+0.0038 [+0.0025, +0.0050]** |
| lr 3e-3 | 0.1515 / 0.1119 | **+0.0044 [+0.0022, +0.0064]** | −0.0003 [−0.0025, +0.0019] | 0.1300 / 0.0971 | **+0.0045 [+0.0022, +0.0066]** | +0.0018 [−0.0005, +0.0041] | **+0.0031 [+0.0018, +0.0044]** |
| lr 4e-3 | 0.1504 / 0.1104 | **+0.0033 [+0.0010, +0.0055]** | −0.0014 [−0.0035, +0.0008] | 0.1281 / 0.0955 | **+0.0026 [+0.0005, +0.0047]** | −0.0001 [−0.0022, +0.0022] | **+0.0015 [+0.0002, +0.0027]** |
| lr 2e-3 + dropout 0.2 | 0.1517 / 0.1107 | **+0.0045 [+0.0022, +0.0066]** | −0.0002 [−0.0024, +0.0022] | 0.1270 / 0.0945 | +0.0015 [−0.0005, +0.0037] | −0.0012 [−0.0033, +0.0009] | +0.0004 [−0.0009, +0.0016] |
| A2: d_model 256, lr 2e-3 + dropout 0.2 | 0.1320 / 0.0927 | **−0.0152 [−0.0175, −0.0128]** | **−0.0199 [−0.0222, −0.0175]** | 0.1058 / 0.0752 | **−0.0197 [−0.0219, −0.0175]** | **−0.0224 [−0.0246, −0.0200]** | **−0.0189 [−0.0203, −0.0175]** |
| A2: 6 + 6 layers, lr 2e-3 + dropout 0.2 | 0.1453 / 0.1059 | −0.0018 [−0.0040, +0.0003] | **−0.0065 [−0.0089, −0.0042]** | 0.1228 / 0.0901 | **−0.0027 [−0.0048, −0.0005]** | **−0.0054 [−0.0075, −0.0032]** | **−0.0040 [−0.0053, −0.0029]** |
| A+B: lr 2e-3 + B2 | 0.1516 / 0.1118 | **+0.0044 [+0.0023, +0.0065]** | −0.0003 [−0.0024, +0.0021] | 0.1302 / 0.0973 | **+0.0047 [+0.0026, +0.0067]** | +0.0020 [−0.0002, +0.0043] | **+0.0032 [+0.0019, +0.0045]** |

Per dataset, test HR@10 / NDCG@10 (valid HR@10), and the training curves:

| run | dataset | valid HR@10 | test HR@10 / NDCG@10 | test HR@10 − P1a | test HR@10 − C | best valid loss | largest rise (epoch) | grad-norm median first → last third (max) | best / run epochs |
|---|---|---|---|---|---|---|---|---|---|
| lr 2e-3 | Arts | 0.1506 | 0.1307 / 0.0944 | **+0.0079** | **+0.0040** | 2.2039 | 0.013 (40) | 1.84 → 1.63 (6.1) | 39 / 49 |
| lr 3e-3 | Arts | 0.1466 | 0.1302 / 0.0946 | **+0.0074** | **+0.0035** | 2.1967 | 0.012 (44) | 1.62 → 1.60 (4.9) | 38 / 48 |
| lr 4e-3 | Arts | 0.1479 | 0.1300 / 0.0942 | **+0.0073** | **+0.0033** | 2.1918 | 0.013 (32) | 1.53 → 1.67 (5.0) | 39 / 49 |
| lr 2e-3 + dropout 0.2 | Arts | 0.1455 | 0.1253 / 0.0907 | +0.0025 | −0.0014 | 2.2136 | 0.007 (102) | 1.74 → 2.31 (38.1) | 111 / 121 |
| A2 d_model 256 | Arts | 0.1249 | 0.1046 / 0.0691 | **−0.0182** | **−0.0221** | 2.2373 | 0.017 (34) | 1.70 → 4.97 (344.5) | 31 / 41 |
| A2 6 + 6 layers | Arts | 0.1414 | 0.1244 / 0.0877 | +0.0017 | −0.0023 | 2.1815 | 0.005 (91) | 1.60 → 2.00 (33.0) | 102 / 112 |
| lr 2e-3 + B2 | Arts | 0.1456 | 0.1300 / 0.0936 | **+0.0073** | **+0.0033** | 2.1991 | 0.011 (42) | 1.94 → 1.71 (5.8) | 32 / 42 |
| lr 2e-3 | Instruments | 0.1613 | 0.1327 / 0.1023 | **+0.0036** | +0.0026 | 2.0230 | 0.007 (29) | 1.86 → 1.16 (7.8) | 28 / 38 |
| lr 3e-3 | Instruments | 0.1578 | 0.1299 / 0.1004 | +0.0007 | −0.0003 | 2.0155 | 0.008 (43) | 1.38 → 1.15 (8.1) | 35 / 45 |
| lr 4e-3 | Instruments | 0.1538 | 0.1257 / 0.0973 | **−0.0034** | **−0.0044** | 2.0187 | 0.007 (50) | 1.25 → 1.36 (116.2) | 48 / 58 |
| lr 2e-3 + dropout 0.2 | Instruments | 0.1597 | 0.1293 / 0.0993 | +0.0002 | −0.0008 | 2.0109 | 0.006 (79) | 1.62 → 2.42 (349.7) | 180 / 190 |
| A2 d_model 256 | Instruments | 0.1411 | 0.1075 / 0.0831 | **−0.0216** | **−0.0226** | 2.0800 | 0.016 (38) | 1.84 → 6.99 (2,787.9) | 34 / 44 |
| A2 6 + 6 layers | Instruments | 0.1504 | 0.1207 / 0.0931 | **−0.0084** | **−0.0094** | 2.0354 | 0.007 (56) | 1.61 → 2.87 (2,121.0) | 88 / 98 |
| lr 2e-3 + B2 | Instruments | 0.1593 | 0.1306 / 0.1021 | +0.0014 | +0.0004 | 2.0164 | 0.005 (35) | 1.87 → 1.19 (6.8) | 27 / 37 |

(per-dataset CIs in `geo/r24_report.json`; bold = CI excludes 0.)

- **The learning-rate peak is 2e-3** (STAGE lrpeak 24572635: pooled valid HR@10 1e-3 0.1504, 2e-3 0.1553, 3e-3 0.1515, 4e-3 0.1504), so the
  baselines were not extended above 2e-3. The peak is sharper on Instruments: 4e-3 there is significantly below P1a on test; on Arts 2e-3 to
  4e-3 are flat on test (0.1300–0.1307).
- **Higher learning rates stay stable**: no non-finite loss or gradient norm in any run; largest epoch-to-epoch rise of the validation loss 0.013;
  median gradient norm does not drift. The only large gradient spikes are in runs with dropout 0.2 (max 38–350) and in the A2 models (up to 2,788).
- **Dropout 0.2 does not add to lr 2e-3** (pooled test +0.0015 vs P1a, below lr 2e-3 alone), unlike at lr 1e-3 (§24.1.1).
- **A2: more capacity hurts.** d_model 256 loses 0.020 test HR@10 (both datasets, CI < 0); 6 + 6 layers loses 0.003 (Instruments −0.0084).
  Both were run with the carried lr 2e-3 + dropout 0.2, which at P1a's size is itself below lr 2e-3 alone, but the A2 losses are far larger than
  that difference. P1a-opt equals the reference decode on 4,096 test users of each A2 checkpoint (all checks pass); latency, H200, K_f 50,
  ms/user at batch 1 / 64: P1a-opt 13.8 / 2.48 (Arts), 13.3 / 2.01 (Instruments); d_model 256 15.2 / 4.81, 14.5 / 3.94; 6 + 6 layers 17.5 / 3.11,
  17.6 / 2.59 (`timing/r23/<D>/time_r24_a2.json`).
- **STAGE ab** (24572641): A-best = lr 2e-3, B-best = B2, combination lr 2e-3 + B2 (pooled valid 0.1516, below lr 2e-3 alone).
  **STAGE best** (24660771): best of {lr 2e-3, B2, lr 2e-3 + B2} on pooled validation = **lr 2e-3** (0.1553 vs 0.1516 / 0.1488).
- **Games seed 42** (24714179 / 24714180), test HR@10 / NDCG@10 (valid HR@10): lr 2e-3 0.1019 / 0.0541 (0.1134), P1a 0.1009 / 0.0533 (0.1138), C
  0.1016 / 0.0544 (0.1154), D 0.1019 / 0.0540 (0.1158). A tie on test; on validation lr 2e-3 is below C and D. Paired CIs come with the 3 × 3 table.
- **STAGE seeds** (24714182): lr 2e-3 on seeds 43 / 44 for Arts, Instruments, Games (gates 24729597–99, packs 24729600 / 24729609), then the
  final report and the 3 × 3 table vs P1a, A01 and C (`tools/r22_e10_report.py --final r24_lr2e3`). Done (24729614 / 24729615), §24.1.4.

#### 24.1.4 lr 2e-3, 3 datasets × 3 seeds (2026-11-26; `geo/r22_e10_r24_lr2e3_final.json`)

Every seed-43 / 44 run trained without non-finite values. M = P1a at lr 2e-3; A01 and C as in §22.9. Test mean over seeds, HR@10 / NDCG@10:

| model | Arts | Instruments | Games |
|---|---|---|---|
| P1a | 0.1233 / 0.0909 | 0.1294 / 0.1010 | 0.1004 / 0.0531 |
| A01 | 0.1263 / 0.0923 | 0.1279 / 0.0991 | 0.0994 / 0.0528 |
| **M (P1a lr 2e-3)** | **0.1289 / 0.0937** | **0.1325 / 0.1020** | **0.1023 / 0.0538** |
| C | 0.1262 / 0.0898 | 0.1310 / 0.1006 | 0.1007 / 0.0537 |
| D (from §24.4) | 0.1255 / 0.0892 | 0.1310 / 0.1011 | 0.1020 / 0.0539 |

Pooled stratified paired bootstrap over the three datasets (per seed; then pooled over seeds):

| M minus | split | HR@10 s42 / s43 / s44 | HR@10 pooled over seeds | NDCG@10 pooled over seeds |
|---|---|---|---|---|
| C | test | +0.0018 / +0.0012 / +0.0028 | **+0.0019 [+0.0007, +0.0030]** | **+0.0013 [+0.0007, +0.0020]** |
| C | valid | +0.0007 / −0.0004 / +0.0008 | +0.0004 [−0.0009, +0.0017] | +0.0007 [−0.0000, +0.0014] |
| P1a | test | +0.0034 / +0.0025 / +0.0035 | **+0.0032 [+0.0022, +0.0041]** | **+0.0013 [+0.0008, +0.0018]** |
| P1a | valid | +0.0038 / +0.0038 / +0.0034 | **+0.0037 [+0.0026, +0.0046]** | **+0.0017 [+0.0012, +0.0022]** |
| A01 | test | +0.0037 / +0.0019 / +0.0038 | **+0.0031 [+0.0022, +0.0041]** | **+0.0015 [+0.0010, +0.0020]** |

- **Goal (vs C) met on test.** Both pooled CIs > 0. Per dataset and seed, M − C test HR@10 ranges from +0.0000 to +0.0040; no CI lies
  below 0, and three of the nine are above 0 (Arts s42, s44; Games s44). Seed-mean NDCG@10 is at or above C on every dataset (Games +0.0000).
  The report prints per-dataset CIs for HR@10 only.
- **Not on validation.** M − C is not significant on validation, and Games validation HR@10 is below C (0.1138 vs 0.1146). The win shows on
  test only; validation still selects lr 2e-3 over P1a clearly.
- **vs D** (seed means, not paired-tested over 3 × 3): Arts +0.0034 / +0.0045, Instruments +0.0015 / +0.0009, Games +0.0003 / −0.0001.
  D ties on Games.
- M beats P1a and A01 on every pooled comparison except A01 test NDCG@10 seed 43 (+0.0004, CI includes 0).

### 24.2 Track B, step 0: what §13 trained, and how Track B differs (no training)

**What §13 ("MFD with MQL4GRec's task mix", 2026-11-02) trained** (`macrec/mfd_mt_data.py`, runs `mfd/Instruments/mfd122_mt{A,B,C}`):

| | §13 |
|---|---|
| dataset / seed | Instruments only, seed 42 (the Arts rule was not triggered) |
| base model | mfd122_mv: **token-level** encoder (every SID token of the history is a position, up to 20 × 5 + prompt), **no codebook init** (§14 came later), no item-level input (§17 came later) |
| sequence tasks | A: seqrec (text-view history → text branch), seqimage (image-view history → image branch), fullseqrec (prompt + full-view history → both branches); C adds crossseqrec (C's fusionseqrec coin flip) |
| item tasks (B only) | **item2image**: soft prompt + the item's text view **[f t1 t2]** → image branch; **image2item**: prompt + the item's image view **[f i1 i2]** → text branch. One example per catalog item per epoch (6,250 each) |
| targets | single-branch tasks: the other branch's codes + f once (text row, position 0); the input branch masked |
| weights | every example weight 1 (per-example CE, mixed by count: 84,890 per sequence task, 6,250 per item task, 267,170 / epoch for B) |
| result | B's item tasks **hurt**: −0.0035 test HR@10 vs mfd122_mv (CI < 0), f top-1 −0.003, f top-20 −0.017 |

**The item tasks of §13 could not teach f.** Their input already contains the item's f token, which is also their target at
position 0, so predicting f there is a copy. What they trained is t ↔ i translation *given* f, which MFD's factorisation makes
conditionally independent anyway (the branch losses already learn P(t | f) and P(i | f)). That is consistent with them not helping.

**How Track B differs.**

| | §13 item tasks | Track B |
|---|---|---|
| input | item's text (or image) view **including its f token**, plus a soft prompt | one encoder position: **E(t1) + E(t2)** (or E(i1) + E(i2)), **no E(f)**, recency embedding 0, as P1a's item-level encoder represents a history item minus its f |
| target | the other branch (+ f, copied from the input) | the item's **full SID**: f, both branches (MFD rows, same loss as the sequence examples) |
| what is learned | t ↔ i translation given f | **infer f from one modality's chain** (and the other branch): which f a text or image chain belongs to — the step where P1a loses to C on new-f users (§20, §22.4, §22.6) |
| base model | token-level mfd122_mv, no codebook init | P1a (item-level encoder, codebook-initialised embeddings, multi-view history) |
| datasets | Instruments | Arts + Instruments (screening), then Games |
| weight | 1 | B1: 1.0, B2: 0.3 |

Both use one example per catalog item and modality per epoch (§13: 6,250 + 6,250 on Instruments; Track B: 2 × catalog size, i.e.
12,500 on Instruments and 2 × 9,416 on Arts, against P1a's 254,670 / 322,698 sequence examples).

**Verdict: Track B is not §13 again.** The defining difference is that f is absent from the item input and is the first target,
so the item examples carry exactly the signal §13's could not (and the base model is P1a, not the §13 baseline). Proceeding.

**Track B implementation** (`macrec/r24_items.py`, `finetune_r24.py --r24_item W`):
- `ItemSemDataset`: per catalog item one B-text example (input string = the item's t1 t2 code tokens only) and one B-image example
  (i1 i2), label = the item (full SID: f + both branches, MFD rows, P1a's loss), weight W. 2 × catalog examples per epoch, concatenated
  with P1a's MVMFDDataset; the Trainer's sampler shuffles them in.
- Encoder input: P1a's item-level structure starts an item at each f token, so an f-less row would be empty. `R24StructInput` adds one
  rule: in a row that contains no f token, the first code token starts the (single) item. Every P1a row contains f tokens, so P1a's
  structure is unchanged for all sequence, validation and test rows. The item row's encoder input is then exactly E(t1) + E(t2) +
  recency 0 (resp. E(i1) + E(i2)).
- Loss: the batch loss is the weighted mean token CE, Σ w · CE / Σ w over target tokens (sequence rows w = 1, item rows W). With every
  w = 1 this is P1a's loss exactly. The baked checkpoint is P1a's layout (`ItemMFDT5`); evaluation is unchanged.
- Gate (`macrec/r24_check.py`, on P1a seed 42): (1) structure identical on 2,048 random training rows (all three views) + 1,024 validation
  rows; (2) item inputs contain no f token, form one item at recency 0, equal E(t1) + E(t2) to < 1e-5 (and the real `struct_encode` path
  builds the same vector), and differ from the same vector with E(f) added; (3) collated item rows carry the full SID, weight W, sequence
  rows weight 1 and unchanged labels; (4) all-ones weights give P1a's loss, weights W give Σ w CE / Σ w (float64 recompute); (5) examples
  per epoch next to P1a's and C's.
- Runs: **B1** (W = 1.0), **B2** (W = 0.3), Arts + Instruments seed 42.
- **Validation loss of B1 / B2 is computed on sequence examples only** (checked 2026-11-24). The validation set is P1a's `MFDDataset`
  (22,171 / 17,112 examples, no item examples; all weights 1). `tools/r24_valid_loss.py` recomputes it from the saved checkpoints with
  P1a's dataset, collator and loss: P1a / B1 / B2 Arts 2.2712 / 2.2415 / 2.2543, Instruments 2.1082 / 2.0853 / 2.0981, all equal to the
  recorded best eval loss within 2e-7 (`geo/r24_valid_loss.json`). The losses, and early stopping, are comparable with P1a's.

#### 24.2.1 Track B results (2026-11-25; seed 42; C untuned, see the status note above)

Examples per epoch: Arts 322,698 sequence + 18,832 item (C ≈ 340,992), Instruments 254,670 + 12,500 (C ≈ 267,264; C's counts are optimizer
steps per epoch × 1,024, its stats do not record examples).

| run | pooled valid HR@10 / NDCG@10 | valid HR@10 − P1a | valid HR@10 − C | pooled test HR@10 / NDCG@10 | test HR@10 − P1a | test HR@10 − C | test NDCG@10 − C |
|---|---|---|---|---|---|---|---|
| P1a (lr 5e-4, dropout 0.1) | 0.1472 / 0.1098 | – | – | 0.1255 / 0.0948 | – | – | – |
| C (own settings, **untuned**) | 0.1518 / 0.1104 | – | – | 0.1282 / 0.0941 | – | – | – |
| B1 (W = 1.0) | 0.1479 / 0.1095 | +0.0008 [−0.0012, +0.0027] | **−0.0039 [−0.0061, −0.0016]** | 0.1263 / 0.0955 | +0.0007 [−0.0012, +0.0027] | −0.0019 [−0.0042, +0.0002] | **+0.0015 [+0.0002, +0.0027]** |
| B2 (W = 0.3) | 0.1488 / 0.1106 | +0.0017 [−0.0003, +0.0037] | **−0.0030 [−0.0052, −0.0006]** | 0.1261 / 0.0954 | +0.0006 [−0.0014, +0.0025] | −0.0021 [−0.0043, +0.0001] | **+0.0014 [+0.0001, +0.0026]** |

| run | dataset | valid HR@10 | test HR@1 / 5 / 10 | test NDCG@5 / 10 | test HR@10 − P1a | test HR@10 − C | repeat-f HR@10 (C − model) | new-f HR@10 (C − model) | true-f median rank, new-f | best / run epochs | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1a | Arts | 0.1415 | 0.0665 / 0.0975 / 0.1227 | 0.0822 / 0.0904 | – | – | 0.3707 (−0.0014) | 0.0647 (+0.0052) | 41 | – | – |
| B1 (W = 1.0) | Arts | 0.1412 | 0.0666 / 0.1006 / 0.1246 | 0.0840 / 0.0918 | +0.0019 [−0.0008, +0.0045] | −0.0021 [−0.0050, +0.0010] | 0.3750 (−0.0057) | 0.0660 (+0.0039) | 41 | 59 / 69 | 22,977 |
| B2 (W = 0.3) | Arts | 0.1426 | 0.0686 / 0.1005 / 0.1240 | 0.0848 / 0.0923 | +0.0013 [−0.0014, +0.0038] | −0.0027 [−0.0058, +0.0005] | 0.3724 (−0.0031) | 0.0658 (+0.0041) | 42 | 54 / 64 | 21,312 |
| P1a | Instruments | 0.1545 | 0.0798 / 0.1074 / 0.1291 | 0.0936 / 0.1006 | – | – | 0.3791 (−0.0074) | 0.0927 (+0.0022) | 45 | – | – |
| B1 (W = 1.0) | Instruments | 0.1567 | 0.0801 / 0.1067 / 0.1284 | 0.0934 / 0.1004 | −0.0008 [−0.0034, +0.0021] | −0.0018 [−0.0047, +0.0015] | 0.3796 (−0.0078) | 0.0918 (+0.0031) | 44 | 43 / 53 | 13,833 |
| B2 (W = 0.3) | Instruments | 0.1569 | 0.0784 / 0.1041 / 0.1288 | 0.0915 / 0.0994 | −0.0004 [−0.0034, +0.0026] | −0.0013 [−0.0047, +0.0019] | 0.3851 (−0.0133) | 0.0915 (+0.0035) | 43 | 47 / 57 | 14,877 |

- Validation loss is lower than P1a's (Arts 2.2712 → 2.2415 / 2.2543, Instruments 2.1082 → 2.0853 / 2.0981 for B1 / B2; sequence examples only), but
  ranking hardly changes: pooled HR@10 +0.0008 / +0.0017 on validation and +0.0007 / +0.0006 on test, all CIs include 0. Both qualify under
  the chaining rule (pooled valid HR@10 above P1a's) only because that rule has no significance requirement; B2 is B-best.
- **The intended effect is not there.** New-f users: C − model Arts +0.0052 → +0.0039 / +0.0041, Instruments +0.0022 → +0.0031 / +0.0035 (worse). The true
  f's median rank does not move (41 → 41 / 42, 45 → 44 / 43). Teaching f from one modality's chain does not help to predict the next f.
- Pooled test NDCG@10 is above untuned C (+0.0015 / +0.0014, CI > 0), as P1a's is already (+0.0007).

### 24.3 Gate, evaluation and chaining (setup)

- **Gate before every pack** (`sbatch/r24/r24_gate.sbatch`, per dataset): r24_check, dry runs of P1aref and every VAR, config diff
  (`tools/r24_config_diff.py`: r24 P1aref must equal round 21's P1a dry run apart from the base-model path; each VAR may differ only in the
  fields its tokens name), and 5 real optimizer steps of every VAR (`smoke.json`: losses / gradient norms finite, the clipping threshold, lr,
  wd and T5 config as named). `run_r24_train.sh` refuses to train otherwise.
- **Evaluation of every run**: H200, batch 64, plain K_f = 50 full view (`sbatch/r22/r22_run.sbatch STEP=eval`, `r21_eval.py`) + fdump
  for the E6 split; `tools/r24_report.py` → `geo/r24_report.json`: val / test HR@1/5/10, NDCG@5/10, paired CIs vs P1a and C (seed 42),
  pooled Arts + Instruments validation and test (stratified paired bootstrap), E6 split, f diagnostics, best epoch / steps / wall time /
  clipping / examples per epoch, ms/user.
- **Chaining** (`sbatch/r24/r24_stage.sbatch`, CPU, decisions on pooled Arts + Instruments seed-42 VALIDATION only; a config qualifies
  when its pooled valid HR@10 > P1a's): STAGE a1 → A2 (carried lr + regularisation); STAGE ab (after A2 and B) → A-best, B-best, combination A-best + B-best on
  Arts + Instruments; STAGE best → the best of {A-best, B-best, A+B} on Games seed 42; STAGE seeds → seeds 43 / 44 on all three
  datasets, then the 3 × 3 table with the pooled paired bootstrap vs P1a, A01 and C. Nothing is promoted.

### 24.4 Baseline fairness: tuning C, D and TIGER (learning-rate grid done 2026-11-26; C at lr 3e-4 running, §24.5)

**Why.** P1a gained 0.006 HR@10 from its learning rate alone. C (MQL4GRec) and TIGER were trained at lr 5e-4, 256 × 4, and D (MACRec) at
lr 1e-3, 1024 × 4 (their own settings). A tuned P1a against untuned baselines is not a fair comparison.

**Runs** (Arts + Instruments, seed 42; everything else at each baseline's own settings): C at lr 1e-3 and 2e-3; D at lr 2e-3 (own batch) and at
lr 1e-3 with P1a's batch (256 × 4; D's in-batch contrastive loss then sees 256 instead of 1,024 examples, so this changes more than the
optimizer); TIGER-text at lr 1e-3 and 2e-3. P1a's peak is 2e-3 (§24.1.3), so no baseline run above 2e-3 was needed. Baselines are not tuned
in dropout; the selected P1a (lr 2e-3) has P1a's dropout 0.1, so there is no dropout asymmetry.

**Implementation.** `LR_OVERRIDE` / `BS_OVERRIDE` in `run_baseline.sh` (unset = unchanged), wrapper `sbatch/r24/r24_base.sh` (TAG), outputs in
`mmgen_runs/baselines_tuned/<D>/<B>_<TAG>/seed42` (the frozen `baselines/` tree is never touched). Gate per run
(`r24_base_gate.sbatch`): dry run vs the baseline's own settings (only lr / batch may differ, `tools/r24_base_diff.py`) and 5 real optimizer
steps of the exact command (`macrec/baseline_smoke.py`); all gates passed. Evaluation: H200, batch 64, validation and test, as every baseline.

**Selection and comparison** (`tools/r24_baselines.py` → `geo/r24_baselines.json`; jobs 24572600–34, final comparison 24660773): per baseline
the configuration with the best pooled Arts + Instruments validation HR@10 (NDCG@10 tie-break), chosen on validation only; then paired tests
of P1a lr 2e-3 against each baseline's own and selected configuration. HR@10 recomputed from the saved beams equals each evaluation's own
number for every run.

**Results, seed 42** (HR@10 / NDCG@10; no tuned run diverged: no non-finite loss, largest validation-loss rise 0.008):

| config | pooled valid | pooled test | Arts valid | Arts test | Instruments valid | Instruments test | Games valid | Games test |
|---|---|---|---|---|---|---|---|---|
| P1a (lr 5e-4) | 0.1472 / 0.1098 | 0.1255 / 0.0948 | 0.1415 / 0.1023 | 0.1227 / 0.0904 | 0.1545 / 0.1196 | 0.1291 / 0.1006 | 0.1138 / 0.0603 | 0.1009 / 0.0533 |
| **P1a lr 2e-3 (selected)** | **0.1553 / 0.1136** | **0.1316 / 0.0979** | **0.1506 / 0.1064** | **0.1307 / 0.0944** | **0.1613 / 0.1229** | **0.1327 / 0.1023** | 0.1134 / 0.0604 | **0.1019** / 0.0541 |
| C own settings (lr 5e-4) = **selected** | 0.1518 / 0.1104 | 0.1282 / 0.0941 | 0.1457 / 0.1026 | 0.1267 / 0.0897 | 0.1598 / 0.1206 | 0.1301 / 0.0998 | 0.1154 / **0.0619** | 0.1016 / **0.0544** |
| C lr 1e-3 | 0.1342 / 0.0971 | 0.1104 / 0.0796 | 0.1234 / 0.0843 | 0.1036 / 0.0698 | 0.1483 / 0.1136 | 0.1191 / 0.0922 | – | – |
| C lr 2e-3 | 0.1075 / 0.0721 | 0.0851 / 0.0557 | 0.0860 / 0.0487 | 0.0670 / 0.0369 | 0.1354 / 0.1025 | 0.1085 / 0.0801 | – | – |
| D own settings (lr 1e-3, 1024 × 4) = **selected** | 0.1522 / 0.1113 | 0.1296 / 0.0960 | 0.1470 / 0.1041 | 0.1277 / 0.0912 | 0.1589 / 0.1207 | 0.1321 / 0.1021 | **0.1158 / 0.0619** | **0.1019** / 0.0540 |
| D lr 1e-3, 256 × 4 | 0.1364 / 0.0981 | 0.1113 / 0.0808 | 0.1267 / 0.0865 | 0.1056 / 0.0722 | 0.1490 / 0.1131 | 0.1186 / 0.0919 | – | – |
| D lr 2e-3 | 0.1254 / 0.0886 | 0.0993 / 0.0696 | 0.1110 / 0.0725 | 0.0882 / 0.0557 | 0.1441 / 0.1094 | 0.1137 / 0.0876 | – | – |
| TIGER-text own (lr 5e-4) | 0.1271 / 0.0912 | 0.1018 / 0.0725 | 0.1156 / – | 0.0931 / – | 0.1419 / – | 0.1131 / – | – | – |
| TIGER-text lr 1e-3 = **selected** | 0.1296 / 0.0888 | 0.1041 / 0.0710 | 0.1208 / – | 0.0968 / – | 0.1409 / – | 0.1135 / – | – | – |
| TIGER-text lr 2e-3 | 0.1096 / 0.0681 | 0.0843 / 0.0502 | 0.0953 / – | 0.0757 / – | 0.1282 / – | 0.0954 / – | – | – |

(Games: no baseline tuning there, by design; the tuning screen is Arts + Instruments. TIGER per-dataset NDCG in `geo/r24_baselines.json`.)

- **C and D are best at their own settings; higher learning rates hurt them a lot** (C lr 2e-3 −0.043 pooled test HR@10) without diverging. So the
  learning-rate gain is not something every model in this setup gets (tested directly in §24.6). TIGER-text gains a little at lr 1e-3 on pooled
  validation and is selected there.
- **Paired test comparison, P1a lr 2e-3 minus the selected baseline** (pooled stratified bootstrap; per-dataset paired):

| P1a lr 2e-3 minus | pooled HR@10 | pooled NDCG@10 | Arts HR@10 | Instruments HR@10 | Instruments NDCG@10 |
|---|---|---|---|---|---|
| C (selected = own) | **+0.0034 [+0.0011, +0.0057]** | **+0.0038 [+0.0026, +0.0050]** | **+0.0040 [+0.0008, +0.0071]** | +0.0026 [−0.0004, +0.0057] | **+0.0025 [+0.0009, +0.0041]** |
| D (selected = own) | +0.0020 [−0.0003, +0.0041] | **+0.0019 [+0.0007, +0.0031]** | +0.0030 [−0.0001, +0.0059] | +0.0006 [−0.0026, +0.0039] | +0.0002 [−0.0016, +0.0020] |
| TIGER-text (selected = lr 1e-3) | **+0.0274 [+0.0250, +0.0298]** | **+0.0269 [+0.0252, +0.0286]** | **+0.0338 [+0.0303, +0.0373]** | **+0.0192 [+0.0160, +0.0223]** | – |

- D is the closest baseline: P1a lr 2e-3 beats it on pooled NDCG@10 but not significantly on HR@10, and Instruments is a tie.
- **Test, mean over seeds 42 / 43 / 44** (HR@10 / NDCG@10; paired tests in §24.1.4):

| config | Arts | Instruments | Games |
|---|---|---|---|
| P1a | 0.1233 / 0.0909 | 0.1293 / 0.1010 | 0.1004 / 0.0530 |
| P1a lr 2e-3 | 0.1289 / 0.0937 | 0.1325 / 0.1020 | 0.1023 / 0.0538 |
| C own | 0.1262 / 0.0898 | 0.1310 / 0.1006 | 0.1007 / 0.0537 |
| D own | 0.1255 / 0.0892 | 0.1310 / 0.1011 | 0.1020 / 0.0539 |

### 24.5 Symmetric baseline grid: C at lr 3e-4 (user, 2026-11-26; done 2026-11-30)

P1a was tested at lr 3e-4 (§24.1.1); C so far only upward. C (mql) at lr 3e-4, Arts + Instruments seed 42, everything else C's own settings,
same gate (`TAG=lr3e4`, dry-run diff + 5 real steps), evaluation and selection rule (`tools/r24_baselines.py`: C's configuration with the best
pooled validation HR@10). Below the seed 43 / 44 chain in priority (`--nice=500`). Jobs: `round24_jobs.txt`, wave 4 (`sbatch/r24/r24_wave4.sh`).

**Results (final 2026-11-30; comparison 25141071, `geo/r24_baselines.json`).** Both runs trained without non-finite values (gate 24738032,
pack 24738034; the first Instruments evaluation 24738036 failed at start-up on a port collision, `EADDRINUSE` in the torchrun
rendezvous on a shared node, and was rerun as 25141070). **C at lr 3e-4 is below C's own lr 5e-4 on both datasets**, so C's selected
configuration stays its own settings and nothing in §24.1–24.7 changes.

**Full learning-rate grid of the baselines** (Arts + Instruments seed 42, HR@10 / NDCG@10; per-dataset HR@10; best epoch / epochs run;
no run had a non-finite loss; selection = best pooled validation HR@10):

| baseline | lr (batch) | pooled valid | pooled test | Arts valid / test | Instruments valid / test | best ep. Arts / Instr. |
|---|---|---|---|---|---|---|
| C (MQL4GRec) | 3e-4 | 0.1455 / 0.1065 | 0.1216 / 0.0902 | 0.1386 / 0.1201 | 0.1546 / 0.1237 | 128 / 107 |
| C | **5e-4 own = selected** | **0.1518 / 0.1104** | 0.1282 / 0.0941 | 0.1457 / 0.1267 | 0.1598 / 0.1301 | 110 / 92 |
| C | 1e-3 | 0.1342 / 0.0971 | 0.1104 / 0.0796 | 0.1234 / 0.1036 | 0.1483 / 0.1191 | 195 / 166 |
| C | 2e-3 | 0.1075 / 0.0721 | 0.0851 / 0.0557 | 0.0860 / 0.0670 | 0.1354 / 0.1085 | 196 / 194 |
| D (MACRec) | **1e-3, 1024 × 4 own = selected** | **0.1522 / 0.1113** | 0.1296 / 0.0960 | 0.1470 / 0.1277 | 0.1589 / 0.1321 | 101 / 96 |
| D | 1e-3, 256 × 4 | 0.1364 / 0.0981 | 0.1113 / 0.0808 | 0.1267 / 0.1056 | 0.1490 / 0.1186 | 178 / 165 |
| D | 2e-3, 1024 × 4 | 0.1254 / 0.0886 | 0.0993 / 0.0696 | 0.1110 / 0.0882 | 0.1441 / 0.1137 | 187 / 163 |
| TIGER-text | 5e-4 own | 0.1271 / 0.0912 | 0.1018 / 0.0725 | 0.1156 / 0.0931 | 0.1419 / 0.1131 | 97 / 107 |
| TIGER-text | **1e-3 = selected** | **0.1296 / 0.0888** | 0.1041 / 0.0710 | 0.1208 / 0.0968 | 0.1409 / 0.1135 | 143 / 188 |
| TIGER-text | 2e-3 | 0.1096 / 0.0681 | 0.0843 / 0.0502 | 0.0953 / 0.0757 | 0.1282 / 0.0954 | 194 / 199 |

**Selected:** C = its own lr 5e-4 (checked on both sides: 3e-4 and 1e-3 are lower), D = its own lr 1e-3 at 1,024 × 4 (2e-3 and the 256 × 4
batch are lower; D's grid has no point below 1e-3), TIGER-text = lr 1e-3. Selection is per pooled validation; for C and D each dataset alone picks the same setting, for TIGER-text Arts picks lr 1e-3 and
Instruments its own lr 5e-4 (0.1419 vs 0.1409).
C and D enter §24.7's comparison tables at these settings (all their seeds 42 / 43 / 44 are own-setting runs).

### 24.6 Is the learning-rate gain specific to full P1a? (user, 2026-11-26; done 2026-11-29)

**Question.** P1a gains +0.0060 pooled test HR@10 at lr 2e-3; C and D lose at higher lr. Does only full P1a (item-level encoder input +
codebook-initialised embeddings) benefit? Three other models at lr 2e-3, every other setting each model's own, Arts + Instruments seed 42,
each against the same model at its default lr (5e-4 for all):

| model | item-level input | codebook init | default-lr run | lr 2e-3 run |
|---|---|---|---|---|
| P1a (reference) | yes | yes | `mfd/<D>/mfd122_mv_geoP1a` | `mfd/<D>/r24_lr2e3` |
| P1a without codebook init | yes | no | `mfd/<D>/r24_noinit` (new, lr 5e-4) | `mfd/<D>/r24_noinit_lr2e3` |
| V2-MFD (§15 / §17) | no (token-level) | yes | `mfd/<D>/mfd122_mv_geoV2` (existing; 200-epoch cap) | `mfd/<D>/r24_v2_lr2e3` (200-epoch cap) |
| MD chain decoder (§5 of `MDRQVAE_REPORT.md`) | no (token-level) | no | `baselines/<D>/md122_a05_ep500_reassign` | `baselines_tuned/<D>/md122_a05_ep500_reassign_lr2e3` |

Choices (stated, closest sound option): the chain decoder is the plain MD 1+2+2 chain control (`md122_a05_ep500_reassign`, seqrec only, the
control of §14), not the multi-view chain `mdmv122`; V2-MFD keeps its own 200-epoch cap (§18: the cap does not matter); P1a without codebook
init is P1a's exact command with `--geo none` (standard embeddings; `finetune_geo.py`'s assertion now allows `--geo none` with `--item_enc`),
and needs its own default-lr run since none existed.

**Implementation.** MFD models through `run_r24_train.sh` with model tokens `v2` (no `--item_enc`, 200 epochs) and `noinit` (`--geo none
--item_enc`); gate `r24_gate.sbatch` (dry-run diff vs round 24's P1a reference: `v2` may change model class, parameter count and epochs,
`noinit` only the parameter count; 5 real steps; the smoke run must report the intended model: codebook init installed unless `noinit`,
item-level encoder unless `v2`). Evaluation: plain K_f = 50, H200, batch 64 (`r21_eval.py`); the existing V2-MFD run is re-evaluated with the
same harness (it only had K_f 20 / 100 evals). The chain decoder goes through the baseline path (`TAG=lr2e3`, its own beam-search evaluation).
Report `tools/r24_lrspec.py` → `geo/r24_lrspec.json`: per model pooled and per-dataset validation / test HR@10 and NDCG@10 at both lrs, the
paired gain lr 2e-3 − default, **the difference in gains vs P1a per user** [(P1a 2e-3 − P1a default) − (model 2e-3 − model default), pooled
stratified bootstrap: CI > 0 = P1a benefits more], and training-curve stability (validation-loss rises, non-finite values; gradient norms for
the round-24 runs). Below the seed 43 / 44 chain in priority. Reference (P1a, from the tool): gain +0.0081 [+0.0061, +0.0102] valid, +0.0060
[+0.0039, +0.0080] test HR@10.

**Resubmission (2026-11-26).** The first MFD gates (24738040 / 41) failed in the config diff. The dry runs were correct, but the `v2` whitelist
lacked `model_config.struct_mode` (V2-MFD has no item-level encoder, so it is absent; `noinit` passed). Fixed in `tools/r24_config_diff.py`;
the MFD part was resubmitted with `PART=mfd` (gates 24785631 / 32, packs 24785634 / 41, evals 24785636–45, report 24785646, which also waits
for the baseline evals 24738035–38). The V2-MFD default-lr evals at K_f 50 had already finished (24738049 / 55).

**Results (2026-11-29; report 24785646, `geo/r24_lrspec.json`; Arts + Instruments seed 42).** HR@10 / NDCG@10, pooled; gain = lr 2e-3 − default
(paired, pooled stratified bootstrap):

| model | valid default → lr 2e-3 | test default → lr 2e-3 | test gain HR@10 | test gain NDCG@10 | Arts / Instruments test gain HR@10 |
|---|---|---|---|---|---|
| **P1a** | 0.1472 / 0.1098 → 0.1553 / 0.1136 | 0.1255 / 0.0948 → 0.1316 / 0.0979 | **+0.0060 [+0.0039, +0.0080]** | **+0.0030 [+0.0020, +0.0041]** | **+0.0079** / **+0.0036** |
| P1a without codebook init | 0.1451 / 0.1063 → 0.1397 / 0.1006 | 0.1214 / 0.0911 → 0.1156 / 0.0841 | **−0.0057 [−0.0078, −0.0036]** | **−0.0070 [−0.0082, −0.0058]** | +0.0017 (n.s.) / **−0.0153** |
| V2-MFD | 0.1453 / 0.1064 → 0.1290 / 0.0897 | 0.1217 / 0.0897 → 0.1034 / 0.0726 | **−0.0183 [−0.0205, −0.0161]** | **−0.0172 [−0.0186, −0.0159]** | **−0.0183** / **−0.0183** |
| MD chain decoder | 0.1345 / 0.0983 → 0.1091 / 0.0726 | 0.1112 / 0.0823 → 0.0869 / 0.0573 | **−0.0243 [−0.0266, −0.0220]** | **−0.0250 [−0.0265, −0.0234]** | **−0.0275** / **−0.0202** |

Difference in gains, P1a's gain − this model's gain, per user (CI > 0 = P1a benefits more):

| vs | valid HR@10 | valid NDCG@10 | test HR@10 | test NDCG@10 |
|---|---|---|---|---|
| P1a without codebook init | +0.0136 [+0.0106, +0.0164] | +0.0094 [+0.0078, +0.0111] | +0.0117 [+0.0090, +0.0145] | +0.0100 [+0.0084, +0.0116] |
| V2-MFD | +0.0244 [+0.0213, +0.0276] | +0.0205 [+0.0186, +0.0222] | +0.0243 [+0.0214, +0.0274] | +0.0202 [+0.0185, +0.0220] |
| MD chain decoder | +0.0335 [+0.0302, +0.0367] | +0.0294 [+0.0275, +0.0314] | +0.0303 [+0.0273, +0.0333] | +0.0280 [+0.0261, +0.0299] |

- **Only full P1a benefits from lr 2e-3.** Every other model loses on both splits and both metrics, and every difference in gains has CI > 0
  on both splits. Removing either part of P1a flips the gain: without codebook init −0.0057 test HR@10 (mixed by dataset: Arts +0.0017 n.s.,
  Instruments −0.0153); without the item-level input (V2-MFD) −0.0183 on both datasets. With neither (the chain decoder) −0.0243. The order
  matches §24.4: C and D also lose at higher lr.
- **The two parts matter more at the higher lr.** At the default lr, codebook init is worth +0.0041 test HR@10 (P1a 0.1255 vs no-init 0.1214)
  and the item-level input +0.0038 (vs V2-MFD 0.1217). At lr 2e-3 the gaps are +0.0160 and +0.0282.
- **Stability.** No non-finite loss or gradient norm in any run, and validation-loss rises are ≤ 0.015 everywhere. Gradient spikes are much
  larger without the full design: P1a lr 2e-3 max norm 6.1 / 7.8 (Arts / Instruments), no-init lr 2e-3 187 / 1,321, V2-MFD lr 2e-3 30 / 2,468.
  In V2-MFD Instruments the median norm also grows (2.2 → 8.2 from the first to the last third). At the default lr, no-init stays ≤ 3.1.
- **The loss does not track the metric.** No-init (Arts 2.204 vs 2.252, Instruments 2.045 vs 2.067) and the chain decoder (1.406 vs 1.488,
  1.295 vs 1.352) reach a *lower* best validation loss at lr 2e-3 but lower HR@10. The lr 2e-3 chain runs used their full 200-epoch cosine
  schedule (own setting; the default-lr runs stopped at 186 / 193).
- **Caveat.** One seed (42), Arts + Instruments; the default-lr no-init run is new, the others are existing runs.

#### 24.6.1 All three datasets, seed 42 (2026-11-30; report 25143522, `geo/r24_lrspec.json`; the two-dataset version is `geo/r24_lrspec_2ds.json`)

Games added for the three other models (jobs in `round24_jobs.txt`, 2026-11-29): P1a without codebook init at lr 5e-4 and 2e-3 and V2-MFD
at lr 2e-3 through `run_r24_train.sh` (gate 25143511, pack 25143512, evals 25143515–17); V2-MFD's existing Games run evaluated at K_f 50
(25143518); MD chain lr 2e-3 through the baseline path (gate 25143519, pack 25143520, eval 25143521); the chain's default run existed.
All Games runs: no non-finite loss or gradient norm, largest epoch-to-epoch validation-loss rise ≤ 0.0083.

HR@10 / NDCG@10 at the default lr → lr 2e-3 (Arts and Instruments as in §24.6):

| model | Games valid | Games test | Games test gain HR@10 | Games test gain NDCG@10 |
|---|---|---|---|---|
| P1a | 0.1138 / 0.0603 → 0.1134 / 0.0604 | 0.1009 / 0.0533 → 0.1019 / 0.0541 | +0.0010 [−0.0011, +0.0033] | +0.0008 [−0.0004, +0.0020] |
| P1a without codebook init | 0.1107 / 0.0579 → 0.0802 / 0.0417 | 0.0977 / 0.0515 → 0.0703 / 0.0359 | **−0.0274 [−0.0298, −0.0247]** | **−0.0156 [−0.0170, −0.0141]** |
| V2-MFD | 0.1098 / 0.0577 → 0.1124 / 0.0593 | 0.0938 / 0.0488 → 0.0983 / 0.0514 | **+0.0044 [+0.0022, +0.0068]** | **+0.0026 [+0.0014, +0.0038]** |
| MD chain decoder | 0.1045 / 0.0546 → 0.0579 / 0.0302 | 0.0885 / 0.0468 → 0.0501 / 0.0253 | **−0.0383 [−0.0408, −0.0357]** | **−0.0215 [−0.0230, −0.0199]** |

Pooled over Arts + Instruments + Games (stratified paired bootstrap), test (validation in brackets after it):

| model | test pooled default → lr 2e-3 | gain HR@10 test | gain NDCG@10 test | gain HR@10 valid | **P1a's gain − this gain, HR@10 test / valid** | NDCG@10 test / valid |
|---|---|---|---|---|---|---|
| **P1a** | 0.1128 / 0.0733 → 0.1162 / 0.0752 | **+0.0034 [+0.0018, +0.0050]** | **+0.0019 [+0.0011, +0.0026]** | **+0.0038 [+0.0022, +0.0054]** | – | – |
| P1a without codebook init | 0.1091 / 0.0706 → 0.0921 / 0.0592 | −0.0169 [−0.0186, −0.0153] | −0.0114 [−0.0124, −0.0105] | −0.0184 [−0.0202, −0.0169] | **+0.0204 [+0.0181, +0.0228] / +0.0222 [+0.0199, +0.0246]** | +0.0133 / +0.0130 |
| V2-MFD | 0.1073 / 0.0685 → 0.1007 / 0.0616 | −0.0065 [−0.0082, −0.0049] | −0.0069 [−0.0079, −0.0061] | −0.0065 [−0.0083, −0.0048] | **+0.0100 [+0.0078, +0.0121] / +0.0103 [+0.0081, +0.0126]** | +0.0088 / +0.0091 |
| MD chain decoder | 0.0994 / 0.0639 → 0.0679 / 0.0407 | −0.0316 [−0.0332, −0.0299] | −0.0232 [−0.0243, −0.0221] | −0.0364 [−0.0383, −0.0345] | **+0.0350 [+0.0326, +0.0373] / +0.0401 [+0.0377, +0.0425]** | +0.0250 / +0.0269 |

(All "P1a's gain − this gain" CIs are above 0, on both splits and both metrics.)

Pre-clipping gradient norm, logged every 50 optimizer steps (HF `log_history`, the same sampling for all models; max / median; clipping
threshold 1.0 everywhere). Every-step maxima, where every step is logged (`grad_norms.json`, round-24 runs only), in brackets:

| model | lr | Arts | Instruments | Games |
|---|---|---|---|---|
| P1a | 5e-4 | 6.2 / 2.66 | 6.4 / 2.43 | 5.8 / 2.27 |
| P1a | 2e-3 | 5.0 / 1.64 (6.1) | 5.9 / 1.28 (7.8) | 5.3 / 1.64 (6.7) |
| P1a without codebook init | 5e-4 | 2.6 / 2.05 (2.9) | 2.1 / 1.74 (3.1) | 2.3 / 1.84 (2.7) |
| P1a without codebook init | 2e-3 | 22.9 / 1.49 (187) | 74.9 / 1.30 (1,321) | 316.5 / 1.48 (773) |
| V2-MFD | 5e-4 | 5.8 / 2.87 | 7.2 / 2.64 | 5.5 / 2.35 |
| V2-MFD | 2e-3 | 30.2 / 2.06 (30) | 285.7 / 3.61 (2,468) | 5.5 / 1.57 (7.9) |
| MD chain decoder | 5e-4 | 3.1 / 2.22 | 2.4 / 1.86 | 6.7 / 1.95 |
| MD chain decoder | 2e-3 | 56.0 / 1.91 | 234.2 / 2.46 | 2,398 / 3.94 |

Figure: `mmgen_runs/geo/r24_lrspec_gradnorm_Arts.png` (data `…_Arts.csv`): logged gradient norm over the run (fraction of its steps),
the four models at lr 2e-3 on Arts, log scale.

- **The conclusion of §24.6 holds on three datasets.** Pooled over Arts, Instruments and Games, only full P1a gains from lr 2e-3
  (+0.0034 test HR@10). Every other model loses, and P1a's gain exceeds each other model's gain (all CIs > 0 on both splits and both
  metrics).
- **Exception: V2-MFD gains on Games** (+0.0044 test HR@10, +0.0026 NDCG@10, both CIs > 0; validation +0.0026). It loses 0.018 on Arts
  and Instruments. Even at lr 2e-3 it stays below P1a on Games (test 0.0983 vs P1a 0.1009 / M 0.1019). It is also the one model whose
  Games run at lr 2e-3 has no gradient spikes (max 5.5, like P1a).
- **P1a's own gain is small on Games** (+0.0010 test HR@10, CI includes 0; validation −0.0003). Its pooled gain comes from Arts and
  Instruments.
- **Without codebook init, Games loses most** (−0.0274), larger than Instruments (−0.0153); Arts stays flat (+0.0017, n.s.). The chain
  decoder also loses most on Games (−0.0383).
- **Gradient spikes track the losses.** At lr 2e-3, every run that loses has logged spikes 15–600× above its median: no-init on all three
  datasets, V2-MFD on Arts / Instruments, the chain everywhere. Full P1a stays at max 5–8 on every dataset, as at lr 5e-4. The medians
  do not separate the models (1.3–3.9). In the figure, P1a and V2-MFD start alike; no-init and the chain start near 0.3, below the
  clipping threshold, and spike from 15–35% of the run on.

### 24.7 Main method: P1a (lr 2e-3), reproduction (decision 2026-11-29)

**The main method is P1a at learning rate 2e-3** ("M"). Everything else is §19: codebook-initialised code embeddings, item-level
encoder input, multi-view history, MFD two-branch decoder, dropout 0.1, K_f = 50, plain full-view inference. **§19 (P1a at lr 5e-4)
is now the previous main method and an ablation.** Basis: over 3 datasets × 3 seeds M beats C on test (§24.1.4), and the lr gain is
specific to the full design (§24.6). Exploratory status as before: the comparison is on test, and on validation the gap to C is not
significant (below).

#### 24.7.1 Code

| what | value |
|---|---|
| training code | `macrec/finetune_r24.py` (wraps `finetune_geo.py`, P1a's entry; VAR `lr2e3` changes only `--learning_rate`) via `sbatch/r24/run_r24_train.sh VAR=lr2e3`. Commits: seed 42 Arts / Instruments `480faac` (pack 24386742), Games `34ec18c` (pack 24714179), seeds 43 / 44 `3f246ff` (packs 24729600 / 24729609). `git diff 480faac 3f246ff -- macrec/ sbatch/r24/run_r24_train.sh` only relaxes two assertions, adds smoke-run logging fields and new VAR tokens (`lr3e3`, `lr4e3`, `v2`, `noinit`) that `lr2e3` does not use: the training path is identical |
| config gate | the dry run of `run_r24_train.sh VAR=P1aref` equals round 21's P1a dry run except the base-model path (an identical copy of `config/ckpt`); `lr2e3` differs from it only in the learning rate (`tools/r24_config_diff.py`); 5 real optimizer steps before every pack (`r24_gate.sbatch`) |
| evaluation code | `macrec/r21_eval.py` via `sbatch/r22/r22_run.sbatch STEP=eval` (plain K_f = 50 + 1c + f diagnostics), H200, batch 64 |
| frozen copy | every job copies `macrec/*.py` to `$TMPDIR` at start and prints the commit in its log |
| checkpoints | `mmgen_runs/mfd/<D>/r24_lr2e3/seed<S>/model.safetensors` (baked best checkpoint, P1a's layout) |

Data and SIDs: §19.2 (locked v1 1+2+2 index and tokenizer, hashes there). Model: §19.3 (8.9M parameters on Arts). Training data per
epoch: §19.4. Retraining is not bit-reproducible (§19.1); the seeds give the spread.

#### 24.7.2 Hyperparameters (all; changed from §19.5 in bold)

| | value |
|---|---|
| batch | 256 per device × gradient accumulation 4 = 1,024, one GPU (HF 4.47 sums the 4 micro-batch losses, §6 gotcha) |
| optimizer | AdamW (`adamw_torch`; β 0.9 / 0.999, ε 1e-8), fp32 |
| learning rate | **2e-3** (P1a: 5e-4), cosine decay over the 400-epoch layout, warmup ratio 0.01 |
| weight decay | 0.01 |
| dropout | 0.1 |
| epoch cap | 400; early stopping on validation loss, patience 10; best checkpoint = lowest validation loss |
| gradient clipping | max_grad_norm 1.0; clipped on 99.8–100% of steps (pre-clip median 1.27–1.71, vs P1a 2.4–2.7) |
| evaluation / saving | every epoch, `save_total_limit` 1 |
| seed | 42 / 43 / 44 (`--seed`) |
| other | history ≤ 20, `--prompt_num 4`, 2 dataloader workers, `--logging_step 50` |
| inference | K_f = 50 by log P(f); score = 1 · log P(f) + 0.5 · log P(t1, t2 \| f) + 0.5 · log P(i1, i2 \| f), exact over the catalog items under the kept f codes; 3 decoder passes; batch 64 |

#### 24.7.3 Commands

```bash
# 0. gate (r24_check + dry runs of P1aref and lr2e3 + config diff + 5 real optimizer steps)
sbatch --export=ALL,D=<D>,VARS="lr2e3" sbatch/r24/r24_gate.sbatch
# 1. training (packed; entries <D>:<VAR>[:<SEED>])
sbatch --dependency=afterok:<gate> --export=ALL,RUNS="<D>:lr2e3:<S>" sbatch/r24/pack_r24_train.sbatch
#    = per run, inside the container, in a frozen copy of macrec/ (sbatch/r24/run_r24_train.sh D=<D> VAR=lr2e3 SEED=<S>):
torchrun --nproc_per_node=1 finetune_r24.py --geo codebook --item_enc --mfd \
  --geo_ckpt /scratch/yw8866/mmgen_runs/md/sids/v1/<D>/1+2+2/tokenizer.pth --geo_report <OUT>/geo_init.json --model_class plain \
  --stats_file <OUT>/train_stats.json --dataloader_num_workers 2 --run_config_file <OUT>/run_config.json \
  --seed <S> --data_path /scratch/yw8866/mmgen_runs/data --dataset <D> --output_dir <OUT> --base_model <OUT>/base_model \
  --per_device_batch_size 256 --gradient_accumulation_steps 4 --learning_rate 2e-3 --epochs 400 --weight_decay 0.01 \
  --save_and_eval_strategy epoch --logging_step 50 --max_his_len 20 --prompt_num 4 --patient 10 \
  --index_file .index_md122_a05_ep500_reassign.json --image_index_file .index_md122_a05_ep500_reassign.json \
  --tasks seqrec_mv --valid_task seqrec
#    <OUT> = /scratch/yw8866/mmgen_runs/mfd/<D>/r24_lr2e3/seed<S>; <OUT>/base_model = a copy of config/ckpt (values unchanged)
# 2. evaluation (plain K_f = 50, + 1c, f diagnostics), H200
sbatch --time=02:00:00 --export=ALL,D=<D>,RUN=r24_lr2e3,SEED=<S>,STEP=eval sbatch/r22/r22_run.sbatch
python -u r21_eval.py --ckpt_path <OUT> --data_path /scratch/yw8866/mmgen_runs/data --dataset <D> \
  --index_file .index_md122_a05_ep500_reassign.json --image_index_file .index_md122_a05_ep500_reassign.json \
  --max_his_len 20 --test_batch_size 64 --tasks seqrec_mv --prompt_num 4 --out_dir <OUT>/r21_eval
# 3. tables: 3 x 3 vs C, D, P1a (+ 1c)
sbatch --export=ALL,TOOL="r24_main.py" sbatch/r21/r21_tool.sbatch        # -> mmgen_runs/geo/r24_main.json
```

#### 24.7.4 Training per run

| dataset | seed | epochs run | best epoch | best step | steps run | steps / epoch | best validation loss | wall (packed) | clipped share |
|---|---|---|---|---|---|---|---|---|---|
| Arts | 42 | 49 | 39 | 12,324 | 15,484 | 316 | 2.2039 | 1.03 h H100 | 0.999 |
| Arts | 43 | 39 | 29 | 9,164 | 12,324 | 316 | 2.2110 | 1.60 h A100 | 0.999 |
| Arts | 44 | 43 | 33 | 10,428 | 13,588 | 316 | 2.2130 | 1.69 h A100 | 0.998 |
| Instruments | 42 | 38 | 28 | 6,944 | 9,424 | 248 | 2.0230 | 0.70 h H100 | 1.000 |
| Instruments | 43 | 43 | 33 | 8,184 | 10,664 | 248 | 2.0188 | 1.43 h A100 | 1.000 |
| Instruments | 44 | 45 | 35 | 8,680 | 11,160 | 248 | 2.0178 | 0.80 h A100 | 1.000 |
| Games | 42 | 59 | 49 | 35,427 | 42,657 | 723 | 2.1412 | 2.13 h A100 | 1.000 |
| Games | 43 | 59 | 49 | 35,427 | 42,657 | 723 | 2.1416 | 2.93 h A100 | 1.000 |
| Games | 44 | 57 | 47 | 33,981 | 41,211 | 723 | 2.1443 | 2.02 h A100 | 1.000 |

M stops earlier than P1a (seed 42 steps run: Arts 15,484 vs 20,856, Instruments 9,424 vs 14,136, Games 42,657 vs 54,225), i.e.
0.35–0.39× C's optimizer steps (§19.9: C 39,960 / 26,622 / 111,750). Wall times are packed with other trainings on the same GPU.

#### 24.7.5 Results, 3 datasets × 3 seeds (`tools/r24_main.py` → `geo/r24_main.json`, job 25142918)

Seed 42, all metrics (plain K_f = 50; ms/user on H200, batch 64):

| dataset | split | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | f recall@50 | f top-1 | ms/user |
|---|---|---|---|---|---|---|---|---|---|
| Arts | valid | 0.0723 | 0.1171 | 0.1506 | 0.0956 | 0.1064 | 0.6605 | 0.1342 | 10.0 |
| Arts | test | 0.0668 | 0.1038 | 0.1307 | 0.0858 | 0.0944 | 0.6344 | 0.1215 | 10.1 |
| Instruments | valid | 0.0909 | 0.1349 | 0.1613 | 0.1144 | 0.1229 | 0.6137 | 0.1245 | 8.0 |
| Instruments | test | 0.0804 | 0.1089 | 0.1327 | 0.0947 | 0.1023 | 0.5910 | 0.1057 | 8.1 |
| Games | valid | 0.0219 | 0.0728 | 0.1134 | 0.0474 | 0.0604 | 0.7210 | 0.0854 | 10.2 |
| Games | test | 0.0205 | 0.0635 | 0.1019 | 0.0418 | 0.0541 | 0.7132 | 0.0827 | 10.2 |

HR@10 / NDCG@10, mean ± std over seeds 42 / 43 / 44 (per seed in `geo/r24_main.json`; C and D = merged lists at their own,
validation-selected settings, §24.4):

| model | split | Arts | Instruments | Games |
|---|---|---|---|---|
| **M (P1a lr 2e-3)** | valid | 0.1465 ± .0041 / 0.1048 ± .0018 | 0.1616 ± .0013 / 0.1225 ± .0011 | 0.1138 ± .0003 / 0.0606 ± .0004 |
| P1a (lr 5e-4) | valid | 0.1399 ± .0020 / 0.1013 | 0.1562 ± .0015 / 0.1204 | 0.1123 ± .0016 / 0.0600 |
| C | valid | 0.1453 ± .0014 / 0.1025 | 0.1594 ± .0004 / 0.1208 | 0.1146 ± .0011 / 0.0611 |
| D | valid | 0.1441 ± .0029 / 0.1016 | 0.1588 ± .0006 / 0.1201 | 0.1156 ± .0009 / 0.0618 |
| **M (P1a lr 2e-3)** | test | **0.1289 ± .0016 / 0.0937 ± .0010** | **0.1325 ± .0002 / 0.1020 ± .0003** | **0.1023 ± .0006 / 0.0538 ± .0008** |
| P1a (lr 5e-4) | test | 0.1233 ± .0006 / 0.0909 | 0.1294 ± .0002 / 0.1010 | 0.1004 ± .0004 / 0.0531 |
| C | test | 0.1262 ± .0012 / 0.0898 | 0.1310 ± .0012 / 0.1006 | 0.1007 ± .0008 / 0.0537 |
| D | test | 0.1255 ± .0027 / 0.0893 | 0.1310 ± .0009 / 0.1011 | 0.1020 ± .0019 / 0.0539 |

Per seed, test HR@10 of M: Arts 0.1307 / 0.1276 / 0.1284, Instruments 0.1327 / 0.1324 / 0.1325, Games 0.1019 / 0.1019 / 0.1030.

**Pooled paired bootstrap** over the three datasets (stratified; per seed, then pooled over seeds = per-user difference averaged over
the 3 seeds):

| M minus | split | HR@10 s42 / s43 / s44 | **HR@10 pooled over seeds** | NDCG@10 s42 / s43 / s44 | **NDCG@10 pooled over seeds** |
|---|---|---|---|---|---|
| C | test | +0.0018 / +0.0012 / +0.0028 | **+0.0019 [+0.0007, +0.0030]** | +0.0017 / +0.0005 / +0.0019 | **+0.0013 [+0.0007, +0.0020]** |
| D | test | +0.0010 / +0.0008 / +0.0024 | **+0.0014 [+0.0002, +0.0025]** | +0.0010 / +0.0007 / +0.0022 | **+0.0013 [+0.0006, +0.0020]** |
| P1a (lr 5e-4) | test | +0.0034 / +0.0025 / +0.0035 | **+0.0032 [+0.0023, +0.0041]** | +0.0019 / +0.0006 / +0.0015 | **+0.0013 [+0.0008, +0.0018]** |
| C | valid | +0.0007 / −0.0004 / +0.0008 | +0.0004 [−0.0009, +0.0016] | +0.0008 / −0.0000 / +0.0014 | +0.0007 [+0.0000, +0.0015] |
| D | valid | +0.0003 / −0.0006 / +0.0012 | +0.0003 [−0.0009, +0.0015] | +0.0003 / +0.0003 / +0.0016 | +0.0008 [+0.0000, +0.0015] |
| P1a (lr 5e-4) | valid | +0.0038 / +0.0038 / +0.0034 | **+0.0037 [+0.0026, +0.0046]** | +0.0018 / +0.0015 / +0.0017 | **+0.0017 [+0.0012, +0.0022]** |

- **M beats both C and D on test, pooled over 3 datasets × 3 seeds, on HR@10 and NDCG@10 (all four CIs > 0).** The D comparison is
  new (paired test, same format as C; D's per-user ranks rebuilt from its saved beams and checked against its results files).
- **Per dataset and seed (test HR@10), no CI below 0 against C.** Against D, one per-dataset-seed CI is below 0 on NDCG@10:
  Games s43 −0.0021 [−0.0033, −0.0007]. Games s43 HR@10 is −0.0020 [−0.0045, +0.0005]; D's Games s43 is its best seed (0.1040).
- **Validation is not significant against C or D** (HR@10 +0.0004 / +0.0003, NDCG@10 lower bounds at 0.0000). Games validation
  is below both on all 3 seeds (M 0.1138 vs C 0.1146 / D 0.1156). The test win is clear; the validation picture is a tie.
- M beats P1a on both splits and both metrics.

**Latency.** The learning rate does not change the model, only its weights, so inference cost is §23's P1a at K_f 50. Check
(Arts, H200): P1a-opt on the lr 2e-3 checkpoint, same harness and job as on P1a's (jobs 25143528 / 25143531,
`timing/r23/Arts/time_r24_main.json`): first, P1a-opt equals the reference evaluation on 4,096 test users of the lr 2e-3 checkpoint
(same f selection, candidates and target ranks for every user, top-10 match 1.0, max score difference 1.3e-5; job 25143528). Then the
timing, ms/user, 3 repeats, same job and GPU:

| checkpoint | batch 1 | batch 64 | test HR@10 recomputed (batch 64) |
|---|---|---|---|
| P1a (lr 5e-4) | 13.71 ± 0.02 | 2.473 | 0.1227 (= reported) |
| **M (lr 2e-3)** | **13.73 ± 0.01** | **2.482** | 0.1307 (= reported) |

The same within 0.4%, so **§23's latency results carry over unchanged to the main method** (P1a-opt K_f 50 vs C-fast: 7.3–8.5×
faster at batch 1, 21–26× at batch 64). The plain evaluator's ms/user is the same as P1a's (Arts 10.0–10.2 vs §19.7's
10.1, Instruments 8.0–8.1 vs 8.0, Games 10.2–10.3 vs 10.2).

### 24.8 Earlier P1a extensions re-tested at lr 2e-3 (2026-11-29)

These were tested on P1a at lr 5e-4. Each keeps its own settings except lr = 2e-3. The reference is M = P1a lr 2e-3 (§24.7).

#### 24.8.1 4a, no training: 1c on the 9 lr 2e-3 checkpoints

1c = test-time view ensemble in the f term (§19.7): f term = log P_full(f) + α_text log P_text(f) + α_image log P_image(f), with
α, w_t, w_i chosen on each seed's own validation (round 21's grid at K_f = 50: w ∈ {.25, .5, .75, 1}², α ∈ {0, .25, .5, 1}² minus
(0, 0)), applied once to test. It is computed by every `r21_eval` run, so no new job beyond the report (`tools/r24_main.py`,
25142918).

| model | split | Arts | Instruments | Games |
|---|---|---|---|---|
| M | test | 0.1289 / 0.0937 | 0.1325 / 0.1020 | 0.1023 / 0.0538 |
| **M + 1c** | test | 0.1300 ± .0019 / 0.0943 | 0.1326 ± .0007 / 0.1020 | 0.1015 ± .0010 / 0.0540 |
| M + 1c | valid | 0.1480 / 0.1057 | 0.1623 / 0.1226 | 0.1149 / 0.0611 |

Pooled over 3 datasets × 3 seeds:

| contrast | split | HR@10 | NDCG@10 |
|---|---|---|---|
| M + 1c − M | test | −0.0001 [−0.0006, +0.0004] | **+0.0003 [+0.0001, +0.0005]** |
| M + 1c − M | valid (selection split) | **+0.0011 [+0.0006, +0.0017]** | **+0.0005 [+0.0003, +0.0007]** |
| M + 1c − C | test | **+0.0018 [+0.0007, +0.0030]** | **+0.0016 [+0.0010, +0.0023]** |
| M + 1c − C | valid (selection split) | +0.0015 [+0.0002, +0.0027] | +0.0012 [+0.0005, +0.0019] |

- **1c adds nothing on test HR@10 at lr 2e-3** (−0.0001) and +0.0003 NDCG@10. At lr 5e-4 it added +0.0013 to +0.0023 test HR@10 on
  Instruments / Arts (§20). Per dataset: Arts +0.0011 test HR@10 (seed 42 CI > 0), Instruments +0.0001, Games −0.0008 (seed 42
  −0.0015, CI < 0).
- The validation gains are measured on the split that chose α, so they are optimistic. M + 1c − C on validation is therefore not
  a clean result, even though both CIs are above 0.
- α is again unstable across seeds (Arts .25/.25, .25/0, .25/0; Instruments .25/.5, 0/.25, .5/0; Games 0/.25, .25/.25, .25/0).
- **Decision for the main method: plain (no 1c).** 1c stays an inference option (2 extra encoder + f passes).

#### 24.8.2 4b, training: A01, C033, E9k4 at lr 2e-3 (done 2026-12-01: none qualifies)

| run | method (own settings) | batch / accumulation | entry |
|---|---|---|---|
| `r24_A01_lr2e3` | A01 = grouped views + ensemble-teacher KL, β = 0.1 (§21) | 341 pairs × 3 views, **1 micro-batch** | `run_r21_train.sh VAR=A01_lr2e3` |
| `r24_C033_lr2e3` | C033 = item-level random views, p_full = 1/3 (§21) | 256 × 4 | `run_r21_train.sh VAR=C033_lr2e3` |
| `r24_E9k4_lr2e3` | E9k4 = A01 + mixture of 4 softmaxes at the f step (§22.9) | 341 × 3, 1 micro-batch | `run_r22_train.sh VAR=E9k4_lr2e3` |

- **Implementation.** A `_lr2e3` suffix on the method's VAR sets `--learning_rate 2e-3`; the run is named `r24_<VAR>_lr2e3`.
  Without the suffix, every command, name and path is unchanged. `run_r21_train.sh` also gained `SMOKE=1` (as `run_r22_train.sh`).
- **Gate** (`r24_retest_gate.sbatch`, per dataset):
  - dry runs of the method's own command and of the `_lr2e3` command;
  - `tools/r24_retest_diff.py`: only the learning rate may differ, 5e-4 → 2e-3;
  - 5 real optimizer steps of the exact command (`smoke.json` must be ok, with learning rate 2e-3);
  - the method checks are the existing round-21 / 22 ones (model code unchanged).
- **Evaluation:** plain K_f = 50 (`r21_eval`) and the fdump for the E6 split, on H200.
- **Report:** `tools/r24_report.py`, now with paired CIs vs M as well as vs P1a and C, M's E6 split, and both runs' clip fractions.
- **Clipping regime.** A01 / E9k4 use a single micro-batch, so they are in a different clipping regime from M (§21.2: at lr 5e-4
  A01 was clipped on 12–14% of steps vs P1a's 100%). Their clip fraction is reported next to M's (99.8–100%).
- **Chaining** (`r24_retest_stage.sbatch`):
  - STAGE start (25143523): the six screen runs on Arts + Instruments seed 42 (gates 25143527 / 29, packs 25143532 r21 /
    25143543 r22, evals + fdumps 25143533–47);
  - STAGE screen (25143549, `r24_report.py --stage retest`): a re-test qualifies when its pooled validation HR@10 is above M's;
  - qualifying runs → Games seed 42 → seeds 43 / 44 on all three datasets → `tools/r24_main.py --model r24_<VAR>_lr2e3`
    (3 × 3, pooled bootstrap vs M and C).
  - No promotion call.

**Results (STAGE screen 25143549, 2026-12-01; `geo/r24_stage_retest.json`, log `logs/mmgen_r24_rstage_25143549.out`).** No re-test beats M
on pooled Arts + Instruments seed-42 validation, so nothing was chained (no Games, no seeds 43 / 44, no 3 × 3 tables).

Pooled Arts + Instruments, seed 42 (paired stratified bootstrap; M = P1a lr 2e-3, valid HR@10 0.1553, test 0.1316):

| run | valid HR@10 | − M valid HR@10 | − M valid NDCG@10 | test HR@10 | − M test HR@10 | − M test NDCG@10 | − C test HR@10 | − C test NDCG@10 | qualifies |
|---|---|---|---|---|---|---|---|---|---|
| A01 lr 2e-3 | 0.1514 | −0.0039 [−0.0059, −0.0018] | −0.0013 [−0.0025, −0.0002] | 0.1290 | −0.0025 [−0.0045, −0.0003] | −0.0009 [−0.0020, +0.0002] | +0.0008 [−0.0015, +0.0031] | +0.0029 [+0.0016, +0.0042] | no |
| C033 lr 2e-3 | 0.1541 | −0.0012 [−0.0034, +0.0009] | −0.0006 [−0.0018, +0.0005] | 0.1310 | −0.0005 [−0.0025, +0.0015] | +0.0000 [−0.0011, +0.0011] | +0.0029 [+0.0008, +0.0051] | +0.0038 [+0.0026, +0.0051] | no |
| E9k4 lr 2e-3 | 0.1516 | −0.0037 [−0.0059, −0.0015] | −0.0014 [−0.0025, −0.0002] | 0.1314 | −0.0002 [−0.0023, +0.0020] | −0.0002 [−0.0014, +0.0009] | +0.0032 [+0.0008, +0.0055] | +0.0036 [+0.0023, +0.0049] | no |

Per dataset, seed 42, HR@10 / NDCG@10 and difference to M (CI):

| run | dataset | valid | − M valid HR | test | − M test HR | − M test NDCG |
|---|---|---|---|---|---|---|
| A01 lr 2e-3 | Arts | 0.1444 / 0.1044 | −0.0062 [−0.0093, −0.0032] | 0.1277 / 0.0935 | −0.0029 [−0.0060, −0.0000] | −0.0009 [−0.0025, +0.0006] |
| A01 lr 2e-3 | Instruments | 0.1604 / 0.1225 | −0.0009 [−0.0040, +0.0021] | 0.1307 / 0.1014 | −0.0020 [−0.0050, +0.0009] | −0.0009 [−0.0025, +0.0006] |
| C033 lr 2e-3 | Arts | 0.1468 / 0.1045 | −0.0039 [−0.0067, −0.0011] | 0.1301 / 0.0946 | −0.0005 [−0.0034, +0.0023] | +0.0002 [−0.0014, +0.0018] |
| C033 lr 2e-3 | Instruments | 0.1636 / 0.1240 | +0.0023 [−0.0005, +0.0050] | 0.1322 / 0.1022 | −0.0005 [−0.0032, +0.0022] | −0.0001 [−0.0016, +0.0012] |
| E9k4 lr 2e-3 | Arts | 0.1451 / 0.1047 | −0.0055 [−0.0086, −0.0025] | 0.1300 / 0.0942 | −0.0006 [−0.0037, +0.0022] | −0.0002 [−0.0019, +0.0013] |
| E9k4 lr 2e-3 | Instruments | 0.1600 / 0.1218 | −0.0013 [−0.0043, +0.0019] | 0.1331 / 0.1021 | +0.0004 [−0.0025, +0.0034] | −0.0002 [−0.0018, +0.0014] |

- **E6 split (test HR@10; repeat-f share Arts 0.190, Instruments 0.127).** Every re-test sits within ±0.004 of M on both buckets:
  Arts repeat-f A01 / C033 / E9k4 0.3774 / 0.3767 / 0.3776 vs M 0.3779, new-f 0.0693 / 0.0724 / 0.0721 vs M 0.0728; Instruments repeat-f
  0.3764 / 0.3773 / 0.3732 vs M 0.3755, new-f 0.0949 / 0.0965 / 0.0982 vs M 0.0973. A01's test deficit is on new-f users (Arts −0.0035,
  Instruments −0.0024), as in §22.6. C − model on new-f users is ≤ +0.0006 for all three (M −0.0029 / −0.0024).
- **Clipping (pre-clip grad norm, max_grad_norm 1.0).** A01 1.9% (Arts) / 4.1% (Instruments) of steps clipped, median 0.51 / 0.39; E9k4
  2.0% / 4.3%, median 0.45 / 0.36; C033 99.9% / 100%, median 1.62 / 1.27; M 99.9% (Arts median 1.64). At lr 2e-3 the single-micro-batch
  methods are clipped on even fewer steps than at lr 5e-4 (12–14%, §21.2) — a different regime from M, as before.
- **Stability.** No non-finite loss or gradient norm in any run; max grad norm 1.6–2.3 (A01 / E9k4) and 6.0–8.9 (C033, M 6.1); best epoch
  58 / 48 (A01, E9k4: Arts / Instruments), 36 / 33 (C033); every run early-stopped 10 epochs after its best, last − best eval loss 0.013–0.020.
- **Reading.** At lr 2e-3 the round-21 / 22 additions no longer add anything on top of the plain lr 2e-3 model: on validation all three are
  below M (A01 and E9k4 with CI < 0), and on test C033 and E9k4 tie M while A01 is below it. Their previous gains over P1a (lr 5e-4) are
  reproduced against P1a (+0.004 to +0.007 valid) but are absorbed by the learning-rate change. C033 and E9k4 beat C on pooled test
  (CI > 0) just as M does. No promotion call.

## 25. Round 25: widen M's lead (optimisation-side search on P1a, E9k4 lr search, merged train + eval pipeline)

> **Status (2026-12-14): F = r25_sel__ema999hr; 3 × 3 main table (§25.8): F − C test HR@10 +0.0060, NDCG@10 +0.0041, F − D +0.0055 / +0.0041 (all CI > 0); C + EMA gains ≈ 0 on test (§25.6, Games pending); ablations under F running (§25.7); 1c on F +0.0007 (§25.9).** Earlier: **(2026-12-10): T1–T4 done (seed 42, 3 datasets; §25.2–25.4). EMA 0.999 + validation-HR@10 checkpoint = best: pooled valid +0.0050, test +0.0047 vs M, +0.0065 vs C (all CI > 0). Combination (ema999hr + cos100 + bs2048 lr 3e-3 + β2 0.98) gated and packed by STAGE t; STAGE best → seeds 43 / 44 chained. E1: Arts lr 3e-3 eval OOM (4 evals on one GPU) → re-evaluated alone, STAGE e1 re-run.** Gate history (2026-12-06 … 12-08): three gate failures, all in the gate itself (prediction_loss_only pin, EMA-loss noise in the 12-epoch simulation, reload check on the untrained smoke model at near-ties); see §25.0. Jobs: `mmgen_runs/logs/round25_jobs.txt`.

Target (professor): about +0.005 test HR@10 over C on every dataset, i.e. 3-seed means of about Arts 0.131, Instruments 0.136, Games 0.105
(M now 0.1289 / 0.1325 / 0.1023). The architecture stays P1a; this round searches training and selection choices around M (= P1a at lr
2e-3, §24.7). **Screening now uses all three datasets:** every screen runs Arts, Instruments and Games at seed 42 and decides on POOLED
3-dataset validation HR@10; M's pooled seed-42 validation HR@10 is the bar. Rules unchanged (locked v1 1+2+2 SIDs, select on validation,
test once per selected config, K_f 50 plain full view, dependency chains, gate with 5 real steps before every pack). Baseline-fairness log:
for each general training technique (checkpoint rule, EMA, schedule) the section says whether C's pipeline could use it as well.

### 25.0 Pipeline

**Change: train and evaluate in the same job (adopted).** Until round 24 a pack trained runs on an A100 / H100 and each run then waited
for its own H200 evaluation job (r21_eval + fdump), which in rounds 22–24 often queued for hours behind the account's H200 limit
(`QOSGrpGRES`). Now `sbatch/r25/pack_r25.sbatch` trains every run and, as soon as that run finishes, evaluates it on the same GPU with
`sbatch/r25/run_r25_eval.sh`, which issues exactly r22_run.sbatch's `eval` and `fdump` commands (macrec/r21_eval.py valid + test at K_f
50, plain + 1c, f diagnostics; macrec/r22_e4_first.py for the E6 split; batch 64). The other runs of the pack keep the GPU busy while one
evaluates. Latency is never taken from these evaluations (ms/user in their eval.json is from a shared, non-H200 GPU); timing stays in
separate H200 jobs (`sbatch/r23/r23_job.sbatch`).
- **Identity check** (`sbatch/r25/r25_check.sbatch` + `macrec/r25_check.py`, on an A100 and on an H100): the merged evaluation of M
  (Arts seed 42, `mfd/Arts/r24_lr2e3/seed42`) must reproduce the standalone H200 evaluation exactly (every rank tensor of valid / test plain,
  1c and f ranks, the chosen 1c config, every metric). **Result (H100, job 25870350):** every HR@1/5/10 and NDCG@5/10 (valid and test,
  plain and 1c) identical, the chosen 1c config identical, every rank tensor identical once clamped at 10; at most 5 of 22,171 users
  have a different DEEP rank (smallest differing rank 13–302; fp32 kernel differences between GPU types), so the f-rank mean
  diagnostic can differ in the 4th decimal. The criterion is therefore "identical at ranks ≤ 10" (everything reported);
  `tools/r25_rankcmp.py`. Per-epoch selection metric: P1a-opt validation ranks == the deployment path's on all 22,171 Arts validation
  users (top-10 identical, HR@10 / NDCG@10 identical). A100 (job 25870349): same result (merged identical at ranks ≤ 10, selection metric identical).
- **Gate finding (first submission 2026-12-06, gates 25870351–53 failed, packs cancelled by dependency):** r25 Mref differed from M's dry
  run in `training_args.prediction_loss_only` (True vs False). M's own `training_args.bin` (all three datasets) says False: finetune_mfd's
  `setdefault(True)` does not reach the r24 path, and the round-25 entry's earlier import of finetune_contrastive let it through.
  finetune_r25.py now pins it to False (innermost TrainingArguments wrapper), so round 25 trains exactly as M did; the smoke check reads
  it from the live Trainer. (The field only changes what evaluation keeps in memory; eval_loss and model selection are unaffected.)
- **Gate kept** (`sbatch/r25/r25_gate.sbatch`, per dataset): dry runs, `tools/r25_config_diff.py` (r25 Mref == round 24's M dry run; each
  token changes only its own fields; E9k4 lr variants: lr only), the exact training command for 5 real optimizer steps, and
  `tools/r25_smoke_check.py` (values read from the live Trainer / optimizer / model: lr, epochs, warmup ratio, accumulation, the optimizer's
  actual AdamW betas, T5 sizes, selection options).

**Training entry** `macrec/finetune_r25.py` (runs `finetune_r24.py` unchanged; run script `sbatch/r25/run_r25_train.sh`, runs
`mfd/<D>/r25_<VAR>/`; base = M's exact command, lr 2e-3). Tokens: `sel` (T1 + T4), `cos100` (T2a), `wu05` (with cos100 = T2b), `bs2048` +
`lr3e3` (T2c), `b2098` (T2d), `dm256` / `l6` + `lr1e3` (T3a / T3b).

**T1 + T4 implementation (`sel`).**
- Every epoch: validation loss of the raw weights (HF's own eval_loss) and of each EMA (own loop with HF's semantics: sample-weighted
  mean of batch losses; equality with HF's evaluate() on the raw weights checked in the smoke run).
- **Every 2 epochs** (not every epoch: one pass = 3 weight sets × all validation users through P1a-opt, ≈ 2–4× an epoch's training time
  on a shared GPU; every 2 epochs keeps the run within one 24 h pack): validation HR@10 / NDCG@10 of the raw and both EMA weight sets at
  the main setting (K_f 50, plain, full view) through P1a-opt (exact; target ranks == deployment path, checked on M's full validation set
  in r25_check and at ≥ 0.99 on 512 users of the 5-step model in the smoke run). Ties in HR@10 broken by NDCG@10.
- EMA decays 0.999 and 0.9999 of all parameters (fp32 shadow, updated after every optimizer step with decay min(d, (1 + t) / (10 + t)),
  the usual warm-up so the random initialisation does not dominate).
- Rules (patience 10 epochs each; each rule's checkpoint is what that rule alone would have selected, i.e. its best epoch up to its own
  stopping point): `loss` (= the current rule), `hr`, `ema999loss`, `ema999hr`, `ema9999loss`, `ema9999hr`; plus `avg5` = plain average of the
  raw weights of the 5 epochs ending where the loss rule stops (= the last 5 saved checkpoints of a run that stops by the current rule).
  HF's EarlyStoppingCallback is replaced; training continues until EVERY rule has stopped. Each rule's checkpoint is baked and saved as
  its own run dir `mfd/<D>/r25_sel__<rule>/seed<S>/` and evaluated by the standard r21_eval (rules that picked the same weights share one
  evaluation). Curves: `mfd/<D>/r25_sel/seed<S>/r25_select.jsonl`; summary `r25_select.json`. The `loss` checkpoint of the T1 retrain is
  also a reproduction check of M (same command, different job).
- The smoke run of `sel` drives the whole rule machinery through 12 simulated epochs (improvements, saves, patience stops, avg5,
  summary, reload of a saved checkpoint) on 512 validation users.

**E9k4 lr variants:** `run_r22_train.sh` suffixes `_lr1e3` / `_lr3e3` (runs `r25_E9k4_lr1e3` / `_lr3e3`); Games lr 2e-3 = `r24_E9k4_lr2e3`
(round 24's naming, as the existing Arts / Instruments runs).

### 25.1 E1: E9k4 lr search (3 datasets; seeds 42 / 43 / 44 of the selected lr)

Pooled seed-42 validation HR@10: lr 1e-3 0.1324, lr 2e-3 0.1323, **lr 3e-3 0.1326 (selected)**, M 0.1336 → none beats M on validation
(no promotion). Selected lr 3e-3, 3 datasets × 3 seeds (`geo/r25_final_r25_E9k4_lr3e3.json`), pooled over seeds and datasets:
vs M valid HR@10 −0.0013 [−0.0023, −0.0002], test −0.0017 [−0.0027, −0.0007] (NDCG −0.0011 / −0.0009, CI < 0); vs C test +0.0002
[−0.0010, +0.0014], vs D test −0.0003 (ties). E9k4 stays below M at every lr tested; closed. (Arts lr 3e-3's first evaluation OOM'd
with 4 evaluations on one GPU and was re-run alone, 26252727.)

### 25.2 T1 + T4: checkpoint selection and EMA (seed 42, 3 datasets)

One retrain of M (`r25_sel`, same command) with every rule tracked; each rule's checkpoint evaluated by the merged pipeline. Pooled =
Arts + Instruments + Games; [95% CI] = pooled stratified paired bootstrap (r22_e10_report.strat_boot). M = `r24_lr2e3` seed 42; C = mql seed 42.
Report: `tools/r25_report.py` (job 26252751), stage decision `geo/r25_stage_t.json`.

| checkpoint | pooled valid HR@10 | vs M valid | pooled test HR@10 | test vs M | test vs C | test NDCG@10 vs M / vs C |
|---|---|---|---|---|---|---|
| M (r24_lr2e3) | 0.1336 | — | 0.1162 | — | +0.0018 | — |
| `loss` (= M's rule, retrain) | 0.1346 | +0.0010 [−0.0007, +0.0026] | 0.1163 | +0.0001 [−0.0014, +0.0016] | +0.0019 [+0.0002, +0.0036] | −0.0001 / +0.0016 |
| `hr` (raw weights, best valid HR@10) | 0.1334 | −0.0002 [−0.0018, +0.0014] | 0.1158 | −0.0004 | +0.0014 | −0.0005 / +0.0012 |
| `avg5` (last 5 epochs at the loss stop) | 0.1369 | +0.0033 [+0.0017, +0.0049] | 0.1211 | +0.0049 [+0.0033, +0.0064] | +0.0067 [+0.0050, +0.0084] | +0.0028 / +0.0045 |
| `ema999loss` | 0.1365 | +0.0029 [+0.0014, +0.0044] | 0.1191 | +0.0029 [+0.0015, +0.0043] | +0.0047 | +0.0015 / +0.0032 |
| **`ema999hr`** | **0.1386** | **+0.0050 [+0.0033, +0.0065]** | **0.1209** | **+0.0047 [+0.0032, +0.0062]** | **+0.0065 [+0.0048, +0.0082]** | **+0.0028 / +0.0045** |
| `ema9999loss` | 0.1367 | +0.0031 [+0.0015, +0.0046] | 0.1193 | +0.0031 | +0.0049 | +0.0015 / +0.0032 |
| `ema9999hr` | 0.1385 | +0.0049 [+0.0033, +0.0065] | 0.1212 | +0.0050 [+0.0035, +0.0065] | +0.0068 [+0.0050, +0.0084] | +0.0030 / +0.0046 |

Per dataset, `ema999hr` (valid HR@10 / NDCG@10 | test HR@10 / NDCG@10; test vs M, vs C; epoch chosen / loss-rule best epoch):
- Arts 0.1511 / 0.1083 | 0.1343 / 0.0979; +0.0037 [+0.0009, +0.0063], +0.0076 [+0.0045, +0.0107]; epoch 54 / 33 (valid vs M +0.0005, n.s.).
- Instruments 0.1658 / 0.1248 | 0.1355 / 0.1045; +0.0028 [+0.0001, +0.0056], +0.0054 [+0.0023, +0.0086]; epoch 40 / 31.
- Games 0.1210 / 0.0639 | 0.1079 / 0.0569; +0.0060 [+0.0038, +0.0082], +0.0064 [+0.0038, +0.0088]; epoch 70 / 59.

Findings:
- **M reproduces** (`loss` vs M: valid +0.0010, test +0.0001, both n.s.), so the gains below are the selection / averaging, not run luck.
- **Choosing the raw checkpoint by validation HR@10 alone does nothing** (`hr` ≈ M); the gain comes from **weight averaging** (EMA or avg5),
  and is largest when the EMA weights are also chosen by validation HR@10 (EMA-hr rules pick a LATER epoch than the loss rule: +21 / +9 / +11
  epochs). EMA 0.999 and 0.9999 are equal (±0.0003). With averaged weights the loss rule stops too early: ema-loss gains about 60% of
  ema-hr.
- Validation and test agree in sign and size on the pooled level (+0.0050 / +0.0047) — the first round-25 change with a validation-confirmed
  gain; Arts' validation gain is small (+0.0005) while its test gain is +0.0037.
- Single seed; seeds 43 / 44 follow via STAGE best (§25.5).
- **Baseline fairness:** EMA + HR@10 checkpoint choice is a training-pipeline technique C could use as well (C selects by validation loss
  with HF early stopping; nothing in its model prevents EMA). Not run for C in this round; the C comparison above is C as published / tuned
  (§24.4). If the improvement is claimed as a method contribution, C + EMA is the fair control.

Training curves (raw loss, HR@10 every 2 epochs, both EMAs) are in `mfd/<D>/r25_sel/seed42/r25_select.jsonl`; runs ended when the last rule
stopped (Arts epoch 64, Instruments 52, Games 80).

### 25.3 T2: schedule, batch, AdamW β2 (seed 42, lr 2e-3 unless noted; checkpoint = loss rule, as M)

| run | pooled valid HR@10 vs M | pooled test HR@10 vs M | test vs C | clipped steps | grad norm median / p90 / max | winner |
|---|---|---|---|---|---|---|
| T2a `cos100` (cosine over 100 epochs) | +0.0002 [−0.0013, +0.0018] | +0.0011 [−0.0003, +0.0026] | +0.0029 | 100% | 1.30–1.65 / 1.8–2.0 / 4.8–6.6 | yes (margin noise) |
| T2b `cos100_wu05` (+ 5% warmup) | −0.0012 [−0.0027, +0.0003] | +0.0001 | +0.0019 | 100% | 1.26–1.65 / 2.0–3.0 / 5.6–12.6 | no |
| T2c `bs2048_lr3e3` (accum 8, lr 3e-3) | +0.0002 [−0.0014, +0.0018] | +0.0004 | +0.0021 | ~100% | 1.81–2.44 / 3.0–3.8 / 9.2–106 | yes (margin noise) |
| T2d `b2098` (β2 0.98) | +0.0008 [−0.0008, +0.0024] | +0.0013 [−0.0001, +0.0029] | +0.0031 | 100% | 1.32–1.76 / 2.1–2.5 / 5.9–15.4 | yes (n.s.) |

No T2 change is significant on validation; three are formally "winners" (pooled valid HR@10 > M's) by +0.0002 to +0.0008. Games gains on
every T2 run (+0.0014 to +0.0027 valid), Arts loses on every one (−0.0027 to −0.0075 valid). Clipping stays at ~100% of steps (M's regime).
T2c has one grad-norm spike of 106 on Instruments (clipped; no divergence). Fairness: schedule / β2 / batch are generic; C was tuned only on lr
(§24.4).

### 25.4 T3: capacity at lr 1e-3 (seed 42)

| run | pooled valid HR@10 vs M | pooled test HR@10 vs M | test vs C | grad norm median / p90 / max |
|---|---|---|---|---|
| T3a `dm256_lr1e3` (d_model 256, 12 × 64, d_ff 2048; 26.8 M params) | −0.0052 [−0.0069, −0.0035] | −0.0056 [−0.0072, −0.0040] | −0.0038 (CI < 0) | 1.46–1.70 / 3.9–5.0 / 8.7–11.7 |
| T3b `l6_lr1e3` (6 + 6 layers; 11.1 M) | −0.0029 [−0.0045, −0.0013] | −0.0040 [−0.0055, −0.0025] | −0.0023 (CI < 0) | 1.64–1.91 / 2.4–4.0 / 6.6–8.6 |

Both below M on every dataset's test (as in §24.1.3 at lr 5e-4); they stop early (loss best at epoch 17–37). Not winners → no latency job
(the T3 timing was conditional on being useful; it can still be run on request).

**Combination (STAGE t, rule: compatible winners):** checkpoint rule `ema999hr` + `cos100` + `b2098` + `bs2048_lr3e3` → run
`r25_sel_cos100_bs2048_b2098_lr3e3`, gated (26241044–46) and packed (26241047, 3 datasets seed 42); STAGE best (26241048) picks the best of
the winners and the combination on pooled valid, then seeds 43 / 44 and the 3 × 3 table. Caveat: three of the four components are noise-level
winners, so the combination may well be no better than `ema999hr` alone; STAGE best keeps `sel__ema999hr` in the comparison.

### 25.5 Combination rule and seeds (decision 2026-12-10)

**Rule (user):** the combination (`r25_sel_cos100_bs2048_b2098_lr3e3__ema999hr`) is adopted only if its pooled seed-42 validation HR@10
beats EMA-by-HR alone (`r25_sel__ema999hr`, 0.1386) by MORE than 0.001; otherwise the selected config is EMA 0.999 + validation-HR
checkpointing alone (simpler). Implemented in `tools/r25_report.py --stage best` (field `why` in `geo/r25_stage_best.json`).
**Seeds:** seeds 43 / 44 of `sel` (= EMA-by-HR alone; the same runs also give the `loss` rule = M reproduction per seed) are submitted
NOW, in parallel with the combination run and the fairness control, since EMA-by-HR alone is the selected config unless the combination
clears the margin; if it does, STAGE best adds the combination's seeds 43 / 44. **Outcome (STAGE best 26254372, 2026-12-12):** combination pooled valid HR@10 0.1371 vs EMA-by-HR alone 0.1386 → **not adopted**;
selected config = EMA 0.999 + validation-HR checkpointing alone (`r25_sel__ema999hr`); its seeds 43 / 44 are the packs already running.
**Seeds (2026-12-13, Games seed 43 evaluation pending):** `r25_sel__ema999hr` (X) test HR@10 mean ± std vs M / C / D, per seed paired:
- Arts (3 seeds): X 0.1329 ± 0.0013 (0.1343 / 0.1318 / 0.1325) vs M 0.1289, C 0.1262, D 0.1255; target 0.131 **met (+0.0019)**; X − M test
  +0.0037 / +0.0042 / +0.0041, X − C +0.0076 / +0.0048 / +0.0076 (every CI > 0); NDCG@10 0.0970 vs M 0.0937, C 0.0898.
- Instruments (3 seeds): X 0.1359 ± 0.0009 (0.1355 / 0.1369 / 0.1353) vs M 0.1325, C 0.1310, D 0.1310; target 0.136 **−0.0001 (at target)**;
  X − M +0.0028 / +0.0046 / +0.0027 (seed 44 CI touches 0), X − C +0.0054 / +0.0046 / +0.0049 (all CI > 0); NDCG@10 0.1048 vs 0.1020 / 0.1006.
- Games (seeds 42, 44): X 0.1071 (0.1079 / 0.1062) vs M 0.1024, C 0.1010, D 0.1010; target 0.105 **met (+0.0021)**; X − C +0.0064 / +0.0058.
- Pooled 3 datasets per seed (42 / 44): X − M test +0.0047 / +0.0033, X − C +0.0065 / +0.0061, X − D +0.0057 / +0.0058, NDCG − C +0.0045 /
  +0.0045; validation X − M +0.0050 / +0.0057 (all CI > 0). Validation gains replicate at every seed (unlike rounds 21–24).
- Caveat: §25.6 (C + EMA) is still running; the C comparison is against C as published / tuned.
- **Games seed 43 (2026-12-14, backup evaluation 26498797 after pack 26254368 hit 36 h):** Games X = 0.1067 ± 0.0011 over 3 seeds (target 0.105
  **met, +0.0017**). Full 3 × 3 table with every metric: §25.8.
 Final 3 × 3 table: `r25_report.py --final
r25_sel__ema999hr` after the seed packs. E1 seeds (if any) at nice 100 (low priority). No T3 latency job.

### 25.6 Fairness control: C + EMA 0.999 (seed 42, 3 datasets)

Question: is §25.2's gain a property of P1a, or a generic training-pipeline gain that C would get too? C (MQL4GRec, `mql`) is trained
with its EXACT command (`run_baseline.sh`, B=mql) through `macrec/finetune_cema.py`, which adds only callbacks (no change to C's model,
data, loss, optimiser, schedule): EMA 0.999 (fp32 shadow, same warm-up formula as ours), rule checkpoints, and EMA snapshots.
- **Checkpoint selection, preference (a) = by validation HR@10 like ours.** C's validation HR@10 is its MERGED list (seqrec + seqimage
  trie beam search + MQL4GRec merge, as every C number in this report), ~20–37 min per checkpoint on one GPU; online evaluation every
  2 epochs would multiply C's 2–15 h training several times. So the training job saves the EMA weights **every 4 epochs** (cadence 4,
  ours was 2) and separate evaluation jobs score the snapshots on validation in epoch order (waves of 12, from epoch 40); the HR rule
  (best (HR@10, NDCG@10), patience 10 epochs) is applied to that sequence = an online HR rule at cadence 4. Starting at epoch 40: C's
  validation loss still falls steeply before (≈ 2.7 → 1.8 from epoch 20 to 40 on all datasets); the report checks that the first
  evaluated point is not the best.
- (b) EMA by validation loss (`emaloss`, online every epoch) and **avg5** (raw weights of the last 5 epochs at the loss stop) are also
  reported; `loss` (raw, C's own rule, same run) = reproduction of C.
- Training continues until both loss rules have stopped + 40 epochs (within C's 200-epoch schedule), so the HR rule's window is covered.
- Gate (`sbatch/r25/cema.sbatch MODE=gate`, per dataset): 5 real optimizer steps of the exact command; live TrainingArguments == C's
  seed-42 `training_args.bin` (all fields but paths / run names), EarlyStopping replaced, own loss loop == HF evaluate(), EMA finite and
  ≠ raw, snapshot save → reload with the evaluator's loader = same parameters, 14-epoch rule simulation.
- Runs: `mmgen_runs/baselines_tuned/<D>/mql_ema/seed42/` (snapshots `ema_snaps/epEEE/seed42/`), rule dirs `mql_ema__{loss,emaloss,avg5,emahr}`;
  chaining `sbatch/r25/cema_stage.sbatch` (plan → eval waves → report); tool `sbatch/tools/r25_cema.py` → `geo/r25_cema_mql.json`:
  C+EMA rules vs C seed 42, and ours (`r25_sel__ema999hr`) vs C+EMA (per dataset paired bootstrap, pooled stratified). D + EMA (B =
  macrecpaper, same scripts) only after C's results.
- **Run log.** Gates passed on all three datasets (26254375 / 77 / 78: live TrainingArguments identical to C's seed-42 run, every check
  ok); training pack 26254379 finished in 7.1 h (3 runs on one GPU). Evaluation round 1 (26291116–28) and round 2 ran 3–4 C evaluations
  CONCURRENTLY per GPU: 277–375 ms/user per list instead of C's 17–21 ms alone (time-slicing of tiny beam-search kernels), so almost every
  job hit its 2 h limit (Arts snapshots 76 / 80 / 84 and part of the Instruments rule-dir evaluation finished and are kept). From round 3
  (2026-12-12) evaluations run one at a time per job (Arts 3, Instruments 4, Games 2 per job).
- **Final results (2026-12-15, all 3 datasets).** HR rule stopped at Arts epoch 136 (best 124, validation HR@10 0.1499 vs C 0.1457),
  Instruments 112 (best 100, 0.1621 vs 0.1598), Games 140 (best 128, 0.1155 vs 0.1154); the first evaluated point is never the best.
  Test HR@10, paired 95% CI (seed 42; pooled = stratified over the 3 datasets, 81,542 users):

  | | Arts | Instruments | Games | pooled |
  |---|---|---|---|---|
  | C (published seed 42) | 0.1267 | 0.1301 | 0.1016 | 0.1144 |
  | C reproduction (loss rule, same run) | −0.0005 | −0.0013 | +0.0008 | +0.0000 [−0.0014, +0.0015] |
  | C + EMA, by validation loss | −0.0001 | −0.0006 | +0.0005 | +0.0001 [−0.0013, +0.0015] |
  | C + avg5 | +0.0005 | +0.0004 | −0.0004 | +0.0000 [−0.0015, +0.0014] |
  | **C + EMA, by validation HR@10** | +0.0017 [−0.0006, +0.0043] | +0.0005 [−0.0022, +0.0032] | −0.0003 [−0.0026, +0.0018] | **+0.0004 [−0.0010, +0.0018]** |
  | ours (F = r25_sel__ema999hr) − C | +0.0076 | +0.0054 | +0.0064 | +0.0065 [+0.0049, +0.0082] |
  | **F − C + EMA by HR** | **+0.0059 [+0.0028, +0.0089]** | **+0.0049 [+0.0016, +0.0081]** | **+0.0067 [+0.0042, +0.0092]** | **+0.0061 [+0.0044, +0.0079]** |

  NDCG@10 pooled: C + EMA by HR − C +0.0012 [+0.0005, +0.0020]; F − C + EMA by HR +0.0033 [+0.0023, +0.0042]. All five metrics in
  `geo/r25_main.json` → `appendix_cema` (§25.8). EMA moves C's validation HR@10 up (pooled +0.0017; Arts +0.0041) but not its test HR@10
  (no variant's CI excludes 0); it gives C a small NDCG gain (+0.0012). **Fairness log:** C's pipeline can use EMA + validation-HR
  checkpointing and gains ≈ 0 on test HR@10, while ours gains +0.0041 over M (§25.8); F beats C + EMA on every dataset (CI > 0). The lead
  over C is not a pipeline artefact. D + EMA (lower priority) not run yet.

### 25.7 Ablations under the final recipe F (seed 42, 3 datasets) — running

**F = `r25_sel__ema999hr`** = P1a at lr 2e-3 + EMA 0.999 + checkpoint by validation HR@10 (STAGE best did NOT adopt the combination:
0.1371 vs 0.1386, §25.5). Each ablation removes ONE component and keeps F's recipe (lr 2e-3, EMA 0.999, HR rule, 400-epoch cosine,
256 × 4, warmup 0.01):

| row | change vs F | how |
|---|---|---|
| F − codebook init | standard code embeddings | `run_r25_train.sh VAR=sel_noinit` (--geo none --item_enc; = §24.6 noinit) |
| F − item-level input | token-level encoder input (= V2-MFD) | `VAR=sel_noitem` (--geo codebook, no --item_enc; 400 epochs like F, not V2-MFD's 200 cap) |
| F − multi-view history | full view only in training | `VAR=sel_nomv` (--tasks seqrec) |
| chain decoder | MD 1+2+2 chain + multi-view history (`mdmv122`): no MFD, no item-level input, no codebook init | §25.6 machinery, see below |

Second row per ablation = the same model at **lr 5e-4** (+ EMA + HR rule; `*_lr5e4`, chain TAG f5e4), the ablated models' own stable lr
(§24.6). Submitted after the F-recipe rows at nice 100; dropped first if GPU time runs short before Dec 20.
- MFD ablations: gate `r25_gate.sbatch` (dry runs vs M's command: noinit → n_params only; noitem → model class / struct_mode / n_params;
  nomv → tasks + example counts; lr5e4 → lr; 5 real steps with every selection check, incl. P1a-opt ranks == the deployment path on
  the ablated model), packs `pack_r25.sbatch` with `EVAL_RULES=ema999hr` (only F's rule checkpoint is evaluated; the others stay on disk).
- **Chain under F's recipe (deviation, chosen as the closest sound option):** the chain cannot use P1a-opt for the per-epoch validation
  HR@10, so it runs through the C + EMA path (`finetune_cema.py`; chain = baseline `mdmv122`): lr 2e-3 (LR_OVERRIDE), **400-epoch
  cosine** (EPOCHS_OVERRIDE, = F's schedule; the baseline default is 200), EMA 0.999, HR rule on EMA snapshots every 4 epochs (F: every
  2) evaluated by trie beam search, from epoch 12 (the chain's lr-5e-4 run picked epoch ~43, so C's start at 40 would be too late).
  Multi-view history kept (F has it; only MFD / item-level input / codebook init are removed). Gate = live TrainingArguments == the
  chain's seed-42 `training_args.bin` except exactly learning_rate / num_train_epochs (`--cema_ref_allow`); Games has no seed-42 mdmv122
  run, so its reference is `md122_a05_ep500_reassign` (same command without the history views; tasks are not a TrainingArguments field).
  Runs `baselines_tuned/<D>/mdmv122_{f,f5e4}_ema/`, plans `geo/r25_cema_mdmv122_{f,f5e4}_plan.json`.
- Submission `sbatch/r25/r25_ablate_submit.sh all` (commit 04683f9): MFD gates 26588611–13, F-recipe packs 26588614–16, lr-5e-4 packs
  26588622–24; chain f gates 26588617–19 → train 26588620 → stage 26588621; chain f5e4 gates 26588625–27 → train 26588628 → stage 26588629.
- Report (when they land): pooled and per-dataset test HR@10 / NDCG@10 for F and each ablation at both lrs, paired bootstrap F − ablation,
  gradient-norm stats; plus the progression rows (chain → MFD + multi-view → V2-MFD → P1a → M → F) with their seeds and recipes.
- **Resubmission (2026-12-15, commit `15030f7`)** after two gate-only failures (§6 gotchas: tie-aware ranks, HR-rule replay, `Geo` class
  prefix): gates 26710510–12 passed for all six variants on all three datasets; F-recipe packs 26710513 (Arts) / 26710514 (Instruments)
  done, 26710515 (Games) queued; lr-5e-4 packs 26710517 / 18 / 20 queued. Chain f: Arts / Games HR rule done (best validation HR@10 0.0935
  at epoch 44 / 0.0526 at epoch 36), Instruments round 3 (26820703–05 → 26820706); chain f5e4: snapshot evaluations 26747902–04 done,
  26747905–10 → 26747911.

**Interim results (2026-12-17; seed 42; F-recipe rows; merged evaluation `r21_eval/eval.json`, plain K_f 50; no paired CIs yet):**

| run | Arts valid HR@10 / NDCG@10 | Arts test HR@10 / NDCG@10 | Instruments valid | Instruments test |
|---|---|---|---|---|
| F (`r25_sel__ema999hr`) | 0.1511 / 0.1083 | 0.1343 / 0.0979 | 0.1658 / 0.1248 | 0.1355 / 0.1045 |
| F − codebook init (`r25_sel_noinit__ema999hr`) | 0.1380 / 0.0956 | 0.1188 / 0.0833 | 0.1433 / 0.1098 | 0.1141 / 0.0887 |
| F − item-level input (`r25_sel_noitem__ema999hr`) | 0.1460 / 0.1014 | 0.1278 / 0.0898 | 0.1466 / 0.1082 | 0.1138 / 0.0864 |
| F − multi-view history (`r25_sel_nomv__ema999hr`) | 0.1453 / 0.1048 | 0.1285 / 0.0948 | 0.1636 / 0.1233 | 0.1323 / 0.1033 |

Test HR@10 F − ablation: codebook init +0.0155 (Arts) / +0.0214 (Instruments), item-level input +0.0065 / +0.0217, multi-view +0.0058 /
+0.0032; validation agrees in sign everywhere. Games and the lr-5e-4 rows pending; paired bootstrap + gradient-norm stats when all land.

**Update 2026-12-18: ablations PAUSED (user) until SynGR settles; MD-MFD may change after §26 T2, so they would be rerun.**
- Games pack at lr 2e-3 (26710515): TIMEOUT at its 24 h limit, no test result. w/o codebook init: trained, its evaluation was cut off after
  1 h 40 min (not a hang: the evaluation writes its log at the end and takes up to ~3 h for Games on an A100). w/o item-level encoder: crashed at launch (EADDRINUSE, master port). w/o multi-view: cut off at epoch 107 with
  the EMA validation HR@10 still improving (0.1168). Not resubmitted.
- lr 5e-4 runs, test HR@10 / NDCG@10 (validation HR@10), point estimates, no CI yet. MD-MFD seed 42: Arts 0.1343 / 0.0979 (0.1511),
  Instruments 0.1355 / 0.1045 (0.1658).

  | ablation | Arts, lr 5e-4 | Instruments, lr 5e-4 | Instruments, lr 2e-3 (above) |
  |---|---|---|---|
  | w/o codebook init | cancelled, unfinished | 0.1304 / 0.1008 (0.1587) | 0.1141 / 0.0887 (0.1433) |
  | w/o item-level encoder | 0.1214 / 0.0860 (0.1414) | 0.1277 / 0.0990 (0.1586) | 0.1138 / 0.0864 (0.1466) |
  | w/o multi-view | cancelled, unfinished | 0.1197 / 0.0955 (0.1505) | 0.1323 / 0.1033 (0.1636) |

  On Instruments, validation picks lr 5e-4 for w/o codebook init and w/o item-level encoder; at that lr MD-MFD's lead is +0.0051 / +0.0078
  instead of +0.0214 / +0.0217, so the lr 2e-3 rows alone overstate these components. The unfinished lr 5e-4 runs (2 on Arts, 26710517; 3 on Games,
  26710520) were cancelled on 2026-12-18 (user) to free GPUs for SynGR; they left no test results.

**Chain decoder under F's recipe (seed 42, 2026-12-19), test HR@10 / NDCG@10:** lr 2e-3 (HR rule, final): Arts 0.0746 / 0.0415, Instruments
0.1089 / 0.0835, Games 0.0474 / 0.0243. lr 5e-4: the HR rule has chosen epochs 48 / 56 / 52 (validation HR@10 0.1313 / 0.1500 / 0.1063, vs
0.0935 / 0.1370 / 0.0526 at 2e-3); test (27152606–08, done 2026-12-19): **Arts 0.1089 / 0.0764, Instruments 0.1225 / 0.0953, Games
0.0926 / 0.0481**. Validation picks lr 5e-4 on every dataset, so this is the fair chain row; MD-MFD seed 42 leads it by +0.0254 / +0.0130 / +0.0153
test HR@10 (point estimates, no paired CI yet). The EMA-loss checkpoints at lr 5e-4 give the same within 0.0002 HR@10.

**MD-MFD timed directly (H200, Arts, job 26950356, §23 protocol, full test set at batch 64; equality check 26950355 passed):** batch 1 14.42 ms/user, batch 64
2.461, vs 14.42 / 2.469 for the P1a (lr 5e-4) and 14.45 / 2.475 for the lr 2e-3 checkpoint in the same job: same cost, the §23 timings carry over.

### 25.8 Main table (test, 3 seeds, every metric) — final 2026-12-15

Tool `sbatch/tools/r25_main.py` → `geo/r25_main.json`, CSV `mmgen_runs/paper/r25_main_{test,valid}.csv`. All rows from per-user ranks
(MFD: exact; beam-search baselines: rebuilt from the saved beams and checked against each results file). F = `r25_sel__ema999hr`, K_f 50
plain. C / D at their own (validation-selected, §24.4–24.5) settings, merged lists. **TIGER-text at its own lr (5e-4)**, the
better lr on POOLED 3-dataset seed-42 validation HR@10 (0.1187 vs lr 1e-3 0.1102): §24.4 picked lr 1e-3 on Arts + Instruments only
(0.1309 vs 0.1288), but on Games lr 1e-3 is far worse (valid HR@10 0.069–0.074 vs 0.099–0.104 on every seed; validation loss 1.617 vs
1.587), so with Games included the default wins; this is also the stronger baseline. The lr 1e-3 seeds (Arts / Instruments 43 / 44, Games
42–44 trained for this table: `r25_tiger_submit.sh`, gate 26588694, packs 26588695 / 96, evals 26588697–703) are a side row, outside the bold. E-raw = seed 42 only (as requested).
Mean ± std over seeds 42 / 43 / 44; **bold** = best per dataset and metric.

| dataset | method | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|
| Arts | **F** | **0.0704 ± .0018** | **0.1053 ± .0012** | **0.1329 ± .0013** | **0.0881 ± .0013** | **0.0970 ± .0013** |
| | M (P1a lr 2e-3) | 0.0672 ± .0012 | 0.1026 ± .0010 | 0.1289 ± .0016 | 0.0852 ± .0008 | 0.0937 ± .0010 |
| | P1a (lr 5e-4) | 0.0670 ± .0004 | 0.0985 ± .0014 | 0.1233 ± .0006 | 0.0829 ± .0009 | 0.0909 ± .0005 |
| | C (MQL4GRec) | 0.0624 ± .0011 | 0.0996 ± .0011 | 0.1262 ± .0012 | 0.0813 ± .0011 | 0.0898 ± .0011 |
| | D (MACRec) | 0.0621 ± .0015 | 0.0987 ± .0026 | 0.1255 ± .0027 | 0.0807 ± .0020 | 0.0893 ± .0021 |
| | TIGER-text | 0.0407 ± .0040 | 0.0763 ± .0056 | 0.0986 ± .0068 | 0.0589 ± .0049 | 0.0661 ± .0052 |
| | (TIGER-text lr 1e-3) | 0.0293 ± .0017 | 0.0719 ± .0014 | 0.0961 ± .0016 | 0.0515 ± .0016 | 0.0593 ± .0016 |
| | TIGER-image | 0.0425 ± .0026 | 0.0739 ± .0017 | 0.0957 ± .0015 | 0.0587 ± .0020 | 0.0657 ± .0019 |
| | E-raw (s42 only) | 0.0283 | 0.0692 | 0.0902 | 0.0498 | 0.0565 |
| Instruments | **F** | **0.0820 ± .0007** | **0.1114 ± .0008** | **0.1359 ± .0009** | **0.0970 ± .0004** | **0.1048 ± .0003** |
| | M | 0.0798 ± .0007 | 0.1082 ± .0009 | 0.1325 ± .0002 | 0.0942 ± .0005 | 0.1020 ± .0003 |
| | P1a | 0.0805 ± .0006 | 0.1074 ± .0006 | 0.1294 ± .0002 | 0.0939 ± .0003 | 0.1010 ± .0003 |
| | C | 0.0787 ± .0006 | 0.1069 ± .0005 | 0.1310 ± .0012 | 0.0929 ± .0007 | 0.1006 ± .0008 |
| | D | 0.0785 ± .0012 | 0.1082 ± .0009 | 0.1310 ± .0009 | 0.0938 ± .0008 | 0.1011 ± .0009 |
| | TIGER-text | 0.0669 ± .0013 | 0.0940 ± .0011 | 0.1154 ± .0022 | 0.0807 ± .0012 | 0.0876 ± .0015 |
| | (TIGER-text lr 1e-3) | 0.0531 ± .0071 | 0.0894 ± .0024 | 0.1120 ± .0023 | 0.0723 ± .0041 | 0.0795 ± .0039 |
| | TIGER-image | 0.0696 ± .0006 | 0.0937 ± .0020 | 0.1139 ± .0019 | 0.0818 ± .0015 | 0.0883 ± .0014 |
| | E-raw (s42 only) | 0.0676 | 0.0928 | 0.1132 | 0.0805 | 0.0870 |
| Games | **F** | 0.0203 ± .0006 | **0.0658 ± .0011** | **0.1067 ± .0011** | **0.0431 ± .0007** | **0.0562 ± .0006** |
| | M | 0.0193 ± .0013 | 0.0632 ± .0008 | 0.1023 ± .0006 | 0.0412 ± .0010 | 0.0538 ± .0008 |
| | P1a | 0.0197 ± .0003 | 0.0621 ± .0008 | 0.1004 ± .0004 | 0.0408 ± .0004 | 0.0531 ± .0003 |
| | C | **0.0205 ± .0003** | 0.0627 ± .0014 | 0.1007 ± .0008 | 0.0415 ± .0009 | 0.0537 ± .0007 |
| | D | 0.0202 ± .0007 | 0.0623 ± .0007 | 0.1020 ± .0019 | 0.0412 ± .0006 | 0.0539 ± .0010 |
| | TIGER-text | 0.0178 ± .0007 | 0.0552 ± .0011 | 0.0885 ± .0018 | 0.0365 ± .0009 | 0.0471 ± .0011 |
| | (TIGER-text lr 1e-3) | 0.0117 ± .0005 | 0.0381 ± .0015 | 0.0629 ± .0028 | 0.0248 ± .0010 | 0.0328 ± .0014 |
| | TIGER-image | 0.0157 ± .0010 | 0.0485 ± .0022 | 0.0782 ± .0030 | 0.0319 ± .0015 | 0.0415 ± .0018 |
| | E-raw (s42 only) | 0.0153 | 0.0529 | 0.0859 | 0.0342 | 0.0448 |

**Paired, test, pooled over 3 datasets × 3 seeds** (per-user difference averaged over seeds, stratified bootstrap); per dataset over the 3 seeds:

| contrast | metric | pooled | Arts | Instruments | Games |
|---|---|---|---|---|---|
| F − C | HR@1 | +0.0028 [+0.0021, +0.0035] | +0.0080 | +0.0033 | −0.0001 [−0.0011, +0.0007] |
| | HR@5 | +0.0041 [+0.0031, +0.0052] | +0.0057 | +0.0046 | +0.0031 |
| | HR@10 | **+0.0060 [+0.0048, +0.0072]** | +0.0067 | +0.0049 | +0.0060 |
| | NDCG@5 | +0.0035 [+0.0028, +0.0043] | +0.0069 | +0.0041 | +0.0015 |
| | NDCG@10 | **+0.0041 [+0.0034, +0.0048]** | +0.0072 | +0.0042 | +0.0025 |
| F − D | HR@1 | +0.0030 [+0.0024, +0.0037] | +0.0083 | +0.0034 | +0.0001 [−0.0008, +0.0011] |
| | HR@5 | +0.0043 [+0.0032, +0.0053] | +0.0066 | +0.0033 | +0.0035 |
| | HR@10 | **+0.0055 [+0.0043, +0.0067]** | +0.0074 | +0.0049 | +0.0047 |
| | NDCG@5 | +0.0037 [+0.0030, +0.0044] | +0.0075 | +0.0032 | +0.0019 |
| | NDCG@10 | **+0.0041 [+0.0034, +0.0048]** | +0.0077 | +0.0037 | +0.0023 |
| F − M | HR@10 / NDCG@10 | +0.0041 [+0.0032, +0.0050] / +0.0028 [+0.0023, +0.0033] | +0.0040 / +0.0033 | +0.0034 / +0.0028 | +0.0044 / +0.0025 |

Every per-dataset CI above is > 0 except Games HR@1 (F ties C and D). **Validation** (3 × 3, pooled): F − C HR@10 +0.0063 [+0.0050, +0.0076],
NDCG@10 +0.0036; F − D +0.0062 / +0.0037; per dataset all HR@10 CIs > 0 (validation F / C / D HR@10: Arts 0.1505 / 0.1453 / 0.1441,
Instruments 0.1667 / 0.1594 / 0.1588, Games 0.1210 / 0.1146 / 0.1156). Targets (+0.005 over C per dataset): Arts +0.0067, Instruments +0.0049,
Games +0.0060 → met on Arts and Games, Instruments 0.0001 short of +0.005 (CI [+0.0026, +0.0073]). Pooled test means (HR@10 / NDCG@10): F 0.1200 / 0.0775, F + 1c 0.1206 / 0.0779, M 0.1159 / 0.0747, D 0.1145 / 0.0734, C 0.1140 / 0.0734,
P1a 0.1127 / 0.0734, TIGER-text 0.0969 / 0.0608, TIGER-image 0.0905 / 0.0579. Appendix C + EMA: §25.6 (final; every metric in
`geo/r25_main.json` → `appendix_cema`). Job 26694430; nothing missing.

### 25.9 1c on F's checkpoints (no training; appendix inference option)

1c (test-time view ensemble on the f term; weights / α chosen on each seed's own validation by `r21_eval`, as in §20) on F's 9 checkpoints,
from the same evaluation files (`r21_eval/ranks.pt`, kind `1c`). Test, pooled 3 × 3:
- F + 1c − F: HR@10 **+0.0007 [+0.0003, +0.0010]**, NDCG@10 +0.0004 [+0.0002, +0.0005]; per dataset HR@10 Arts +0.0007 [−0.0002, +0.0015],
  Instruments +0.0004 [−0.0002, +0.0009], Games +0.0008 [+0.0002, +0.0013].
- F + 1c − C: HR@10 +0.0067 [+0.0055, +0.0078], NDCG@10 +0.0045 [+0.0038, +0.0052]; Arts +0.0074, Instruments +0.0053, Games +0.0068 (all CI > 0).
- Means F + 1c: Arts 0.1336 / 0.0975, Instruments 0.1363 / 0.1050, Games 0.1075 / 0.0566 (HR@10 / NDCG@10). A small, consistent gain (smaller
  than on P1a, §20: +0.0013–0.0023); stays an optional appendix setting, the main method is unchanged.


### 25.10 E-attn: early fusion with learned cross-attention fusion (done 2026-12-19)

**Why.** The early-fusion baselines are weak (E-raw below single-modality TIGER on every dataset; E-norm uses 38–67 of 256 first-level
codes). E-attn = E with MD-RQ-VAE's learned fusion in place of concatenation, everything else E / TIGER: "with good fusion, how far does
early fusion get?". New, separate SID set; v1 untouched.

**Tokenizer (`macrec/cross_index/models/eattn.py`, `main_eattn.py`, `generate_indices_eattn.py`).** Start = E-raw's tokenizer (MQL4GRec
`main_single.py` RQVAE; `tokenizers.sh` E block). Kept exactly: encoder / decoder layer sizes ([2048, 1024, 512, 256, 128, 64], e_dim 32),
3 levels × 256 + TIGER's appended collision index (`generate_indices_tiger.py`, run unchanged with the model swapped), k-means init,
no Sinkhorn, AdamW lr 1e-3 / wd 1e-4, batch 2048, 500 epochs, eval every 2, checkpoint = best collision (E-raw's rule), seed 2023,
inputs = E-raw's own file (raw LLaMA-7B text ‖ raw CLIP ViT-L/14 image). Changed:
- **Fusion (choice, stated):** per-modality projections = E's encoder MLP applied to each modality separately (4096 → … → 32 and
  768 → … → 32), then **MD-RQ-VAE v1's cross-attention module verbatim** (`fusion="xattn"`: the two 32-d latents as two tokens,
  text→image and image→text `MultiheadAttention(32, 4 heads)` + residual + LayerNorm, `Linear(64 → 32)` + LayerNorm; 10,720 parameters,
  identical to v1's, checked numerically against `MDRQVAE.fuse_latents` in the gate). The fused 32-d vector is the residual quantizer's
  input. Why here: it is where v1 applies the module and the only place it exists at v1's size (32-d, 4 heads); E's first encoder layer
  on the concatenation is itself two per-modality projections that are summed (W[x_t; x_i] = W_t x_t + W_i x_i), so E-attn keeps those
  projections (same first-layer shape, [2048, 4096] + [2048, 768] = E's [2048, 4864]) and replaces the sum (and the shared upper
  layers) with learned fusion. Cost: the upper encoder layers exist once per modality (≈ +2.8 M parameters, reported by the gate).
  The alternative (fusing the raw features before E's encoder) would need the module at 2048-d (not v1's size) or a 32-d bottleneck
  in front of E's encoder.
- **Reconstruction (the one unavoidable addition):** two heads, text and image, each with its own MSE, equal weights (mse_text +
  mse_image), from the quantized latent. The decoder is E's decoder unchanged ([32, …, 2048, 4864]); its last Linear is split by rows
  into the text head (4096) and the image head (768). E's single MSE over the 4864-d concat weighted the modalities by width (4096 : 768).
- No InfoNCE, no shared / modality-specific split, no dead-code reset (those belong to MD-RQ-VAE).
- **Projection pre-norm (added 2026-12-15, after a NaN; choice, stated):** a LayerNorm(32) on each projection before the fusion
  (128 parameters; the fusion module itself is still v1's). Why: the first run (v0, no pre-norm) diverged on Instruments at epoch 63,
  deterministically (seed 2023; two unchanged reruns reproduced every epoch). Localisation (`tools/eattn_nan_debug.py`, replay with
  per-step checks): no forward NaN; the gradients of both projections and `i2t`'s input projection went 0.15 → 2.6e3 → 2e11 → inf
  over epochs 62–63 while the projection norms grew 4.6k → 24k. In v1 the per-modality latents also feed the text / image branches
  and InfoNCE, which tie their scale to the loss; without those every path from z_t / z_i to the loss is LayerNorm'd (scale-invariant),
  so their norm drifts until the attention logits overflow. Arts / Games v0 finished (collision 9.1% / 18.0%) but drift the same way;
  all three datasets were retrained with the pre-norm so the set is one model. Gradient clipping / a lower lr would not stop the drift.
  v0 SIDs and checkpoints kept as controls in `mmgen_runs/e_attn/v0_nopreln/`.
- **Gate** (`sbatch/eattn/eattn_tok.sbatch MODE=gate`, `tools/eattn_tok_diff.py`, per dataset): 5 real optimizer steps through the
  Trainer's optimizer (finite losses, both reconstruction terms), fusion == v1's module (same weights → max |Δ| < 1e-6, same parameter
  count), the Trainer's own collision validation, save → reload → same codes; diff vs E-raw's checkpoint: training arguments equal
  except output dir + the new text_dim / fusion_heads / smoke_steps; quantizer and decoder parameter shapes identical; only the encoder
  → projections + fusion differ.
- SIDs: `$DATA/<D>/<D>.index_feattn_tiger.json`; frozen copy + hash `mmgen_runs/e_attn/<D>/{index.json, index.sha256, sid_stats.json}`.
- Diagnostics (`tools/eattn_diag.py` → `e_attn/diagnostics.json`) next to E-raw, E-norm, TIGER-text, TIGER-image, MD v1 1+2+2:
  utilization per level, collision before de-duplication (MD: before reassignment), reconstruction cosine text / image, AMI of the
  first-level code with TIGER-text's / TIGER-image's.

**Downstream (exactly E / TIGER).** Baseline `tiger_feattn` in `run_baseline.sh` = E-raw's line with the new index (plain T5, TIGER
settings, seqrec, trie beam search, 20 beams). Through the §24.4 path at TAG `lr5e4` (default, explicit token) and `lr1e3` →
`baselines_tuned/<D>/tiger_feattn_<TAG>/seed42`. Gate `sbatch/eattn/eattn_down_gate.sbatch` = §24.4 gate (dry run vs own settings, lr
diff, 5 real steps) + `tools/eattn_down_diff.py` (dry run == E-raw's except index file / SID vocabulary). lr selected on POOLED
seed-42 validation HR@10 (tie → 5e-4); seeds 43 / 44 when the selected E-attn's pooled seed-42 validation HR@10 > TIGER-text's (its
own lr, §25.8) — `sbatch/eattn/eattn_stage.sbatch` (STAGE select → final), report `tools/eattn_report.py` (`--stage`, `--final` →
`e_attn/report.json`): test + validation HR@1/5/10, NDCG@5/10 vs E-raw, E-norm, TIGER-text, TIGER-image, MD 1+2+2 chain, C, D, F;
paired MD chain − E-attn, F − E-attn (+ E-attn − TIGER-text, − E-raw). Placement rule: beats TIGER → replaces E-raw in the main table
(E-raw / E-norm to the appendix); otherwise all three E variants in the appendix. Submission `sbatch/eattn/eattn_submit.sh`.


#### 25.10.1 Tokenizer diagnostics (E-attn with projection pre-norm; `e_attn/diagnostics.json`)

Utilization = codes used per level (of 256; MD: f / t1 / t2 / i1 / i2). Collision = share of items whose code tuple is shared, before
de-duplication (TIGER's appended index / MD's reassignment). Recon cos = mean cosine of the reconstruction, text / image (E variants
split at the text width). AMI = adjusted mutual information of the first-level code with TIGER-text's / TIGER-image's first level.

**Arts** (9,416 items)

| tokenizer | utilization per level | collision | max group | recon cos text / image | AMI L1 vs TIGER-text / TIGER-image |
|---|---|---|---|---|---|
| E-attn | 63 / 163 / 195 | 9.1% | 28 | 0.947 / 0.838 | 0.509 / 0.388 |
| E-raw | 81 / 254 / 253 | 8.4% | 18 | 0.956 / 0.793 | 0.675 / 0.287 |
| E-norm | 42 / 248 / 255 | 7.3% | 16 | 0.945 / 0.844 | 0.526 / 0.400 |
| TIGER-text | 86 / 254 / 256 | 9.8% | 25 | 0.960 / — | 1.000 / 0.270 |
| TIGER-image | 144 / 256 / 256 | 7.0% | 63 | — / 0.895 | 0.270 / 1.000 |
| MD v1 1+2+2 | 256 / 255 / 254 / 255 / 256 | 0.6% | — | 0.968 / 0.914 | 0.354 / 0.304 |

**Instruments** (6,250 items)

| tokenizer | utilization per level | collision | max group | recon cos text / image | AMI L1 vs TIGER-text / TIGER-image |
|---|---|---|---|---|---|
| E-attn | 62 / 138 / 175 | 9.0% | 10 | 0.942 / 0.848 | 0.567 / 0.465 |
| E-raw | 73 / 237 / 248 | 8.0% | 13 | 0.952 / 0.818 | 0.687 / 0.344 |
| E-norm | 67 / 221 / 248 | 5.3% | 6 | 0.942 / 0.859 | 0.542 / 0.515 |
| TIGER-text | 84 / 239 / 254 | 6.1% | 15 | 0.953 / — | 1.000 / 0.326 |
| TIGER-image | 104 / 256 / 256 | 6.1% | 10 | — / 0.902 | 0.326 / 1.000 |
| MD v1 1+2+2 | 256 / 255 / 255 / 256 / 256 | 0.4% | — | 0.960 / 0.915 | 0.321 / 0.296 |

**Games** (13,839 items)

| tokenizer | utilization per level | collision | max group | recon cos text / image | AMI L1 vs TIGER-text / TIGER-image |
|---|---|---|---|---|---|
| E-attn | 45 / 132 / 183 | 28.1% | 70 | 0.920 / 0.858 | 0.460 / 0.502 |
| E-raw | 98 / 255 / 256 | 7.1% | 13 | 0.941 / 0.835 | 0.624 / 0.390 |
| E-norm | 38 / 252 / 256 | 12.6% | 105 | 0.929 / 0.873 | 0.465 / 0.535 |
| TIGER-text | 99 / 256 / 256 | 9.1% | 13 | 0.946 / — | 1.000 / 0.283 |
| TIGER-image | 115 / 256 / 256 | 27.8% | 2290 | — / 0.905 | 0.283 / 1.000 |
| MD v1 1+2+2 | 256 / 253 / 255 / 255 / 256 | 1.0% | — | 0.956 / 0.918 | 0.373 / 0.373 |

SID hashes (SHA-256 of `e_attn/<D>/index.json`): Arts `2396cebe…`, Instruments `69e01504…`, Games `7a285995…` (full in
`index.sha256`). All three runs finished 500 epochs (no NaN); checkpoint = best collision (E-raw's rule).

**Reading.** E-attn's first level sits between the two modalities: its AMI with TIGER-text drops from E-raw's 0.62–0.69 to 0.46–0.57
and its AMI with TIGER-image rises from 0.29–0.39 to 0.39–0.50 — the learned fusion uses the image far more than E-raw's concatenation
(where text dominates by width), close to E-norm's balance. Reconstruction moves the same way: image cosine above E-raw on every dataset
(+0.02 to +0.05), text slightly below (−0.01 to −0.02). The cost is codebook use: 45–63 first-level codes (E-raw 73–98, TIGER 84–144) and
132–163 / 175–195 at levels 2 / 3 where E-raw / TIGER use nearly all 256, so collisions are higher (9.0–9.1% on Arts / Instruments vs
E-raw 8.0–8.4%; Games 28.1% vs 7.1%, at TIGER-image's level, 27.8%: Games' shared banner images — 25% of items share an image file —
now reach the code, largest group 70 items). MD v1 stays far ahead on utilization (all levels ≈ 256) and collisions (0.4–1.0%) with
the best reconstruction of both modalities. v0 (no pre-norm, Arts / Games) gave nearly the same statistics (Arts collision 9.1%,
utilization 66 / 160 / 213; Games 18.0%), so the pre-norm does not change the picture except Games' collisions (18.0% → 28.1%).

#### 25.10.2 Downstream (seed 42, done 2026-12-19; `e_attn/report.json`)

lr 5e-4 selected on pooled validation HR@10 (0.1070 vs 0.0958 at 1e-3; Games collapses at 1e-3: test 0.0586). Pooled validation is BELOW
TIGER (text) (0.1124): −0.0054 [−0.0072, −0.0036], so no seeds 43 / 44 (rule); by the placement rule all three E variants go to the appendix.

| test HR@10 / NDCG@10, seed 42 | Arts | Instruments | Games |
|---|---|---|---|
| E-attn, lr 5e-4 (selected) | 0.0878 / 0.0575 | 0.1118 / 0.0867 | 0.0812 / 0.0432 |
| E-attn, lr 1e-3 | 0.0939 / 0.0583 | 0.1116 / 0.0833 | 0.0586 / 0.0303 |
| E-raw | 0.0902 / 0.0565 | 0.1132 / 0.0870 | 0.0859 / 0.0448 |
| TIGER (text) | 0.0931 / 0.0622 | 0.1131 / 0.0859 | 0.0873 / 0.0464 |
| MD chain | 0.1059 / 0.0739 | 0.1181 / 0.0932 | 0.0885 / 0.0468 |

Pooled test HR@10 differences: E-attn − TIGER (text) −0.0049 [−0.0065, −0.0031]; E-attn − E-raw −0.0034 [−0.0051, −0.0017];
MD chain − E-attn +0.0100 [+0.0082, +0.0117] (CI > 0 on every dataset). Learned cross-attention fusion does not help early fusion; with the
same fusion module, the shared + modality-specific tokenizer is better (the collision handling also differs, so diagnostic only).


---

## 26. Round 26: SynGR (target domain only), FP32 / FP16 latency, wording

Jobs: `mmgen_runs/logs/round26_jobs.txt`. Queued round-25 jobs keep running (not touched).

### 26.0 Setup (2026-12-17)

**T1 SynGR.** Official code https://github.com/gxingyu/SynGR vendored unchanged at `third_party/SynGR` @`60c76cb48880ed4580fb77d3a53365321111dd20`
(2026-08-12; `third_party/SynGR.COMMIT`, PROVENANCE.md). Never edited; every job runs a copy. Wrapper
`third_party/syngr_wrap/syngr_train.py` = SynGR's `finetune_mask.train(args)` with its own argument parsers + one callback (eval loss per
epoch, weight snapshot every 2 epochs for our selection rule) + a 5-step smoke mode. Transformers 4.45.0 (its README pin: "if the
transformers version is higher than 4.45.0, the model's metrics show a significant decline") from a side directory
(`/scratch/yw8866/envs/syngr_tf445`, PYTHONPATH); the overlay (4.47) is untouched. Evaluation goes through our shared path
(`run_baseline.sh B=syngr STAGE=eval` = MACRec's `test_ddp_save` via `eval_split.py` + `ensemble.py`, the code path of our MQL4GRec):
SynGR's own `test_ddp_save.py` differs from it by one import line, its `ensemble.py` only in an equivalent target comparison
(`== text_target[0]` vs `in text_target`).

Alignment check (before training):

| item | SynGR | ours | aligned? |
|---|---|---|---|
| users / items / interactions | Table 2: Arts 22,171 / 9,416 / 174,079; Instruments 17,112 / 6,250 / 136,226; Games 42,259 / 13,839 / 373,514 | identical (counted from our `*.inter.json` / `*.item.json`) | yes; we use our files (`mmgen_runs/data/<D>/`) |
| split | leave-one-out (`data.py`: train = prefixes of items[:−2], valid items[−2], test items[−1]) | same code (MQL4GRec / MACRec `SeqRecDataset`) | yes |
| max history | 20 (`--max_his_len 20`) | 20 | yes |
| text feature | LLaMA, `data_process/amazon_text_emb.py` | LLaMA-7B mean-pooled title + description, 4096-d, from the same script | identical code (0-line diff with MACRec's and MQL4GRec's) → ours used |
| image feature | CLIP ViT-L/14, `data_process/clip_feature.py` | CLIP ViT-L/14, 768-d, same script | identical code → ours used |
| tokenizer | cross-modal RQ-VAE (`index/main.py`, `models/cross_rqvae.py` = MACRec's CrossRQVAE family), 4 levels × 256 per modality, cross-modal contrast from level 0, Sinkhorn ε 0.003 on the last level, batch 4096, 500 epochs, checkpoint = lowest collision rate per modality | the same script and settings, `--datasets <D>` only (shipped: 9 domains jointly) | target domain only (the only change) |
| collisions | distance-based reassignment of the last two levels (`generate_indices_distance_mul.py`) | same script (numpy-2 printing set to legacy so its string de-dup works, as for MQL4GRec) | yes |
| fine-tuning | `script/finetune.sh`: 6 tasks (seqrec, seqimage, seqitem2image, seqimage2item, masktext, maskimg), lr 5e-4, 200 epochs, wd 0.01, early stopping patience 10 on validation (seqrec) loss, best-loss checkpoint, fp16, alpha 0.1, mask ratio 0.3, prompt_num 4, 2 GPUs × 2048 × grad-accum 2 | same command without `--load_model_name` (no pre-trained checkpoint, no source-domain stage); 1 GPU × 2048 × accum 4 (same 8,192 per step; 4.45 averages over accumulation) | yes (target domain only) |
| inference | two trie beam searches (20 beams, seqrec / seqimage) + MQL4GRec merge | same code path | yes |

**Selection.** (a) SynGR's own rule: the model it saves at the end (lowest validation loss, early stopping patience 10). (b) Ours: best
merged validation HR@10 over the snapshots (every 2 epochs, as MD-MFD's rule), evaluated afterwards. Test once per selected checkpoint.

**Differences between SynGR's code and its paper (arXiv:2605.18920v2)** (also for the reply):
1. Tokenizer data: `index/script/run_cross_rqvae.sh` trains one tokenizer on 9 domains jointly (the 3 targets + 6 pre-training
   domains); the paper omits tokenizer training.
2. Tokenizer pipeline is inconsistent: the README runs `index/script/run.sh` (a text-only MQL4GRec RQ-VAE) and then `gen_code_dis.sh`,
   which loads cross-RQ-VAE checkpoints that only `run_cross_rqvae.sh` writes; `script/finetune.sh` reads
   `.index_lemb_256_dis_all_right.json`, a name no script writes. We use `run_cross_rqvae.sh` + `gen_code_dis.sh` (the only consistent
   pair).
3. SID depth: code 4 levels × 256 per modality; the paper says D = 3 (§4.1) and 4 layers (App. C).
4. Tokenizer contrast weights: `--text_contrast_weight 0.001 --image_contrast_weight 0.001` are parsed but not passed to the model
   (defaults 1.0 / 1.0 / 0.001 apply, the MACRec quirk); the SID script rebuilds the model with constructor defaults.
5. Collision handling (distance-based reassignment) is not described in the paper.
6. Contrastive weight λ: shipped `--alpha 0.1`; paper grid {0.001, …, 0.009}, best 0.003 on Games.
7. `--temperature` is parsed but never passed to the model; τ = 0.07 always (= the paper's value).
8. Masking: paper replaces salient tokens with [MASK]; code writes the pad id and rebuilds the attention mask from pad, so masked tokens
   are removed from attention.
9. Pooling: paper = mean over non-pad target positions (Eq. 12); code = plain mean over all decoder positions.
10. Scope: whenever a batch contains a masktext / maskimg example (almost every batch of the shuffled 6-task mix), the code runs the
    masked + unimodal views and the contrastive loss for EVERY example in the batch; other tasks get an empty unimodal input (only
    `</s>`), and the dominant-modality mask assumes 8 tokens per history item (4 text + 4 image) also for single-modality histories.
    The paper describes the loss for the textual and visual sub-tasks.
11. Cross-entropy on all three views (Eq. 14) holds in code, but also for the examples of item. 10 (CE from an empty input).
12. Batch: paper 1,024; code 2 × 2,048 × accumulation 2 = 8,192 per optimizer step.
13. Tasks: code fine-tunes on 6 tasks; the paper describes next-item generation only.
14. Warmup: code 0.01 (utils default); paper grid {0, 0.05, 0.1}.
15. Early stopping (patience 10 on validation loss) and the best-loss checkpoint are not in the paper ("trained for 200 epochs").
16. Backbone: config d_model 128, 4 + 4 layers, 6 heads (d_kv 64), d_ff 1024; paper "hidden dimension of d = 64 per layer" and
    "feature dimension 256".
17. Merging the text and image lists (MQL4GRec's rule) and the transformers pin are not in the paper.

**T3 latency.** One H200 per (dataset) job, `r23_job.sbatch STEP=time26` (each job: per precision a 256-user smoke pass, then batch 1 on
the fixed round-23 2,000-user subset and batch 64 on the first 6,400 users of test_ddp_save's order, 3 passes, fp32 anchor). The
full-test batch-64 protocol of §23 does not fit one job (Python-trie beam search keeps the GPU ~12% busy; jobs over 2 h are
cancelled), so batch 64 uses a fixed subset. FP16 = weights cast to float16 (HF keeps the beam log-softmax in fp32; P1a-opt's
log-softmax is fp32 as before; its RMS norm now casts back to the weight dtype like HF's T5LayerNorm, fp32 unchanged). Methods:
MD-MFD on the P1a-opt path (K = 50), MQL4GRec on the GPU-trie path (C-fast, output-identical to MQL4GRec), SynGR with its official
inference (Python trie, no optimization; jobs after its training, with MD-MFD repeated in the same job). Existing §23 FP32 numbers
stay the reference.

**Status (2026-12-17):** tokenizer 26994373 done (§26.1) → gate 26994528 (5 real steps per dataset) → seed-42 pack 26994531; latency jobs
26994964 / 66 / 68 (MD-MFD + C-fast, fp32 + fp16). T2 (fusion) only if SynGR's pooled validation HR@10 (our rule, seed 42) is above
MD-MFD's by ≥ 0.001.

### 26.1 T1 SynGR tokenizer, target domain only (done 2026-12-17, job 26994373, CPU, 39 min for all three)

| dataset | text: collision before reassignment, level-1 codes used | image: collision before, level-1 codes used | SIDs unique after reassignment |
|---|---|---|---|
| Arts | 3.93%, 130 / 256 | 5.65%, 163 / 256 | yes / yes |
| Instruments | 2.62%, 39 / 256 | 3.31%, 171 / 256 | yes / yes |
| Games | 4.80%, 104 / 256 | 25.72%, 242 / 256 | yes / yes |

Levels 2–4 use all 256 codes. Checkpoint = lowest collision rate per modality (SynGR's rule). Files `data/<D>/<D>.index_{lemb,vitemb}_syngr.json`,
hashes in `mmgen_runs/syngr/<D>/tok/index.sha256`, stats `sid_stats_{text,image}.json`. The rates are close to MACRec's paper-configuration tokenizer
on Instruments (2.54% / 3.17%, BASELINE §6); Games' image collisions come from its shared banner images, as in every image tokenizer.

### 26.2 T1 change (2026-12-17, user): code setting vs paper setting, our transformers, seed 42 first

Both settings: target domain only, SynGR's code unchanged (pad-as-mask, pooling scope and loss scope NOT fixed), transformers 4.47 (our
overlay, as every baseline; the 4.45 runs were cancelled before starting).
- **code** (`code447`): the shipped `script/finetune.sh`: batch 8,192 (2048 × accum 4), alpha 0.1.
- **paper** (`paper447`): batch 1,024 (256 × accum 4, our baselines' 1-GPU convention) and λ = 0.003 (the paper's best value, given for
  Games). Everything the paper leaves unchosen stays at the code's value: lr 5e-4 and wd 0.01 (inside its grids), warmup 0.01, mask ratio 0.3
  (inside its best range 0.2–0.4), τ 0.07, 200 epochs with early stopping.
- 4.47 compatibility: transformers ≥ 4.46 passes `num_items_in_batch` to any forward with `**kwargs`; SynGR's forward hands it on to
  T5's forward, which rejects it. The wrapper sets `model_accepts_loss_kwargs = False`, which is exactly how 4.47 trains our plain-T5
  baselines (incl. the summed-loss accumulation of the §6 gotcha). No SynGR file is changed.
- Jobs: code gate 26999857 → pack 26999858 → stage 26999860; paper gate 26999861 → pack 26999862 → stage 26999863. Seeds 43 / 44 only
  after the user picks a setting. SynGR latency (inference is the same in both settings) on the code447 checkpoint: 26999864–66.

**2026-12-18.** The code gate failed (OOM: one run needs > 54 GB, three shared a GPU); the paper gate passed but ran at 5–7 s / step with three
runs per GPU. Replaced by ONE run per GPU with the 5-step gate inside the job: code Games / Arts / Instruments 27067754 / 56 / 58 → stage
27067778; paper 27067755 / 57 / 63 → stage 27067779; SynGR latency 27067780–82 (code447 checkpoint). User priority: SynGR seed 42 + its
evaluation + T3 first (Slurm refuses `scontrol top`, so the queue order itself cannot be changed). Watcher: `sbatch/tools/syngr_watch.py`
(events in `logs/syngr_watch.log`).

**2026-12-19: training time, resume, A100 latency.**
- **Epoch time (estimate, not measured alone yet).** Upper bound = the paper gate's s / step with three runs sharing a GPU: Games 1.95 h / epoch,
  Arts 1.16, Instruments 0.93. Lower bound = the masking loop alone, modelled from its ~40–52 GPU calls per example: Games 0.2–0.5 h, Arts /
  Instruments ~0.1 h (model compute extra). MQL4GRec / MACRec early-stopped here at epochs 149 / 119 (Games), 120 / 111 (Arts), 102 / 106
  (Instruments). Games at 100–200 epochs can therefore take ~30–390 h, i.e. 1–9 parts of 47 h.
- **Resume at wrapper level** (`syngr_wrap/syngr_train.py`, no SynGR file edited). Transformers 4.47 alone is not enough: it restarts the early-stopping
  counter, does not save the GradScaler or the gradients of an incomplete accumulation group at the epoch end (Games: 723 micro-batches,
  left over into the next epoch), and derives the epoch from floor(steps per epoch), which drifts when an epoch has one more update.
  Checkpoints now carry `wrap_state.pt` (written last = completeness marker); a part stops cleanly (no final model) when 1.25 x the
  slowest recent epoch + 15 min may not fit before the limit. Test: `resume_test.py` (interrupted vs uninterrupted; CPU jobs 27182753,
  27183459, and on the GPU with fp16 inside every gate).
- **Chain:** `syngr_next.sbatch` (CPU, after every part): trained -> A100 latency (code447) + evaluation stage once all 3 datasets are trained;
  progress -> next part; no progress -> stop + alarm. Drivers 27183408–11, 27183413, 27183414 (replace stages 27067778 / 79 and
  H200 SynGR latency 27067780–82).
- **T3 on A100 (user):** MD-MFD + MQL4GRec (GPU-constrained) in one job per dataset, fp32 + fp16, batch 1 (2,000 users) and 64 (3,200 users, so
  that both precisions fit in 2 h): 27182564 (Arts) / 65 (Instruments) / 66 (Games) -> `timing/r26_a100/`. SynGR joins on the A100. The H200 jobs
  26994964 / 66 / 68 stay queued as the later rerun. Games K = 50 ladder: not resubmitted (user).
- **Resume tests (CPU, 2026-12-19): exact.** 27182753 (extra step per epoch; stops after epochs 1 and 3 of 8) and 27183459 (Games data, left-over
  gradients; stops after 1 and 2 of 3): evaluation losses, best step, final weights and snapshots identical to the uninterrupted run
  (max difference 0). The early-stopping counter was 0 at every stop there; 27188022 (high lr) stops with a non-zero counter but its uninterrupted run never stops early, so it cannot decide; the decisive test is 27199482 (lr 0: the loss cannot improve, so patience 2 must stop after epoch 3 with or without a restart after epoch 2). Both passed with difference 0: 27188022 (6 restarts) and 27199482 (resumed with counter 1, early-stopped after epoch 3 like the uninterrupted run), so the counter is restored. The fp16 scaler is tested on the GPU in each gate.

- **2026-12-19, first code-setting start (Games 27067754, H100 80 GB, alone on the GPU): OOM in the gate.** The shipped 2,048 examples per pass
  do not fit in 80 GB (three concatenated views). Fix in the wrapper only: `SYNGR_SPLIT=4` runs each 2,048 micro-batch as 4 chunks and sums the
  gradients, each weighted by its share of examples. Exact, because SynGR's losses are per-example means (its contrast is 2-way against the
  example's own variants, no in-batch negatives), labels all have one length (asserted) and padding is done before the split. Batch 8,192,
  accumulation 4 and update count unchanged; only the dropout draws differ. `split_test.py` (CPU job 27205423, dropout off, Games + Arts, batch 96 and
  93, 2 and 4 chunks): loss difference <= 2.4e-7, relative gradient difference <= 1.8e-6. Paper setting: no split. Resubmitted: Games code
  27205744, driver 27205745; the queued Arts / Instruments code runs take the fix at job start.

- **2026-12-19 (user): A100 latency jobs 27182564–66 cancelled; the H200 table (§26.3) is the main latency result.** SynGR is timed after its training in
  ONE job per dataset with MD-MFD and MQL4GRec (GPU-constrained), fp32 + fp16, batch 1 and 64, the same user subsets as §26.3 (2,000 / 6,400), on an
  H200 or A100, whichever starts first -> `timing/r26_syngr/`; its speedup vs MD-MFD is read from that job only. To end within 2 h the passes are 2 on
  an H200 and 1 on an A100 (REPEATS=auto) instead of 3; the subsets are not reduced. Code-setting drivers replaced: 27207977 (Games) / 78 (Arts) / 79 (Instruments).

- **2026-12-19, batched masking (wrapper only, result identical).** Alone on an H100 the first two runs kept the GPU only 17–27% busy (Games paper 1.24 s / step,
  Arts code 8.7 s / step): SynGR's `_get_dominant_mask` loops over examples and items with one GPU call per score. The cluster cancels < ~60%
  jobs after 2 h, so `syngr_wrap/fast_mask.py` computes the same masks for the whole batch (same encoder pass and dropout draws, same
  definition incl. pad-as-mask; `SYNGR_FAST_MASK=0` = the original loop). `fast_mask_test.py` on the GPU with fp16: paper-style batches (Games, 12 updates)
  0 of 12,288 examples masked differently, code setting (Arts, 2,048 in 4 chunks, 3 updates) 0 of 24,576; losses and final weights exactly equal in both.
  Running jobs switched in place (`sbatch/syngr/syngr_inplace.sh`): Arts code 27067756 resumed from epoch 1, Games paper 27067755 restarted within
  epoch 1; the queued runs take it at start. FP16 resume tests on the GPU (inside the gates): Games paper and Arts code exact (difference 0).

- **2026-12-19, look-ahead tokenisation (wrapper only, result identical).** After the batched masking the GPU was still only 56–59% busy: SynGR tokenises every batch
  in the main process. `syngr_wrap/prefetch.py` runs only the (deterministic) collator in 5 helper processes; dataset access, shuffling and all random draws
  stay in order in the main process (`SYNGR_PREFETCH=0` = off). Checks on the GPU with fp16 (Games): 24 updates with SynGR's loop / batched masking /
  batched + look-ahead give equal losses and weights (difference 0); the resume test is exact and its 8-epoch loss curve equals the one of the original
  loop. Both running jobs switched in place at their checkpoints (epoch 1 Games paper, epoch 4 Arts code). Now 95% / 99% GPU use; **0.36 s / step = ~9 min per
  epoch (Games paper), 2.7 s / step = ~3.5 min per epoch (Arts code)**: at most ~29 h / ~12 h for 200 epochs, i.e. ONE part each. This replaces the 30–390 h estimate above.

- **2026-12-20, first accuracy, interim (seed 42, SynGR's OWN rule = lowest validation loss; paired 95% CI on the same users).** Evaluated before the
  automatic stage, with the same script (jobs 27341849 / 50, 27347072); Instruments code (27357868) and both Games runs pending; our rule (best validation
  HR@10) and the T2 gate need all three datasets of a setting.

  | run | best epoch / run | valid HR@10 / NDCG@10 | test HR@1 / 5 / 10 | test NDCG@5 / 10 |
  |---|---|---|---|---|
  | Arts, code | 190 / 200 | 0.1071 / 0.0705 | 0.0327 / 0.0661 / 0.0887 | 0.0503 / 0.0575 |
  | Arts, paper | 123 / 133 | 0.1353 / 0.0957 | 0.0570 / 0.0894 / 0.1153 | 0.0735 / 0.0818 |
  | Instruments, paper | 101 / 111 | 0.1535 / 0.1185 | 0.0779 / 0.1050 / 0.1247 | 0.0914 / 0.0977 |

  | test HR@10 difference | vs MD-MFD | vs MQL4GRec | vs MACRec |
  |---|---|---|---|
  | Arts, paper | -0.0190 [-0.0221, -0.0157] | -0.0114 [-0.0142, -0.0085] | -0.0124 [-0.0152, -0.0094] |
  | Arts, code | -0.0456 [-0.0491, -0.0420] | -0.0380 [-0.0411, -0.0347] | -0.0390 [-0.0424, -0.0356] |
  | Instruments, paper | -0.0108 [-0.0139, -0.0076] | -0.0054 [-0.0085, -0.0023] | -0.0074 [-0.0106, -0.0043] |

  Arts, paper - code: +0.0266 [+0.0239, +0.0293]. NDCG@10 has the same signs, every CI excludes 0. The code setting makes 79 updates per epoch on Arts, the paper
  setting 631 (undertraining is the likely, untested, reason for the gap between the settings).

### 26.3 T3 FP32 / FP16 latency (main latency result: H200, done 2026-12-19, all three datasets; SynGR pending)

NVIDIA H200, jobs 26994964 (Arts) / 26994966 (Instruments) / 26994968 (Games) (the H200 jobs started before the A100 ones), 3 passes, end-to-end ms/user; batch 1 on 2,000 users, batch 64 on 6,400.
Files `timing/r26/<D>/time_mdmfd_cfast_{fp32,fp16}.json`; equality `timing/r26/fp_equal.json` (`sbatch/tools/r26_fp_equal.py`).

| Arts | batch | FP32 | FP16 | FP32 / FP16 | top-10 overlap | HR@10 FP32 / FP16 (timed users) |
|---|---|---|---|---|---|---|
| MD-MFD (K = 50) | 1 | 13.52 | 15.88 | 0.85x | 0.9967 | 0.1250 / 0.1250 |
| MD-MFD (K = 50) | 64 | 2.44 | 1.87 | 1.31x | 0.9966 | 0.1386 / 0.1381 (3 hits lost, 0 gained) |
| MQL4GRec (GPU-constrained) | 1 | 114.58 | 131.73 | 0.87x | 0.9942 | 0.1185 / 0.1185 |
| MQL4GRec (GPU-constrained) | 64 | 53.14 | 52.72 | 1.01x | 0.9935 | 0.1338 / 0.1339 (1 lost, 2 gained) |

MD-MFD vs MQL4GRec (GPU-constrained): batch 1 8.5x (FP32) / 8.3x (FP16); batch 64 21.8x / 28.3x. FP16 is stable (no BF16 needed) but slower at
batch 1 for both methods; the FP32 anchor is unchanged between the two runs (MD-MFD-type anchor 10.41 / 10.43 ms), so it is not a slower GPU.

| Instruments | batch | FP32 | FP16 | FP32 / FP16 | top-10 overlap | HR@10 FP32 / FP16 (timed users) |
|---|---|---|---|---|---|---|
| MD-MFD (K = 50) | 1 | 13.98 | 15.54 | 0.90x | 0.9970 | 0.1400 / 0.1400 |
| MD-MFD (K = 50) | 64 | 2.01 | 1.54 | 1.30x | 0.9968 | 0.1402 / 0.1405 (0 lost, 2 gained) |
| MQL4GRec (GPU-constrained) | 1 | 116.00 | 131.34 | 0.88x | 0.9934 | 0.1360 / 0.1360 |
| MQL4GRec (GPU-constrained) | 64 | 52.70 | 53.06 | 0.99x | 0.9935 | 0.1352 / 0.1355 (1 lost, 3 gained) |

MD-MFD vs MQL4GRec (GPU-constrained), Instruments: batch 1 8.3x (FP32) / 8.5x (FP16); batch 64 26.2x / 34.4x. Same pattern as Arts.

| Games | batch | FP32 | FP16 | FP32 / FP16 | top-10 overlap | HR@10 FP32 / FP16 (timed users) |
|---|---|---|---|---|---|---|
| MD-MFD (K = 50) | 1 | 14.11 | 15.91 | 0.89x | 0.9965 | 0.1125 / 0.1120 (2 lost, 1 gained) |
| MD-MFD (K = 50) | 64 | 2.49 | 2.00 | 1.25x | 0.9968 | 0.1031 / 0.1027 (3 lost, 0 gained) |
| MQL4GRec (GPU-constrained) | 1 | 115.49 | 131.92 | 0.88x | 0.9920 | 0.1030 / 0.1020 (2 lost, 0 gained) |
| MQL4GRec (GPU-constrained) | 64 | 52.76 | 53.16 | 0.99x | 0.9921 | 0.0972 / 0.0977 (1 lost, 4 gained) |

MD-MFD vs MQL4GRec (GPU-constrained), Games: batch 1 8.2x (FP32) / 8.3x (FP16); batch 64 21.2x / 26.6x.
Across the three datasets FP16 moves HR@10 by at most 0.001 and needs no BF16 fallback; it helps only MD-MFD at batch 64.

**SynGR, joint job on Arts (2026-12-20; job 27302661, NVIDIA A100-SXM4-80GB, 1 pass, same user subsets, code447 seed 42, own-rule checkpoint).** Compare
only within this job, never with the H200 table. Files `timing/r26_syngr/Arts/time_mdmfd_cfast_syngr_{fp32,fp16}.json`, equality `timing/r26_syngr/fp_equal.json`.

| Arts (A100) | batch | FP32 | FP16 | top-10 overlap | HR@10 FP32 / FP16 (timed users) | MD-MFD speedup FP32 / FP16 |
|---|---|---|---|---|---|---|
| MD-MFD (K = 50) | 1 | 19.57 | 21.59 | 0.9967 | 0.1250 / 0.1250 | |
| MD-MFD (K = 50) | 64 | 5.14 | 3.47 | 0.9964 | 0.1386 / 0.1384 | |
| MQL4GRec (GPU-constrained) | 1 | 144.45 | 165.06 | 0.9936 | 0.1185 / 0.1185 | 7.4x / 7.6x |
| MQL4GRec (GPU-constrained) | 64 | 65.50 | 67.22 | 0.9936 | 0.1338 / 0.1336 | 12.7x / 19.4x |
| SynGR (official Python trie) | 1 | 153.04 | 175.62 | 0.9926 | 0.0875 / 0.0880 | 7.8x / 8.1x |
| SynGR (official Python trie) | 64 | 80.51 | 79.65 | 0.9925 | 0.0917 / 0.0920 | 15.7x / 23.0x |

**Like for like (2026-12-20, job 27345630, NVIDIA A100-SXM4-80GB, 1 pass, same users): the SynGR numbers to quote.** The table above ran SynGR with the official Python trie constraint and MQL4GRec with our
GPU-side one, so its SynGR speedups (7.8x / 15.7x, 8.1x / 23.0x) are only vs SynGR's official code. Here SynGR uses the same GPU-side constraint (`SynGRfast`). Its top-10 lists equal the official ones for every user
(2,000 at batch 1, 6,400 at batch 64, FP32 and FP16: same order, 0 differences). Files `timing/r26_syngr/Arts/time_mdmfd_cfast_syngrfast_{fp32,fp16}.json`.

| Arts (A100) | batch | FP32 | FP16 | top-10 overlap FP16 / FP32 | MD-MFD speedup FP32 / FP16 |
|---|---|---|---|---|---|
| MD-MFD (K = 50) | 1 | 21.11 | 23.78 | 0.9972 | |
| MD-MFD (K = 50) | 64 | 5.17 | 3.53 | 0.9966 | |
| MQL4GRec (GPU-constrained) | 1 | 154.87 | 180.18 | 0.9936 | 7.3x / 7.6x |
| MQL4GRec (GPU-constrained) | 64 | 66.42 | 66.97 | 0.9936 | 12.9x / 19.0x |
| SynGR (GPU-constrained) | 1 | 154.97 | 181.72 | 0.9926 | **7.3x / 7.6x** |
| SynGR (GPU-constrained) | 64 | 66.76 | 67.52 | 0.9925 | **12.9x / 19.1x** |

SynGR costs the same as MQL4GRec at inference (same two beam searches). FP16 moves HR@10 by at most 0.0005. MD-MFD's batch-64 lead is smaller on the A100 than on the H200 (21.8x vs MQL4GRec), so never mix the two tables.
Instruments: 27357660 (queued); Games: after its code-setting training (driver 27345633).

### 26.5 Round 26b, Step 1: SynGR's pre-training and setup, code reading (2026-12-20, no runs)

Sources: SynGR `third_party/SynGR` @`60c76cb` (paths below are relative to it) and its git history; MQL4GRec @`5ad9c27` (prefix `MQL:`); arXiv 2605.18920v2 and
2504.05314 (HTML versions).

**Claims**

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | Pre-training setup | confirmed, one addition | six domains `script/pretrain.sh:17`; tasks `seqrec,seqimage` `:14`; 30 epochs, lr 1e-3, 2048 per device x 3 GPUs, wd 0.01, fp16 `:7-9,23,28-31,40`; plain `T5ForConditionalGeneration` `pretrain.py:65-68`; early stopping commented out `:92,130`; best checkpoint = `load_best_model_at_end`, no metric given, so validation loss `:122`, on the six domains' `seqrec` validation items `utils.py:257-261`. **Addition:** gradient accumulation defaults to 2 (`utils.py:84`), so the effective batch is 12,288, not 6,144. Schedule: constant after a warmup of about one epoch (`pretrain.py:94,106,110`) |
| 2 | Checkpoint path inside the MQL4GRec repo, own script writes `pretrain2`, so MQL4GRec's run is reused | partly | Paths confirmed: `script/finetune.sh:18`, `script/pretrain.sh:19`. Code identical: `pretrain.py` and `config/` have no diff; `Collator` and `SeqRecDataset` (all that pre-training uses) differ in comments / blank lines only. **But the path does not look like MQL4GRec's own run:** `ckpt_b2048_..._30` follows SynGR's naming (`pretrain.sh:19`, with the epoch suffix); MQL4GRec's script gives `ckpt_b1024_...` without it (`MQL:scripts/pretrain.sh:6,18`). SynGR's tokenizer log is under the same folder (`index/script/run_cross_rqvae.sh:1`), so that folder looks like the authors' working copy of MQL4GRec. Most likely their own pre-training with MQL4GRec's code; not provable from the repo |
| 3 | Tokenizer | partly | Confirmed: `--use_cross_rq`, 4 x 256, nine domains jointly incl. the three targets, item text / image embeddings only (`run_cross_rqvae.sh:3,10,16-17,21`; `index/datasets.py:163-200`). **Wrong:** contrast weights are not 0.001 in effect. The two flags are parsed (`index/main.py:49-50`) but not passed to the model (`:77-92`), so 1.0 / 1.0 applies (`index/models/cross_rqvae.py:28-29,142-143`). "MACRec-style": same class name and structure, but a different contrastive loss: SynGR pulls an item's own text and image together within the batch (`cross_rqvae.py:120-139`), whereas MACRec contrasts within each modality, with positives from the other modality's clusters (`cross_index/models/rqvae.py:98-150` of its repo). The README instead runs `index/script/run.sh`, i.e. MQL4GRec's two separate RQ-VAEs. **Shared vocabulary:** needed for the transfer to mean anything, not enforced by the code: pre-training adds the full `<a_0>...<D_255>` list whatever the tokenizer (`data.py:87-96`), so mismatched SIDs would load silently. The file names do differ: `.index_lemb.json` (`pretrain.sh:11`) vs `.index_lemb_256_dis_all_right.json` (`finetune.sh:7`) |
| 4 | Fine-tuning and selection | confirmed for the current script | `finetune.sh:11,18,30-45`; `finetune_mask.py:120,146-147,156`. Validation loss is the plain cross-entropy, no synergy term (`models/model.py:97`). `--temperature` is parsed but never passed (`finetune_mask.py:83-97`); the default 0.07 is the same value. Only training and validation data are loaded (`utils.py:164-213`). See "Shipped task list" below |
| 5 | Evaluation | confirmed | trie `test_ddp_save.py:69-75`, beam 20 on both lists `finetune.sh:47-78`; `--filter_items` sets out-of-catalog IDs to -1000 (`evaluate.py:40-43`), which never happens under the trie; no history filtering. `test_ddp_save.py` and `evaluate.py` have no diff with MQL4GRec; `ensemble.py` differs only in taking the beam size from the argument instead of a fixed 20, so the merge is identical at beam 20 |
| 6 | No released checkpoint or tokenizer | confirmed | nothing in the README or file tree (only the T5 text vocabulary in `config/ckpt`). MQL4GRec's README does link a Google Drive folder with pre-trained checkpoints (`MQL:README.md:39-40`; contents not opened) |

**Open questions**

- **a. Batch.** Shipped: 2 GPUs x 2,048 x accumulation 2 = **8,192** (`finetune.sh:13,24`, `utils.py:84`), 8x the paper's 1,024. The sources disagree: the paper says both "fix the batch
  size to 1024" and "selected from {512, 1024}"; the README lists {128, 256, 512}. The shipped alpha 0.1 is also outside the paper's grid (max 0.009).
- **b. Target data in pre-training.** None in the sequences: only the six source domains are read, for training and validation (`utils.py:222-261`), and each source user's last two items are
  left out of training. Three qualifications: (i) the joint tokenizer does see the content of all target items, incl. items that occur only as test
  targets (no interactions; our target-only tokenizers do too); (ii) the same Amazon reviewer, or an item listed in two categories, may appear in a source and a target domain.
  The processing neither removes nor links them, and we do not have the source data to count them; (iii) no global time cut, so source interactions can be later than target test interactions.
- **c. Data processing.** No difference: `amazon18_data_process.py` and `utils.py` in `data_process/` have no diff with MQL4GRec (same filtering, 5-core, duplicate removal, leave-one-out). Both ship
  with the domain list set to `['Home']` (`amazon18_data_process.py:283`), so neither reproduces the nine domains without an edit. MQL4GRec's released Instruments interactions are byte-identical to ours.
- **d. Other fine-tuning differences from MQL4GRec** (its `finetune.py` is unchanged in SynGR; `finetune_mask.py` changes the model, collator and one DDP flag):
  (1) tasks: SynGR drops `item2image`, `image2item` and `fusionseqrec` and adds `seqitem2image`, `seqimage2item`, which together are what `fusionseqrec` samples at random, so twice as many cross-modal examples (`data.py:638-683`);
  (2) tokenizer: cross-modal, vs two separate RQ-VAEs;
  (3) batch 8,192 vs 512 in MQL4GRec's paper (its script leaves the variable undefined); (4) fp16 on vs off;
  (5) the triple-view loss covers every example of a batch that contains a masked task, not only the masked ones (§26.0 item 10);
  (6) different pre-training batch (12,288 vs 8,192 in MQL4GRec's script, 4,096 in its paper).
  Same: backbone config, lr, wd, cosine schedule, warmup ratio, epochs, patience, selection rule, seed default 42.
- **e. Selection on test.** Nothing in the code selects on test: one test pass after training (`finetune.sh:47-86`), one seed, one prompt, so its mean / min / max are the same number. What cannot be ruled out:
  no released script computes validation HR or NDCG (`load_test_dataset` always uses `mode="test"`, `utils.py:265-273`), while the paper says configurations were "selected based on validation performance"
  without naming the metric; `test_ddp_save.sh:12` and `ensemble.sh:12` point at hand-picked, time-stamped run folders. This is missing information, not evidence of test selection. The paper gives no seeds or variances.

**Shipped task list (found in the git history).** From the first commit (2026-01-23) until 2026-08-12, `finetune.sh` listed `seqrec,seqimage,seqitem2image,seqimage2item,item2image,image2item`, without `masktext` / `maskimg`.
With those tasks no example has a unimodal input, the collator passes `None` (`collator.py:122-123,145-155`) and the model takes the plain T5 path (`models/model.py:97-103`): no masking, no synergy loss.
So the command shipped for those months did not train SynGR's method. Commit `60c76cb` (the one we use) fixed the list. Which list produced the paper's numbers is unknown.

**Sanity check of the pre-training argument (user's inference): the conclusion holds, with these corrections.**

- 0.1768 / 0.1375 = 1.2858: confirmed (SynGR Table 1; 0.1375 is MQL4GRec's Table 1 value).
- 0.1291 is not from MQL4GRec's paper: it is MACRec's rerun of MQL4GRec without pre-training, so 0.1291 -> 0.1375 mixes two papers. MQL4GRec's own ablation (Tables 4 and 8, same tasks with vs without pre-training, before
  merging the lists) gives nearly the same: Instruments text +0.0080, image +0.0042. Its other domains gain less: Arts +0.0021 / +0.0006, Games -0.0015 / -0.0030.
- 0.1247 + 0.008 = **0.133** (0.1328 as a ratio, 0.1331 with +0.0084), not 0.135. About 0.044 of the 0.052 gap to 0.1768 would remain.
- "Pre-training alone is unlikely to explain the gap" is reasonable, not proven: it assumes SynGR gains from pre-training about as much as MQL4GRec, and SynGR reports no run without pre-training.
- Other open differences between our run and theirs: transformers 4.47 instead of 4.45 (their README warns of "a significant decline" above 4.45; our 4.45 runs were cancelled before starting, so this is untested for SynGR),
  the 9-domain tokenizer, and hyperparameters the paper leaves unstated.
- **Their Instruments row is unusual in itself.** If hits do not become more frequent from rank 2 to rank 5, HR@1 0.0850 and HR@5 0.1321 imply NDCG@5 >= 0.1079; the reported value is 0.1045 (Arts: >= 0.0923 vs 0.0919, Games consistent).
  Rounding cannot explain it. It would need more hits at ranks 4-5 than at 2-3. The four of our own rows checked (SynGR Arts code / paper and Instruments paper, MQL4GRec Instruments), and the published TIGER, MQL4GRec and MACRec rows on all three datasets, satisfy the bound, but the copied MISSRec rows (and one FDSA, one P5-CID row) do not.
  It is a reason for caution about the Instruments numbers, not proof of an error.
- SynGR's Table 1 compares pre-trained SynGR and pre-trained MQL4GRec with MACRec's 0.1363, from a paper that trained MQL4GRec without pre-training for fairness; the gain over MACRec there may thus include pre-training.

**For the write-up.** Supported: SynGR's published numbers use six-domain pre-training and a nine-domain tokenizer, ours use target data only, so the two are not directly comparable. Not supported by this step: that the
published numbers are wrong or were selected on test.

**Checkpoint rules and evaluation schedule (user, 2026-12-21; all datasets, both SynGR settings, and the Instruments ablation runs).** Primary SynGR number = SynGR's own rule (lowest validation loss).
Cross-check = our rule (best validation HR@10), on every 4th epoch from epoch 40: 24 / 18 / 40 checkpoints for Arts / Instruments / Games in the paper setting instead of 66 / 55 / 98 (every 2nd epoch). The three
Arts snapshots already evaluated (epochs 2–6) are outside this schedule and not used. The schedule is fixed in `sbatch/tools/syngr_report.py` (`SNAP_START`, `SNAP_STEP`). The T2 gate uses our rule on this schedule.
GPU order (user): Instruments ablation runs > Arts + Games ablation runs > round 27 > other SynGR evaluations > MACRec+EMA tests; set with `sbatch --nice` at submission (`EVAL_NICE` in the stage scripts).

### 26.6 Round 26: SynGR ablation (two single-change runs; seed 42, paper setting; Instruments, then also Arts + Games) — running

Name of this job set (user, 2026-12-20): **"Round 26: SynGR ablation"** (earlier called round 26b, Step 2).

**Transformers version of the existing SynGR runs: 4.47.0, all six** (`transformers_version` in every run's saved config; also in the gate files `syngr/gate/<run>/<D>/smoke.json` and, for the
Instruments paper run 27067763, `transformers_pin` 447 with an empty PYTHONPATH in `run_cmd.json`).

Reference = the existing run `syngr/Instruments/paper447/seed42`. Each variant changes one thing, by flag / environment only (new launcher `sbatch/syngr/syngr_var.sbatch`: same wrapper, SynGR snapshot and command line):

| run | change | run dir | status |
|---|---|---|---|
| 1 | transformers 4.45.0 (`envs/syngr_tf445` on PYTHONPATH; shared overlay read-only) | `paper445` | queued: 27420952. Needed a two-line change in our wrapper (user OK): `training_step` passes `num_items_in_batch` on only when it is set, because 4.45 has no such argument (crash shown by CPU check 27417686). No SynGR file changed; for 4.47 the call is equivalent (None is its default), CPU comparison (101 users, 46 steps): old vs new wrapper on 4.47 identical (weight difference 0); on 4.45 the new wrapper = the older one without the call (difference 0). On 4.45 a resume after an interruption is close but not exact (loss difference 5e-4), so the run should finish in one part (24 h limit) |
| 2 | `--alpha 0` (masking and unimodal views stay, incl. their cross-entropy) | `papera0447` | queued: 27417870 |

Evaluation: `sbatch/syngr/syngr_var_stage.sbatch` + `sbatch/tools/syngr_var.py`, both checkpoint rules (own = lowest validation loss, the primary number; ours = best validation HR@10 over every 4th epoch from epoch 40, a cross-check), paired test
differences vs the existing run, MQL4GRec and MD-MFD (seed 42). The existing run has only its own-rule result so far; its 18 snapshot validations are part of the trimmed sweep (stage 27485817 → 27485820).
The report tool reproduces the known own-rule contrast (existing − MQL4GRec HR@10 -0.0054 [-0.0085, -0.0023]).

**Arts and Games added (user, 2026-12-21)**, same two changes, seed 42, one run per GPU:

| dataset | alpha 0 (training → evaluation) | transformers 4.45.0 (training → evaluation) | existing run, own rule, test HR@10 / NDCG@10 |
|---|---|---|---|
| Arts | 27475746 → 27475833 | 27475747 → 27475834 | 0.1153 / 0.0818 |
| Games | 27475748 → 27475835 | 27475750 → 27475836 | pending (27406591) |

Evaluation on Arts and Games uses the lowest-validation-loss checkpoint only (`VAR_OWN=1`; SynGR's own rule), so 2 evaluations per run instead of one per snapshot. The snapshots are kept, so our rule can be
added later. Games trainings have a 40 h limit (the existing run took 29 h). Existing Arts run − MQL4GRec: test HR@10 -0.0114 [-0.0142, -0.0085]; − MD-MFD: -0.0190 [-0.0221, -0.0157].

## 27. Round 27: MusicRec-style tokenizer in the plug-in setting (appendix; user spec 2026-12-20) — running

**What it is.** "MusicRec-style tokenizer (content only), our reimplementation": the tokenizer of MusicRec (Zhao et al., AAAI 2026, pp. 16459–16467; no public code) without its collaborative
alignment, put into the plug-in setting of PLUGIN_REPORT (IDs trained with MQL4GRec's multi-task recipe). Everything but the tokenizer is identical to the plug-in runs. We do not cite MusicRec's numbers:
the paper adds collaborative signals (SASRec embeddings), which we do not reproduce. Seed 42.

- **Row A**: MusicRec-style tokenizer, Arts / Instruments / Games (`baselines/<D>/musicrec/seed42`).
- **Row B**: the existing plug-in (MD-RQ-VAE 1+2+2, main variant) on Games (`baselines/Games/plug122/seed42`); Arts / Instruments: PLUGIN_REPORT §3. Only 1+2+2, the better plug-in and MD-MFD's own IDs.

**Tokenizer** (`macrec/cross_index/models/musicrec_tok.py`, driver `musicrec_tok.py`): z_t, z_i in R^32 from per-modality MLP encoders; Linear([z_t; z_i]) in R^64; shared residual quantization 2 x 256 in R^64;
the remaining residual split into a text and an image half, each with its own 2 x 256 codes in R^32; text decoded from (text half of the summed shared codes + text codes), image likewise; loss = both MSEs + quantization losses (mu 0.25).
IDs: text `<a_s1><b_s2><c_a><d_b>`, image `<A_s1><B_s2><C_A><D_B>` (shared codes = separate token sets in the two IDs).
Training = MD-RQ-VAE a05's own loop and settings (target dataset only, inputs scaled to unit RMS, encoder widths, AdamW lr 1e-3, wd 1e-4, batch 2,048, 500 epochs, final epoch, dead-code reset every 10 epochs until 400, seed 42).
Collisions = the plug-in's two steps: distance reassignment of the full ID, then of each view; the shared codes never change.

**Choices where the description of the paper leaves room.** We worked from the user's summary of Eqs. 2–9; the PDF could not be downloaded here (AAAI's bot check), so items 1–4 were not checked against the text.
1. Gradient through the residuals: as in the RQ class of all tokenizers here (straight-through; the residual itself carries no gradient). MD-RQ-VAE differs: its branches also take the modality latents.
2. Weight of the quantization losses: mean over levels and over the three quantizers, weight 1 (MD-RQ-VAE's convention), not a sum.
3. "Last shared residual" = what is left after both shared levels.
4. The projection is one linear layer, 64 -> 64, with bias; the first 32 dimensions are the text half.
5. Input scaling, k-means initialization, dead-code reset: from MD-RQ-VAE (not in the summary).
6. Collision handling: not specified in the paper; the plug-in's rule.
7. Checkpoint rule of the generator: the plug-in's (lowest validation loss, patience 10), because the spec asks for a generator identical to the plug-in runs; this is NOT MD-MFD's validation-HR@10 rule.
8. Generator size: the plug-in's T5 config (d_model 128, 4 + 4 layers); the paper says T5-small.
9. The paper's multi-modal generation task (interleaved text + image history) has no counterpart in the plug-in task list (seqrec, seqimage, item2image, image2item, fusionseqrec), which stays as it is.

**Checks before training:** the view builder must reproduce the plug-in's locked view files from the MD-RQ-VAE IDs (27421887); config dry runs vs MQL4GRec (only index and vocabulary may differ), file hashes and 5 real optimizer steps inside each training job.

**Jobs:** tokenizers 27421883 / 84 / 85 (Arts / Instruments / Games, CPU), Games plug-in views 27421891 -> training 27421962 (Arts + Instruments), 27421961 (Games, both rows) -> evaluations 27421963–68 -> report 27421969
(`sbatch/tools/r27_report.py` -> `geo/r27_report.{json,txt}`). GPU jobs submitted with nice 500, i.e. behind all round 26 jobs. One watcher for rounds 26 and 27 (`sbatch/tools/syngr_watch.py`).

**Tokenizer results (2026-12-20, 500 epochs, CPU 13–16 min each; `r27/<D>/views.json`).** The view-builder check passed: it reproduces the plug-in's locked Instruments files exactly (27421887).
Collision rate = 1 - distinct IDs / items, on the raw codes, before any reassignment; the shared codes never changed and every final text and image ID is unique.

| dataset | codes used per level (of 256) | perplexity, shared 1 / shared 2 / specific levels | collision: full ID | text ID | image ID | items changed in the view step, text / image | reconstruction cosine, text / image |
|---|---|---|---|---|---|---|---|
| Arts | 256 at all 6 levels | 219 / 247 / 241–244 | 1.30% | 2.41% | 3.27% | 172 / 251 | 0.963 / 0.895 |
| Instruments | 255 (shared 1), else 256 | 211 / 246 / 237–242 | 0.74% | 1.30% | 2.03% | 57 / 106 | 0.959 / 0.915 |
| Games | 256 at all 6 levels | 218 / 241 / 226–237 | 1.32% | 2.23% | 6.38% | 239 / 787 | 0.950 / 0.916 |

MD-RQ-VAE 1+2+2 for reference: full-ID collision 0.57% / 0.38% / 1.02%, reconstruction cosine 0.968 / 0.914, 0.960 / 0.915, 0.956 / 0.918 (Arts / Instruments / Games), with one code fewer per item (5 vs 6)
and view IDs of 3 instead of 4 codes. Games plug-in views (Row B): 280 text and 1,503 image IDs changed (3.89% / 19.18% of items share a view before), all unique.
