# AGENTS.md: mmgen

Read this first. It is the single entry point for any agent or new contributor working in this repo.
**Keep it current: every change that adds or moves a file, changes a setup step, a path, a convention,
or a result must update this file in the same commit** (see §12).

Last updated: 2026-12-21 (**PAPER_REPORT §5.2 ablation table: lr 5e-4 rows (Instruments 3, Arts 1) added, validation-picked lr marked**; **PAPER_REPORT §7.5: FP32 vs FP16 latency table (H200, 3 datasets) + SynGR A100 like-for-like**; **SynGR: own rule = primary number, our rule = cross-check on every 4th epoch from 40; GPU order Instruments ablations > Arts / Games ablations > round 27 > SynGR evals > MACRec+EMA (§26.5 end)**; **SynGR ablation (§26.6) extended to Arts + Games, own rule only: 27475746–48, 27475750**; **round 27 started (§27): MusicRec-style tokenizer, content only, in the plug-in setting + Games plug-in; behind round 26 in the queue**; **Round 26: SynGR ablation (name set by the user; §26.6): SynGR Instruments s42 with alpha 0 (27417870) and with transformers 4.45.0 (27420952) queued, §26.6**; **round 26b Step 1 done: SynGR pre-training / setup claims checked in its code, §26.5**; **SynGR s42 interim, own rule: Arts test HR@10 0.1153 paper / 0.0887 code, Instruments 0.1247 paper, all below MQL4GRec, §26.2**; **SynGR latency on Arts, like for like (A100): MD-MFD 7.3x / 12.9x faster at batch 1 / 64 (FP32), lists identical to official inference, §26.3**; **§26.3 T3 latency: H200 done on all 3 datasets**; **E-attn done: below TIGER (text) and E-raw, no seeds; chain under F done at both lrs (fair row lr 5e-4: test HR@10 0.1089 / 0.1225 / 0.0926)**; **ablation work PAUSED by the user until SynGR settles (MD-MFD may change after §26 T2); SynGR seed 42 + T3 first; no Dec 20 freeze**; **round 26 started: SynGR (ICML 2026) vendored at `third_party/SynGR` @60c76cb, target-domain-only reproduction (tokenizer + fine-tuning, no pre-training) through wrappers; FP32 / FP16 latency; PAPER_REPORT wording**; **`docs/PAPER_REPORT.md` added: paper-aligned main-line report (MD-MFD naming, master table, sources); §25.7 interim ablations under F, Arts + Instruments seed 42: test HR@10 F − no-init +0.0155 / +0.0214, − no-item-level +0.0065 / +0.0217, − no-multi-view +0.0058 / +0.0032**; **§25.10.1 E-attn tokenizer done (pre-norm): first level between text and image (AMI vs TIGER-text 0.46–0.57, vs TIGER-image 0.39–0.50), 45–63 first-level codes, collisions 9.0% / 9.0% / 28.1% (Arts / Instruments / Games); downstream running; §25.7 ablation gates passed, packs queued**; **§25.10 E-attn started: E's tokenizer with MD-RQ-VAE v1's cross-attention fusion of per-modality projections + two-head reconstruction, new SID set e_attn/<D>/, TIGER downstream at lr 5e-4 / 1e-3 (`sbatch/eattn/`)**; **§25.8 main table FINAL (TIGER-text row = own lr, the better lr on pooled 3-dataset validation; lr 1e-3 side row); §25.6 C + EMA final: +0.0004 vs C pooled test HR@10 (n.s.), F − C + EMA +0.0061 (CI > 0, every dataset)**; **§25.8 main table (3 × 3, every metric): F = r25_sel__ema999hr test HR@10 Arts 0.1329 / Instruments 0.1359 / Games 0.1067; F − C pooled HR@10 +0.0060, NDCG@10 +0.0041, F − D +0.0055 / +0.0041 (all CI > 0); §25.9 1c on F +0.0007; §25.6 C + EMA ≈ 0 on test (Games pending); §25.7 ablations under F (no codebook init / no item-level input / no multi-view / chain) at lr 2e-3 and 5e-4 running; TIGER-text lr 1e-3 seeds queued**; **§25.5: EMA-by-HR at 3 seeds (Games s43 pending): test HR@10 Arts 0.1329 / Instruments 0.1359 / Games 0.1071 vs C 0.1262 / 0.1310 / 0.1010, all per-seed CIs vs C > 0; C + EMA control running**; **§25.2: EMA 0.999 + validation-HR@10 checkpoint +0.0047 test HR@10 vs M (seed 42, CI > 0), seeds pending**; **round 25 started (§25): T1 checkpoint by validation HR@10 + T4 EMA (`sel`), T2 schedule / batch / beta2, T3 capacity at lr 1e-3, E9k4 lr search; screening = pooled 3-dataset seed-42 validation; packs now train AND evaluate on the same GPU (`sbatch/r25/pack_r25.sbatch`)**; **§24.8 4b done: A01 / C033 / E9k4 at lr 2e-3 all below M on pooled valid (none qualifies, nothing chained); test C033 / E9k4 tie M, A01 below; round 24 complete**; **main method = P1a at lr 2e-3 (§24.7; §19 = previous, lr 5e-4)**: 3 × 3 pooled test vs C HR@10 +0.0019 / NDCG@10 +0.0013, vs D +0.0014 / +0.0013, all CI > 0, validation ties; §24.8 4a: 1c adds nothing on test HR@10; §24.5 done: C lr 3e-4 below own, C / D stay at own settings; latency on the lr 2e-3 checkpoint = P1a's (§23 carries over); §24.6 on 3 datasets: only full P1a gains from lr 2e-3 pooled (+0.0034), all diff-in-gains CI > 0, V2-MFD gains on Games only; round 24, §24: **3 datasets × 3 seeds: P1a lr 2e-3 − C test HR@10 +0.0019 [+0.0007, +0.0030], NDCG@10 +0.0013 [+0.0007, +0.0020], no dataset below C — goal met on test, not significant on validation** (§24.1.4); **§24.6: only full P1a gains from lr 2e-3 (no-init −0.0057, V2-MFD −0.0183, chain −0.0243 test HR@10; all diff-in-gains CI > 0)**; §24.5 C lr 3e-4 below own on Arts, Instruments eval re-running; baseline lr grid done — C / D best at their own settings, so P1a lr 2e-3 > C seed 42 stands (HR@10 and NDCG@10 CI > 0), vs D NDCG only; lr peak 2e-3, A2 / A+B worse, best = lr 2e-3, Games s42 tie; §24.5 C lr 3e-4 and §24.6 lr-specificity (chain / V2-MFD / P1a-noinit at lr 2e-3) queued; round 22 DONE, §22.8–22.11 written: E9k4 beats A01/P1a on pooled valid, ties on test, not promoted; round 23 DONE, §23 written: P1a-opt 7–9× faster than C-fast at batch 1, 21–28× at batch 64/256; round 22 E8/E9/E10 done, E9k4 seeds running; §21.9 3×3 table done; round 22: E1–E7 done, E8 / E9 queued; main method P1a §19 at K_f = 50, §20 Tasks 0–3 + K_f check, Task 2 on Instruments/Games pending (lowest priority), §21 Arts done, regime controls / combos / seeds / gain diagnostics running; codebook-geometry runs §14, disentangling AB2 §15, item-level encoder structure §16, V2-MFD follow-ups §17, top-10 diversity and LR-schedule check §18 in `docs/MFD_REPORT.md`).

---

## 1. What this project is

Research on **multi-modal generative recommendation with semantic IDs (SIDs)** on the Amazon
benchmarks **Instruments, Arts, Games** (about 6k–14k items each). The main line is:

- **MD-RQ-VAE**: a tokenizer that turns each item's text and image embeddings into a SID with a
  **shared** code `f` plus **text-specific** and **image-specific** codes. Text is reconstructed
  from `e_f + e_t` and image from `e_f + e_i`. See `docs/MDRQVAE.md`.
- **MFD (Modality-Factorized Decoding)**: a decoder that predicts `f`, then the text and image
  branches **in parallel**, conditionally independent given `f`. It drops the chain's `t → i`
  edge and builds candidates compositionally with a catalog constraint. See `docs/MFD.md`.

Baselines to compare against: **TIGER**, **MQL4GRec**, **MACRec**. The working codebase is
**MACRec** (`macrec/`). The old GRID/Tmall codebase is kept **read-only** in `legacy/grid/` as
reference. Behavior modeling, rerankers, history forcing and Tmall pipelines from the old project
are reference-only, not part of the main line.

**Current status (2026-10-31):**
- Repo, docs and environment are done.
- The TIGER smoke test on Instruments passes.
- **Baseline reproduction done** (report: `docs/BASELINE_REPORT.md`, numbers in §7).
  MQL4GRec matches on all three datasets (3 seeds). MACRec (paper setting) matches on Instruments,
  misses Arts/Games by 4.5–6.3% and ties MQL4GRec everywhere. TIGER-text and MACRec-as-shipped miss
  on Instruments and were not extended. Open questions for the user: report §9.
- **Baseline decisions (2026-10-26, report §0):** our reproduced numbers are the reference
  (published ones listed alongside); `macrecpaper` is the official MACRec; TIGER is accepted as our
  reading of the paper; data and features are frozen (Games banner images kept).
- **Done:** TIGER A/B on Arts/Games (seeds 42–44) and Instruments seeds 43/44 (in `docs/BASELINE_REPORT.md`).
- **MD-RQ-VAE built (2026-10-27)**: `macrec/cross_index/models/mdrqvae.py`; final configs a05
  (1+2+2) and a06 (1+3+3), attempt log `docs/MDRQVAE_LOG.md`.
- **Official MD-RQ-VAE SID (2026-10-27):** the distance-reassigned index with no trailing token
  (`<D>.index_md122_a05_ep500_reassign.json`, 5 tokens; `<D>.index_md133_a06_ep500_reassign.json`,
  7 tokens). Tokenizer checkpoint = final epoch (500), no selection (`final.pth`). The
  `*_a0X_reassign.json` files (no `ep500`) are the superseded best-collision sets, kept as controls.
  Rule and the six frozen v1 sets (path + SHA-256) in `docs/MDRQVAE.md` §A2; all six are
  final-epoch sets (Games 1+3+3 accepted at 2.02% excl. CMI). **v1 is LOCKED (2026-10-28)**:
  never overwrite; changes become v2. Check the data-dir index against `index.sha256` before runs.
  Recipe to train the SIDs yourself: `docs/MDRQVAE.md` A3. A retrained set has the same quality but
  not identical codes (expected and acceptable; acceptance list in A3.7). Reported numbers used the
  locked v1 files. Chain and MFD runs must use the same set. The `index_md122_a05.json` /
  `index_md133_a06.json` files (extra `<x_k>` token) are kept only as the comparison point.
- **Instruments Step 3 done (2026-10-28), report `docs/MDRQVAE_REPORT.md`:** chain decoder on the
  official SID, seed 42, test HR@10 / NDCG@10: MD 1+2+2 0.1181 / 0.0932 (better config; 6 decoder
  passes), 1+3+3 0.1161 / 0.0916; E-norm 0.1055 / 0.0822; E-raw 0.1132 / 0.0870. Token vs
  reassignment: within seed noise, one decoder pass fewer.
- **Arts/Games chain decoder done (2026-10-30), report §5.1:** seed 42, test HR@10 / NDCG@10:
  Arts MD 1+2+2 0.1059 / 0.0739 (1+3+3 0.1027 / 0.0726) vs A 3-seed 0.0986 / 0.0661, E-norm
  0.0825 / 0.0520; Games MD 1+3+3 0.0899 / 0.0475 (1+2+2 0.0885 / 0.0468) vs A 0.0885 / 0.0471,
  E-norm 0.0843 / 0.0454. MD > E-norm everywhere; MD ≥ A (Arts within A's seed spread, Games tie);
  C/D single lists stay above MD. Evals 21382066–21382069 all ran on H200 (cost comparable).
- **E-raw done on Arts/Games (2026-10-30):** 0.0902 / 0.0565 and 0.0859 / 0.0448; MD beats E-raw and
  E-norm on every dataset (report §5.1).
- **C/D-gap controls (done 2026-10-31, seed 42, Instruments + Arts; report §5.2):** (1) C's MQL4GRec SIDs
  trained seqrec-only with TIGER settings, one run per modality (`mqltext`, `mqlimage`; train
  21422951, evals 21422953–56); (2) MD 1+2+2 v1 SID with C-style multi-task training, one SID
  sequence (`mdmt122`, `macrec/md_mt_data.py`: seqrec + mdshared/mdtext/mdimage + mdtrans; train
  21422952, evals 21422957–58). Report optimizer steps and training examples next to metrics
  (`sbatch/tools/train_examples.py`). Why: C/D's single lists come from multi-task models, so they
  are not single-modality controls; decoding is identical for all runs. **Result:** C's SIDs alone
  are 0.003–0.010 HR@10 below TIGER's; C's multi-task recipe adds +0.019 to +0.031 (the whole C/D
  lead); copied onto MD's single sequence it does not help (−0.005 HR@10 on both datasets).
- **MFD stage 1 done (2026-10-31), report `docs/MFD_REPORT.md`:** two-branch decoder on Instruments 1+2+2 v1,
  seed 42, same recipe as the MD chain-decoder control (train 21515330, eval 21515331, paired 21528838 →
  `mmgen_runs/mfd/Instruments/mfd122_stage1/seed42/`). All sanity checks pass. Test HR@10 / NDCG@10:
  joint 0.1177 / 0.0923, C-style merge 0.1183 / 0.0926, chain 0.1181 / 0.0932; paired 95% CI of
  joint − chain HR@10 [−0.0036, +0.0026]: a tie, with 3 passes and 6.7 ms/user vs 6 passes and 25.3 ms/user
  (H200). Limit = coverage via f prediction: the target f is outside the top 20 for 65% of users in both
  models (f top-20 0.346 vs 0.352); on the same covered users MFD ranks 0.013 HR@10 below the chain but
  covers more users.
- **Seed policy:** seed 42 only while iterating. The final paper comparisons (MD-RQ-VAE vs E, MFD
  vs chain decoding) need 3 seeds (42/43/44), at least on Arts: TIGER-text's Arts seed spread
  (HR@10 0.0931–0.1061) is larger than the differences we expect to measure.
- **MFD stage 1** lives in `macrec/mfd_*.py` (new files); report `docs/MFD_REPORT.md`.
- **MFD Parts A–C done (2026-10-31, seed 42), `docs/MFD_REPORT.md` §7–§12** (paired CIs: `mmgen_runs/mfd/paired_parts.json`).
  Test HR@10 / NDCG@10:
  - A: MFD 1+3+3 0.1196 / 0.0931 (4 passes, 21.4 ms/user) vs 1+3+3 chain 0.1161 / 0.0916 (8, 32.0).
  - B (chosen on valid): 1+2+2 K_f=100, w=1/0.5/0.5 → 0.1210 / 0.0936 (29 ms/user); 1+3+3 K_f=256, w=1/1/0.5 →
    0.1221 / 0.0938 (169 ms/user). The gain is mostly the weights (trust f more), not K_f.
  - C: multi-view history augmentation helps MFD (+0.003 HR@10) not the chain (+0.0007 / +0.0001). Best MFD (aug +
    Part B setting) vs chain: Instruments 0.1237 vs 0.1181, +0.0056 [+0.0025, +0.0088]; Arts 0.1066 vs 0.1059, tie.
    Plain Arts MFD (K_f=20) is below the chain: 0.0990 vs 0.1059.
  - Limit: f prediction (top-1 ≈ 0.10, top-20 0.35–0.41 for every model, ±0.01 with augmentation); still −0.007
    (Instruments) / −0.017 (Arts) HR@10 below D's best single list. Next: seeds 43/44, cost-capped K_f rule.
- **MFD with C's task mix done (2026-11-02, Instruments, seed 42), `docs/MFD_REPORT.md` §13:** A = seqrec + seqimage +
  fullseqrec (full-view → both branches; code id `mt_fusionseqrec`, NOT C's fusionseqrec), B = A + item2image/image2item,
  C = A + crossseqrec (C's fusionseqrec, the cross-modal coin flip). Test HR@10 at K_f=100, w=1/.5/.5: A 0.1227, B 0.1202
  (CI < 0 vs mv), C 0.1245 vs mfd122_mv 0.1237 (ties). f prediction unchanged. Arts rule (valid > 0.1560) not triggered.
- **Codebook-geometry-aware T5 done (2026-11-05, seed 42), `docs/MFD_REPORT.md` §14–§15:** SID code embeddings = P_level ·
  codebook vector + delta (tied head). Test HR@10, MFD mv recipe at K_f=100, w=1/.5/.5, control → codebook init + soft f (AB2):
  Instruments 0.1237 → 0.1239 (none), Arts 0.1066 → 0.1180 (+0.0114, CI > 0), Games 0.0908 → 0.0962 (+0.0053, CI > 0, valid CI
  touches 0). Arts disentangled: codebook init alone (V2) equals AB2; shuffled init + soft (V1) +0.0066; uniform label smoothing
  (V3) +0.0037, not carried to Instruments/Games; geometric small-T labels (V4) add nothing. Near-miss unchanged; early stopping
  not the cause. Runs: `mmgen_runs/geo/<D>/chain122_<VAR>/`, `mmgen_runs/mfd/<D>/mfd122_mv_geo<VAR>/`.
- **Item-level encoder structure done (2026-11-05, chain, seed 42), `docs/MFD_REPORT.md` §16:** E1 slot + recency embeddings worse
  (valid −0.0067 / −0.0022); E2 one summed vector per item ties (+0.0002 / −0.0007; Arts NDCG +0.0034 on test) with 5× fewer
  positions. MFD extension not triggered. 5 history items reach the 20-item result. Runs: `mmgen_runs/struct/<D>/`.
- **V2-MFD follow-ups done (2026-11-07, seed 42), `docs/MFD_REPORT.md` §17:** single changes on V2-MFD (MFD mv + codebook init) on
  Arts: item-level encoder input (P1a, `enc_struct.ItemMFDT5`) +0.0035 valid / +0.0044 test HR@10 (CIs > 0); f loss × 2 / × 3 and the
  offset penalty do not help. BEST chosen on validation: Instruments V2-MFD, Arts and Games P1a. Test HR@10 / NDCG@10, BEST vs C seed 42
  merged: Instruments 0.1269 / 0.0981 vs 0.1301 / 0.0998 (−0.0033 [−0.0064, +0.0000]), Arts 0.1227 / 0.0904 vs 0.1267 / 0.0897
  (−0.0040, CI < 0; NDCG ties), Games 0.1009 / 0.0534 vs 0.1016 / 0.0544 (tie); 3 decoder passes, 15–38 ms/user. C + codebook init
  (Arts, `geo/Arts/c_geo`) gains too: merged 0.1304 / 0.0931 (+0.0037, CI > 0). Tables + CIs: `sbatch/tools/sec17_18.py`.
- **Main method = P1a (2026-11-07), `docs/MFD_REPORT.md` §19 (reproduction: commits, SID hashes, hyperparameters, commands,
  expected numbers):** V2-MFD (MFD + multi-view history + codebook-initialised code embeddings) + item-level encoder input,
  setting (ii) K_f = 100, w = 1/.5/.5. Seed 42 test HR@10 / NDCG@10 vs C seed 42 merged: Instruments 0.1291 / 0.1006 vs 0.1301 /
  0.0998 (−0.0011 [−0.0044, +0.0022]), Arts 0.1227 / 0.0904 vs 0.1267 / 0.0897 (−0.0040 [−0.0071, −0.0009]), Games 0.1009 /
  0.0534 vs 0.1016 / 0.0544 (−0.0006, tie); 3 passes, 15–20 ms/user vs C's 35–43; same batch as C (1,024), ~half of C's steps.
  V2-MFD and §13–§18 runs are ablations.
- **§20 (2026-11-08, partly done), `docs/MFD_REPORT.md` §20:** Task 0: the loss to C is cross-f ranking, not f recall (target f kept
  for 96–99% of the users C gets and we miss; in its own bucket's top 10 for 94–99%); oracle "true f gets the top f's log P(f)"
  triples HR@10 (0.33–0.36), keeping the true f adds nothing. Task 1: test-time view ensemble in the f term only (1c), chosen on
  valid, +0.0013 to +0.0023 test HR@10 on Instruments/Arts at no cost (Instruments 0.1314 / 0.1021 vs C 0.1301 / 0.0998, NDCG CI > 0),
  nothing on Games; full ensemble (1b) costs 44–60 ms/user. **1c adopted as an inference option (§19.7).**
  **Task 3 (seeds 42/43/44, §20.5)**, test HR@10 / NDCG@10 mean ± std: P1a+1c Instruments 0.1305 ± .0008 / 0.1017, Arts 0.1243 ±
  .0005 / 0.0917, Games 0.1001 ± .0009 / 0.0530 vs C 0.1310 / 0.1006, 0.1262 / 0.0898, 0.1007 / 0.0537: ties C on HR@10 for every
  seed (paired CIs vs C of the same seed include 0), above C on NDCG@10 on Instruments/Arts; 1c's α is not stable across seeds.
  **K_f (§20.6):** K_f = 50 equals K_f = 100 on test at half the time (8–10 ms/user) → report K_f = 50 (CI pending).
  **Task 2 (dense head, §20.7–20.8):** Arts: λ = 0.1 chosen on valid, no test gain (−0.0001 vs its own w_d = 0); λ = 0.5 hurts;
  the dense term reorders items across f codes, never moves the target f up. Instruments/Games λ = 0.1 pending (§20.9 TODO list).
- **Main setting K_f = 50 (2026-11-09, §19.7):** smallest K_f within 0.001 valid HR@10 of the best; all evaluations from §21 on.
- **§21 (2026-11-09, running), `docs/MFD_REPORT.md` §21:** training-side view methods on P1a, Arts seed 42 then Instruments: G0 grouped
  views, A ensemble-teacher KL (β .1/.5), B mutual view KL (β .1/.5), C item-level random views (p_full 1/3, .6); plain K_f = 50 and
  +1c, f diagnostics. Code `macrec/r21_*.py`, `finetune_r21.py`, `sbatch/r21/`; jobs in `mmgen_runs/logs/round21_jobs.txt`.
  **Arts done (2026-11-11, §21.2):** plain test HR@10 / NDCG@10: A01 0.1260 / 0.0920, C033 0.1261 / 0.0931 vs P1a 0.1227 / 0.0904 (+0.0033,
  CI > 0) and P1a+1c 0.1241 (+0.002, CI includes 0); both tie C on HR@10, beat it on NDCG@10; valid 0.1435 / 0.1427 vs bar 0.1435.
  Grouped runs (G0/A/B) are in a different clipping regime than P1a (accumulation, see §6 gotcha). Instruments (G0 A01 B01 C033) queued.
  **Follow-up (2026-11-11, running; jobs in `round21_jobs.txt`):** §21.3 regime controls G0acc / A01acc (85 pairs x 4 = P1a's
  accumulation path; Arts + Instruments); §21.4 A+C combos AC1 / AC0 (Arts; Instruments only if they beat C033 and A01 on valid);
  §21.5 A01 / C033 seeds 43/44 + P1a 43/44 re-eval (Arts); §21.6 gain diagnostic (log P(true f), margin, across- vs within-bucket
  rescues). Accumulation behaviour deliberately NOT fixed globally (C and baselines share it). Round-20 dense pack resubmitted at
  nice 10000 (lowest priority).
  **Done 2026-11-14:** Instruments (§21.7): no round-21 run gains on test (C033 0.1292 vs P1a 0.1291; A01 0.1280) although all but B01
  gain +0.003–0.004 on validation. Regime controls (§21.3): no contrast significant or sign-consistent; A01acc reproduces A01 on Arts
  (0.1261), so the clipping confound does not explain the Arts gains. Gain diagnostic (§21.6): ~90% of rescues/losses are cross-bucket;
  the teacher KL sharpens P(f) (+0.2 nats margin) in both regimes.
  **3 seeds, Arts (2026-11-15, §21.5):** A01 0.1263 ± .0005 / 0.0923 vs P1a 0.1233 ± .0006 / 0.0909, P1a+1c 0.1239, C 0.1262 ± .0012 / 0.0898,
  D 0.1255; A01 − P1a CI > 0 on every seed, valid +0.002 to +0.004 on every seed (meets the Arts bar); C033 0.1254 ± .0011 (CI > 0 on seed 42
  only). AC1 combo: valid 0.1411, test 0.1259 (no gain over A01 / C033; not chained). Pending: AC0 eval, round-20 dense evals.
  **Round-21 finish (§21.9, done 2026-11-19):** 3 datasets × 3 seeds, test HR@10 mean: A01 Instruments 0.1279 / Arts 0.1263 / Games 0.0994
  vs P1a 0.1294 / 0.1233 / 0.1004 vs C 0.1310 / 0.1262 / 0.1007; A01's gain over P1a is Arts-only. Pooled over datasets: A01 − P1a +0.0000
  [−0.0008, +0.0009], A01 − C −0.0012 [−0.0024, −0.0001] (NDCG ties C). No promotion call (user decides).
- **Round 22 (2026-11-15, running), `docs/MFD_REPORT.md` §22; jobs `mmgen_runs/logs/round22_jobs.txt`:** exploratory probes on A01.
  E3 codebook-smoothed P(f) (no training, `macrec/r22_e3_smooth.py`); E2 step 1 t1/i1 diagnostic vs C (`r22_e2_diag.py`), step 2 aux
  t1/i1 heads at the f position (`r22_aux.py`, `r22_e2_eval.py`, γ 0.1/0.5); E1 A01 on the locked 1+3+3 SIDs. E1 step 0: 1+2+2 and
  1+3+3 come from separate tokenizer runs (no shared codebooks, prefixes differ). `enc_struct` counts third-level codes (1+2+2 unchanged).
  **E3 done (2026-11-16):** no gain (all 4 test CIs include 0; chosen τ unstable); ~87% of the f codes ranked above the target are not
  codebook neighbours. **E2 step 1 done:** given the true f, A01's t1 / i1 are top-10 for 95–97% of C-hit / A01-miss users → the miss is
  choosing f. **E4 done (2026-11-17, §22.4):** f is NOT less predictable (normalised info gain = C's level 1,
  2× TIGER A/B's); it is finer (256 vs 55–97 codes) and cuts across C's coarse buckets; A01's wrong f codes sit in the target's C-text
  bucket 2.4× chance → cost of a fine cross-cutting first code, not predictability; C's edge is its training, not its partition.
  Round-20 Task 2 closed: dense head gains on no dataset, stays out. A01 Part-1 and E1 reruns pending (collator bug, `9341b52`).
  **E2 step 2 done (2026-11-17):** aux t1/i1 heads hurt (test −0.0054 / −0.0111 vs A01, CI < 0; aux score term w chosen 0) → closed.
  **E5 done (2026-11-17, §22.5):** region-mass score s + β log P(region) fails even with C's level-1 oracle (valid falls
  monotonically in β; all test CIs include 0 or are negative): a region-level term is constant within the region where the competing
  f codes are → closes the inference-only region line.
  **E6 done (2026-11-18, §22.6, Arts 42/43/44 + Instruments 42):** A01 beats C on repeat-f users (target f in history, 13–19%);
  the whole gap is on new-f users; history f codes are 5–9× over-represented among competitors (recent, in-region) but ~74% of
  competitors are not history codes → partial over-repeat, mostly unseen in-region f codes.
  **E3 / E5 / E6 on all 9 A01 checkpoints (2026-11-19):** unchanged conclusions (E3, E5 closed; E6 repeat-f advantage / new-f gap
  on every checkpoint, largest repeat advantage on Games). **E1 (1+3+3) done:** test HR@10 0.1234 vs A01 0.1260 (−0.0027 [−0.0057,
  +0.0004]), 25 ms/user, not chained. **E7 done:** E7a −0.0013 (CI includes 0), E7b −0.0041 (CI < 0) test HR@10; new-f users and the
  true f's rank unchanged → closed, not chained.
  **E6 / E7 (§22.6 / 22.7, queued 2026-11-18):** E6 = are A01's competitors the user's history f codes (no training); E7 = item
  vector s_j + zero-init W[f; text; image] (E7a) / W_f f (E7b) on A01, Arts seed 42 (seeds 43/44 only if valid beats A01).
  **E8 / E9 (§22.8 / 22.9, queued 2026-11-18):** E8 = f embedding E(f) + zero-init W c(f), c = mean child-code embedding sum under f
  in the SID tree (a: t1 t2 i1 i2, b: t1 i1; folded into the table at bake, checkpoint = A01 layout); E9 = mixture of K = 2 / 4
  softmaxes at the f step (position 0). Arts seed 42; seeds 43/44 only if valid beats A01. Common report for E1 / E7 / E8 / E9 runs:
  `tools/r22_runs_report.py` (E6 repeat / new-f split, E4 within-region split).
  **Gate rule (2026-11-18):** every pack needs a 5-step real-training smoke run (`finetune_r21.py --smoke_steps`) besides the checks.
  **E8/E9 gate failures (2026-11-19):** two check-script bugs (geometry tensors on CPU; NFS temp-dir cleanup of the mmapped
  safetensors), not training; fixed, gate resubmitted, pack held behind the E10c pack.
  **E10 (§22.10, queued 2026-11-19): why A01 helps only on Arts.** Selection from now on = POOLED validation over Arts + Instruments +
  Games. E10a diagnostics (view disagreement at the f step, E6 split / valid vs test / G0 split of A01 − P1a; `r22_e10_views.py`,
  `tools/r22_e10a_report.py`); E10c = A01's KL without grouping on P1a's exact 256 x 4 path (`--r21_mode E10c`, `r22_e10c.py`, KL on
  full rows x 3β, two no-grad extra forwards); E10b = A01 β 0.05/0.2/0.5 on Instruments/Games. Chained on seeds 43/44 only if pooled
  valid beats both P1a and A01.
  **E10a done (2026-11-19):** Arts has the largest view disagreement at the f step (KL(teacher‖full) 0.025 vs Instruments 0.016,
  Games 0.012; same top-f-differs share ≈0.19 as Instruments); A01's Arts gain is mostly on new-f users; Instruments loses on new-f,
  Games on repeat-f; A01's valid − test gap is positive on all 6 Instruments/Games seeds (+0.0017 mean); on Instruments the KL adds
  nothing on top of grouping (A01 − G0 +0.0001). All E10 / E8 / E9 gates passed (E10c: β=0 = P1a exactly, KL = independent
  recomputation, 1.6x compute per micro-batch ≈ +13–38 s/epoch).
  **E8 / E9 / E10 done (2026-11-23, §22.8–22.11):** E8a / E8b below A01 (test −0.0025 / −0.0040, E8b CI < 0) → closed; E9k2 neutral;
  **E9k4** beats A01 on validation on all 3 Arts seeds (+0.0020 to +0.0026) and Instruments (+0.0035, CI > 0), Games flat; pooled
  seed-42 valid 0.1324 vs A01 0.1313 / P1a 0.1298 (vs P1a CI > 0) but test ties everywhere (pooled 0.1127 vs A01 0.1125 / P1a 0.1128 /
  C 0.1144; `geo/r22_e9k4_pooled.json`, `tools/r22_e9_pooled.py`). E10c (KL without grouping): pooled valid +0.0004 vs P1a,
  −0.0011 vs A01, test +0.0003 → not chained; recovers ~half of A01's Arts test gain. E10b: β = 0.1 best on valid on Instruments /
  Games → A01 everywhere, not chained. Nothing promoted; seeds 43/44 of E9k4 on Instruments / Games would qualify under the pooled
  rule but were NOT run (user decision). E9k4 cross-dataset stage: `sbatch/r22/r22_e9x_stage.sbatch`.
- **Round 23 (2026-11-20, done 2026-11-22), `docs/MFD_REPORT.md` §23; jobs `mmgen_runs/logs/round23_jobs.txt`:** inference speed of P1a
  (K_f 20/50/100; A01 once on Arts) vs C, C-fast (C with a GPU-side trie mask, `macrec/r23_cfast.py`), D, TIGER-text and the MD
  chain on one H200 per job; measurement only (no training, model code untouched). The "round 21b" latency task was never run;
  nothing reused. Prep gate per dataset (`macrec/r23_prep.py`): C-fast == C bitwise on the full test set, harness == saved eval
  files, reimplemented top-10 / merge == MACRec's, P1a exact ranks == reported. Timing `macrec/r23_timing.py` (batches 1 / 64 /
  256, 3 passes, anchor per job, HR@10 recomputed), profile (stage breakdown on Arts, counts, measured FLOPs); report
  `sbatch/tools/r23_report.py` → `mmgen_runs/timing/r23/r23_report.json`, `r23_acc_latency*.{png,csv}`. Smoke rates (Arts,
  batch 64, ms/user): P1a K_f 50 10.5, C 64.6, C-fast 52.9, D 65.0, TIGER 29.9, chain 36.7.
  **2026-11-22 change of plan (user):** headline = END-TO-END latency, P1a-opt vs C-fast (identical outputs to C), official C as
  second row; stage breakdown / FLOPs in the appendix. P1a-opt (`macrec/r23_p1aopt.py`) = the same decoder evaluated as a prefix
  tree with a KV cache (one new token per node), cross-attention keys / values once per user, output projection only at the used
  depths (FULL-vocabulary log-softmax kept: restricting it to the level's codes is not ranking-exact, variant P1aoptr only),
  depths 1+2 in one call, both branches' depth 3 in one call; check `macrec/r23_p1aopt_verify.py` (same encoder output, full test
  set: same f / candidates / target ranks, top-10 match rate), variant benchmark `r23_p1aopt_bench.py`. Smoke (Arts): 2.47 ms/user
  at K_f 50 batch 64 (P1a 10.5), 13.8 at batch 1 (P1a 24.4). C-opt (beam-search model forwards only, FLOP-checked) = internal
  lower bound: 0.63 ms/user batch 64, 41.3 batch 1 (Arts smoke). Arts profile: C's model forwards are 1.4% of its batch-64 time.
  **Results (§23.2–23.12):** all checks pass on the full test sets (C-fast top-10 match 1.0; P1a-opt same f / candidates / target
  rank for every user, top-10 match 0.99986–1.0, the 13 differing lists are fp32 ties ≤ 3.3e−6; HR@10 recomputed = reported for
  every method). Headline, P1a-opt K_f 50 ms/user vs C-fast / C: batch 1 13.7–15.3 vs 112–116 / 118–123 (7.3–8.5× / 7.7–9.0×);
  batch 64 1.99–2.51 vs 52–53 / 64–65 (21–26× / 26–33×); batch 256 1.87–2.38 (22–28×). Attribution (§23.7): at batch 64 the gain
  is HF beam-search implementation vs batched exact scoring (P1a-opt does 8× C's FLOPs, 47 vs 5.9 GFLOP/user; 3.1–3.9× slower than
  C-opt); at batch 1 ≈ 2.7× is algorithmic (3 vs 10 sequential decoder calls; 2.7–2.9× faster than C-opt). Training: P1a ≈ half of
  C's optimizer steps, 0.2–0.5× its GPU-hours. Figures `mmgen_runs/timing/r23/r23_acc_latency_<D>.png`.
- **Round 24 (2026-11-23, running), `docs/MFD_REPORT.md` §24; jobs `mmgen_runs/logs/round24_jobs.txt`:** target = a general metric
  win over C (pooled 3 datasets × 3 seeds, HR@10 and NDCG@10 CI > 0, no dataset significantly below C); exploratory, no promotion.
  Screening = pooled Arts + Instruments seed-42 VALIDATION; a config qualifies when its pooled valid HR@10 > P1a's.
  Task 0: E9k4 seeds 43/44 on Instruments + Games (→ §22.9, 3×3 table). Track A (`macrec/finetune_r24.py`, `sbatch/r24/run_r24_train.sh`
  VAR tokens): A1 one factor at a time (lr 3e-4 / 1e-3, dropout 0.2 / 0.3, wd 0.1, max_grad_norm 5), A2 capacity (d_model 256 /
  6+6 layers with the carried A1 settings: best qualifying lr AND best qualifying regularisation, together if both; the lr also goes
  into the A+B combination; timed on the P1a-opt path). Track B (`macrec/r24_items.py`): per catalog item a B-text /
  B-image example, encoder input E(t1)+E(t2) (or E(i1)+E(i2)) WITHOUT E(f), target the full SID, weight 1.0 (B1) / 0.3 (B2); step 0:
  §13's item tasks fed f in the input (copy), so B is not §13 again. Gate `r24_gate.sbatch` (r24_check + dry runs + config diff +
  5-step smoke), packs `pack_r24_train.sbatch`, chaining `r24_stage.sbatch` (STAGE a1 → ab → best → seeds), report
  `tools/r24_report.py`, submit `sbatch/r24/r24_submit.sh`.
  **2026-11-24:** A1 additions `lr2e3`, `lr1e3_do02` (Arts + Instruments) enter the A1 decision (tested pair carried if it is the best
  A1 run; decision stops on missing results); waiting evals resubmitted with 2 h / 30 min limits (`sbatch/r24/r24_wave2.sh`); B1 / B2
  validation loss verified to be on sequence examples only (`tools/r24_valid_loss.py`, equal to the recorded loss within 2e-7).
  **2026-11-25 (A1 / B / Task 0 done; NOTHING vs baselines is final until the baselines are tuned, §24.4):** pooled Arts + Instruments
  seed 42, valid | test HR@10: P1a 0.1472 | 0.1255, lr 2e-3 0.1553 | 0.1316, lr 1e-3 + dropout 0.2 0.1532 | 0.1310, C (own lr 5e-4) 0.1518 |
  0.1282, D (own lr 1e-3, 1024 x 4) 0.1522 | 0.1296; P1a lr 2e-3 − C own +0.0034 (CI > 0), − D own +0.0020 [−0.0003, +0.0041]. Track B
  ≈ 0. E9k4 3 x 3: pooled test ties P1a / A01, −0.0011 vs C. Wave 3 (`sbatch/r24/r24_wave3.sh`): baseline tuning (`r24_base*.sh|sbatch`,
  `macrec/baseline_smoke.py`, runs in `mmgen_runs/baselines_tuned/`, never `baselines/`; comparison `tools/r24_baselines.py`), P1a lr 3e-3 /
  4e-3 / lr 2e-3 + dropout 0.2, STAGE lrpeak (baselines get P1a's peak lr if above 2e-3), STAGE ab waits for them.
  **2026-11-26 (§24.1.3, §24.4):** baseline lr grid done: C and D are each best at their OWN settings (C lr 1e-3 / 2e-3 pooled test 0.1104 / 0.0851,
  D lr 2e-3 0.0993, D lr 1e-3 at 256 x 4 0.1113; none diverged), TIGER-text selects lr 1e-3. P1a lr 2e-3 − selected C +0.0034 HR@10 / +0.0038
  NDCG@10 (both CI > 0), − selected D +0.0020 [−0.0003, +0.0041] / +0.0019 (CI > 0). lr peak = 2e-3 (3e-3 / 4e-3 lower; 4e-3 below P1a on
  Instruments; stable); A2 (d_model 256 −0.0197, 6+6 layers −0.0027 test vs P1a) and lr 2e-3 + B2 below lr 2e-3 → best = lr 2e-3; Games s42 test
  0.1019 vs C 0.1016 / D 0.1019 (tie). **3 x 3 done (§24.1.4, `geo/r22_e10_r24_lr2e3_final.json`):** lr 2e-3 − C pooled test HR@10 +0.0019
  [+0.0007, +0.0030], NDCG@10 +0.0013 [+0.0007, +0.0020]; per dataset/seed no HR CI < 0; validation n.s. (+0.0004 / +0.0007), Games valid < C;
  vs D seed means Arts/Instr ahead, Games tie.
  **Wave 4 (`sbatch/r24/r24_wave4.sh`, nice 500, below the seeds):** §24.5 C at lr 3e-4 (baseline TAG `lr3e4`); §24.6 is the lr gain specific to
  full P1a: lr 2e-3 vs default for the MD chain decoder (baseline path, B=md122_a05_ep500_reassign), V2-MFD (`run_r24_train.sh` token `v2`: no
  --item_enc, 200 epochs; default = existing mfd122_mv_geoV2, re-evaluated at K_f 50) and P1a without codebook init (token `noinit`: --geo none
  --item_enc; default run `r24_noinit` new); report `tools/r24_lrspec.py` → `geo/r24_lrspec.json` (gains, per-user difference in gains vs P1a,
  stability). `r24_report.py` skips v2 / noinit runs.
- **Main method = P1a at lr 2e-3 (2026-11-29), `docs/MFD_REPORT.md` §24.7** (reproduction: commits, hyperparameters, commands, best
  epochs / steps, 3 datasets × 3 seeds): §19's P1a with `--learning_rate 2e-3` (`run_r24_train.sh VAR=lr2e3`, runs `mfd/<D>/r24_lr2e3/`),
  K_f = 50, plain full-view inference. Test HR@10 / NDCG@10 mean over seeds: Arts 0.1289 / 0.0937, Instruments 0.1325 / 0.1020, Games
  0.1023 / 0.0538. Pooled paired bootstrap over 3 × 3 (test): vs C +0.0019 [+0.0007, +0.0030] / +0.0013 [+0.0007, +0.0020]; vs D (new)
  +0.0014 [+0.0002, +0.0025] / +0.0013 [+0.0006, +0.0020]; vs P1a lr 5e-4 +0.0032 / +0.0013; validation vs C / D not significant.
  §19 (lr 5e-4) is the previous main method and an ablation. Tables: `tools/r24_main.py` → `geo/r24_main.json`.
  **§24.8 4b done (2026-12-01):** A01 / C033 / E9k4 at lr 2e-3 (Arts + Instruments seed 42): pooled valid HR@10 0.1514 / 0.1541 / 0.1516 vs
  M 0.1553 (A01, E9k4 CI < 0) → none qualifies, nothing chained; pooled test vs M −0.0025 (CI < 0) / −0.0005 / −0.0002; A01 / E9k4 clipped
  on 2–4% of steps vs M's ~100%. Round 24 complete; `geo/r24_stage_retest.json`.
- **Round 25 (2026-12-06, running), `docs/MFD_REPORT.md` §25; jobs `mmgen_runs/logs/round25_jobs.txt`:** widen M's lead (target ≈ +0.005 test
  HR@10 over C per dataset). Screening = POOLED Arts + Instruments + Games seed-42 validation HR@10 vs M's. `macrec/finetune_r25.py` (wraps
  finetune_r24.py; `--r25_select` per-epoch validation HR@10 via P1a-opt every 2 epochs + checkpoint rules loss / hr / EMA, `--r25_ema`, avg5,
  `--r25_adam_beta2`), `sbatch/r25/run_r25_train.sh` (VAR tokens sel cos100 wu05 bs2048 b2098 lr1e3 lr3e3 dm256 l6; runs `mfd/<D>/r25_<VAR>/`,
  rule checkpoints `mfd/<D>/r25_<VAR>__<rule>/`). **Pipeline change:** `pack_r25.sbatch` trains then evaluates each run on the same GPU
  (`run_r25_eval.sh` = r22_run's eval + fdump commands); identity vs the H200 evaluation checked by `r25_check.sbatch` / `macrec/r25_check.py`;
  latency stays in H200 jobs. Gate `r25_gate.sbatch` (dry runs, `tools/r25_config_diff.py`, 5-step smoke, `tools/r25_smoke_check.py`).
  E9k4 lr variants via `run_r22_train.sh` suffixes `_lr1e3` / `_lr3e3` (→ `r25_E9k4_*`).
  **T1–T4 done (2026-12-10, seed 42, §25.2–25.4):** M reproduces (loss rule +0.0001 test); raw HR@10 checkpoint = M; **EMA 0.999 + checkpoint
  by validation HR@10: pooled valid +0.0050 [+0.0033, +0.0065], test +0.0047 [+0.0032, +0.0062] vs M, +0.0065 vs C (NDCG +0.0028 / +0.0045)**,
  every dataset's test CI > 0 vs M; avg5 / EMA-loss smaller; T2 (cos100, warmup, bs2048, β2 0.98) noise-level; T3 capacity below M (CI < 0).
  Combination of the winners packed (26241047) → STAGE best: adopted only if pooled valid > EMA-by-HR + 0.001 (user rule), else
  EMA-by-HR alone; `sel` seeds 43 / 44 submitted in parallel. **§25.6 fairness control:** C + EMA 0.999 (exact C command via
  `macrec/finetune_cema.py`; HR rule on EMA snapshots every 4 epochs, evaluated afterwards; also EMA-loss, avg5); D + EMA after C. E1 Arts lr 3e-3 eval OOM → re-eval 26252727, STAGE e1 26252728.
- **§18 (2026-11-07):** our top 10 is not more concentrated than C's (same partition: equal on Arts, more diverse on Instruments);
  losses vs C are ordering across f codes, so the inference-only diversity fix was not run. LR-schedule 2 × 2 on Arts: the
  400-epoch cap changes nothing (V2s = V2-MFD, P1a200 = P1a); the item-level input explains P1a's gain.
- **Exploration (2026-11-03), `docs/EXPLORATION.md`:** inference-only analysis of how the SID is used. C beats us where
  its coarse, content-coherent first code is right and our fine f is not (item text-NN shares C's text L1 77%, our f 32%);
  no inference re-scoring gains > 0.0015 valid HR@10; ranked proposals (coarse-to-fine f factorisation, f-loss weight,
  item-level encoder structure, cheaper f selection by item mass).
- **MFD paused (2026-10-31).** **Plug-in done (2026-11-01, seed 42), report `docs/PLUGIN_REPORT.md`:** the v1 MD SID split
  into a text view [f t..] and an image view [f i..] used as C's two modality SIDs, trained with C's exact recipe
  (`run_baseline.sh` B=plug122|plug122s|plug133|plug133s; `s` = shared-f token). Views made unique with MQL4GRec's
  distance reassignment (`macrec/cross_index/plugin_views.py`; provenance + v1 hash in `mmgen_runs/plugin/<D>/<cfg>/views.json`).
  Config gate before training: `sbatch/plugin/config_check.sbatch` (dry runs, `tools/plugin_config_diff.py`) → only
  index files + vocabulary differ from C seed 42 (`mmgen_runs/plugin/config_diff.json`).
  - **Result: MD loses to C under C's recipe.** Merged test HR@10 vs C seed 42 (paired, all CIs < 0):
    Instruments 1+2+2 0.1246 vs 0.1301 (−0.0055 [−0.0088, −0.0023]), 1+3+3 0.1217; Arts 1+2+2 0.1172 vs 0.1267
    (−0.0095), 1+3+3 0.1162. All below C's worst seed. Best single list also loses (−0.003 to −0.007).
  - C's recipe still lifts MD well above its own chain decoder (Instruments text 0.1227 vs 0.1181, Arts 0.1143 vs 0.1059),
    but the merge gains MD little (two views share f → correlated lists). Shared-f hurts at 1+2+2 (merged −0.0045 vs main,
    CI < 0), no effect at 1+3+3. f first-token top-20 0.36–0.43 over 256 codes vs C's first level 0.59–0.83 over 55–97 codes.

---

## 2. Repository layout

```
mmgen/
├── AGENTS.md              this file (keep current)
├── CLAUDE.md              points Claude Code at this file
├── PROVENANCE.md          sources, commits, licenses, where large artifacts live
├── .gitignore             artifacts never enter git (see §9)
├── macrec/                ★ WORKING BASE: MACRec, upstream commit 7a48e74 (first git commit = pristine)
│   ├── data/{Instruments,Arts,Games}/   processed Amazon-18 data shipped by upstream (*.inter.json, *.item.json, ...)
│   ├── data_process/      raw→processed, LLaMA-7B text emb (amazon_text_emb.py), CLIP image emb (clip_feature.py)
│   ├── cross_index/       tokenizer: models/rqvae.py (CrossRQVAE), main.py (train), generate_indices_distance.py (SIDs)
│   ├── data.py            SeqRecDataset & multi-task datasets (leave-one-out splits)
│   ├── modeling.py        CrossModalContrastive (T5 + small encoder contrast)
│   ├── finetune_contrastive.py   HF-Trainer training entry
│   ├── test_ddp_save.py   constrained beam-search eval (trie) → hit@k / ndcg@k
│   ├── evaluate.py, generation_trie.py, collator.py, ensemble.py, utils.py
│   ├── config/ckpt/       T5 config + tokenizer (d_model 128, 4+4 layers, 6 heads, d_ff 1024)
│   ├── scripts/           upstream launchers (finetune_full.sh, run_finetune.sh)
│   │   ── mmgen additions (new files only; upstream files untouched, see git diff f3c9707 -- macrec) ──
│   ├── finetune_ext.py    finetune_contrastive.train + --model_class plain|contrastive + train stats (+ examples per task)
│   ├── md_mt_data.py      C-style multi-task datasets on one MD SID (mdshared, mdtext, mdimage, mdtrans)
│   ├── mfd_model.py, mfd_data.py, finetune_mfd.py, mfd_eval.py   MFD: two-branch decoder, data/catalog (any 1+L+L SID), training entry, exact-scoring eval (1+L passes) + sanity checks
│   ├── mfd_sweep.py       MFD wider search: K_f x score-weight sweep on VALID, chosen setting applied to test
│   ├── mfd_mt_data.py, mfd_mt_check.py, mfd_dryrun.py   MFD with C's task mix (§13): tasks mt_* (mt_fusionseqrec = fullseqrec, mt_crossseqrec = C's fusionseqrec), input/target checks, dry run
│   ├── geo_embed.py, finetune_geo.py, geo_check.py, geo_dryrun.py, geo_diag.py   codebook-geometry-aware T5 (§14): embeddings P·c+delta / shuffled control / soft f labels, bake to plain T5; entry; sanity checks; dry run; diagnostics
│   ├── enc_struct.py, finetune_struct.py, struct_dryrun.py, eval_struct.py, struct_check.py   item-level encoder structure (§16): StructT5 (E1, E2), training / dry-run / eval entries, sanity checks
│   ├── expl_first_step.py, expl_infer.py, expl_group.py   exploration (docs/EXPLORATION.md): per-user first-step ranks, MFD re-scoring checks (valid), f-region check
│   ├── expl_topk.py       §18: top-300 list of an MFD run at one setting + target's rank in the full scored list
│   ├── mfd_mv_infer.py    §20 Task 1: test-time multi-view ensemble (variants 1a/1b/1c; valid sweep, test apply with timing)
│   ├── dense_head.py      §20 Task 2: DenseItemMFDT5 = P1a + dense item-level head (decoder start state x summed code embeddings), loss in training only
│   ├── dense_eval.py      §20 Task 2: fused score P1a + w_d log-softmax(dense), f-selection rules A/B, valid sweep / test apply
│   ├── r21_views.py, finetune_r21.py, r21_eval.py, r21_check.py, r21_gain_diag.py   §21: grouped views / ensemble-teacher KL / mutual view KL (GroupedItemMFDT5), item-level random views, A+C combo rows (GroupedRandDataset); gain diagnostic; entry on top of finetune_geo.py; K_f = 50 eval (plain, 1c, f diagnostics); sanity checks
│   ├── r22_aux.py, r22_e3_smooth.py, r22_e2_diag.py, r22_e2_eval.py, r22_check.py, r22_e4_first.py, r22_e5_regions.py, r22_e5_eval.py, r22_e7.py, r22_e7_check.py, r22_e8.py, r22_e9.py, r22_e89_check.py, r22_e10_views.py, r22_e10c.py, r22_e10c_check.py   §22: aux t1/i1 heads (AuxGroupedItemMFDT5, loaded by mfd_eval.load_mfd_model), codebook-smoothed P(f), t1/i1 rank diagnostic, aux-score eval, gate checks, E4 level-1 (first-step) distributions of A01 / C / TIGER A / B, E5 coarse partitions + region-mass score eval, E7 structured item vector (E7GroupedItemMFDT5, loaded by load_mfd_model) + gate checks, E8 child-composed f embedding (E8Embedding, folded at bake), E9 mixture of softmaxes at the f step (MoSHead, E9GroupedItemMFDT5 loaded by load_mfd_model) + their gate checks, E10a per-view f distributions, E10c A01's KL without grouping (E10cDataset / E10cCollator / E10cItemMFDT5; saved model = plain ItemMFDT5) + its gate checks
│   ├── r23_cfast.py, r23_timing.py, r23_prep.py   §23 inference speed (round 26: --dtype, --b64_users, method SynGR): GPU-side trie mask for HF beam search (C-fast, bitwise = C), timing / stage profile / counts / FLOPs harness (reimplements test_ddp_save + ensemble ranking; methods P1a:K, P1aopt:K, P1aoptr:K, C, Cfast, D, TIGER, chain, <beam>opt = C-opt replay), prep gate (batch-1 subset, C-fast == C, reimplementation checks, P1a exact reference ranks)
│   ├── r23_p1aopt.py, r23_p1aopt_verify.py, r23_p1aopt_bench.py   §23 P1a-opt: exact tree-KV-cache P1a inference (1+2+2), its full-test-set equality check vs P1a, implementation-variant benchmark
│   ├── finetune_cema.py   §25.6: a baseline's exact command (finetune_ext / baseline_smoke) + EMA 0.999, rule checkpoints loss / emaloss / avg5, EMA snapshots every 4 epochs (HR rule evaluated afterwards), smoke checks vs the baseline's training_args.bin
│   ├── finetune_r25.py, r25_check.py   §25: M + checkpoint selection by validation HR@10 (P1a-opt every 2 epochs), EMA, avg5, AdamW beta2; merged-evaluation identity check + P1a-opt selection-metric check
│   ├── finetune_r24.py, r24_items.py, r24_check.py   §24: P1a + Track A overrides (max_grad_norm; base-model dir for dropout / capacity) and Track B item-level semantic examples (R24StructInput, ItemSemDataset, R24Collator, weighted-loss R24ItemMFDT5), gate checks; baseline_smoke.py = finetune_ext's exact command stopped after N real steps (baseline gates)
│   ├── expl_decomp.py     §20 Task 0: every catalog item scored; per test user f rank, rank, within-f rank, bucket size, keep-f / top-f oracles
│   ├── mv_aug_data.py     multi-view history augmentation for the chain decoder (task seqrec_mv; MFD: mfd_data.MVMFDDataset)
│   ├── config_dryrun.py   finetune_ext.py with the exact command, stopped before trainer.train(): dumps resolved args, TrainingArguments, model config
│   ├── first_token_acc.py first-decoding-step accuracy (target's first token top-1 / top-20) for seqrec + seqimage lists
│   ├── cross_index/plugin_views.py   plug-in: MD v1 SID -> text/image views, MQL4GRec reassignment per view, main + shared-f index files
│   ├── eval_split.py      test_ddp_save on --split valid|test + inference cost (decoder steps, ms/user)
│   ├── cross_index/main_single.py, generate_indices_single.py   MQL4GRec single-modality tokenizer (verbatim @5ad9c27)
│   ├── cross_index/generate_indices_tiger.py   TIGER SIDs: 3 RQ levels + appended collision index
│   ├── cross_index/main_cross_weights.py       main.py with the contrast weights actually applied
│   ├── cross_index/models/mdrqvae.py, main_mdrqvae.py   MD-RQ-VAE model + trainer
│   ├── cross_index/generate_indices_md.py      MD SIDs (old: + <x_k> token on collision)
│   ├── cross_index/reassign_md.py              ★ official MD SIDs: distance reassignment, no extra token
│   ├── cross_index/md_diagnostics.py           diagnostics 1-7 (recon, util, collision, CMI+null, AMI, separation, additivity)
│   ├── cross_index/models/eattn.py, main_eattn.py, generate_indices_eattn.py   §25.10 E-attn tokenizer: E's RQ-VAE with MD-RQ-VAE v1's xattn fusion of per-modality projections (each LayerNorm'd first, pre_ln; v0 without it NaN'd) + two-head reconstruction (E's decoder split); main_single.py + model swap + --smoke_steps; generate_indices_tiger.py with the model swapped
│   ├── cross_index/main_single_final.py        main_single.py unchanged + also saves final_model.pth (E final-epoch rule)
│   ├── data/kmeans_dataset.py                  data/kmeans.py parameterised (K=512 pseudo-labels)
│   ├── data_process/fuse_features.py           baseline E input: concat(L2-normed | raw) text + image features
│   └── data_process/fetch_item_images.py, clip_feature_ext.py   main image download; CLIP tolerant to missing images
├── third_party/SynGR/     SynGR (ICML 2026) official code @60c76cb (SynGR.COMMIT), VENDORED UNCHANGED, never edit; run from a job-time copy
├── third_party/syngr_wrap/syngr_train.py   wrapper: SynGR's finetune_mask.train unchanged + snapshot / eval-loss callback (every 2 epochs ->
│                          <run>/snaps/ep<EEE>/seed<S>/), --smoke_steps gate (smoke.json); transformers 4.47 (default) or 4.45.0;
│                          exact resume (wrap_state.pt in every checkpoint, exit code 75 = clean stop before the job limit); resume_test.py = its test;
│                          SYNGR_SPLIT=n = micro-batch in n chunks, same summed gradient (code setting: 4; 2,048 per pass needs > 80 GB), split_test.py = its test;
│                          fast_mask.py = SynGR's masking loop batched, identical result (SYNGR_FAST_MASK=0 = original), fast_mask_test.py = its test;
│                          prefetch.py = tokenisation in helper processes, same batches (SYNGR_PREFETCH=0 = off)
├── legacy/grid/           READ-ONLY reference: old GRID fork (Tmall MD-RQ-VAE + MFD). Never import.
│   ├── src/               md_rqvae.py, mfd_generation_model.py, tiger_generation_model.py, eval, data
│   ├── configs/experiment/   Hydra configs of the key runs
│   ├── sbatchfiles/       launchers of every old experiment (W&B key REDACTED)
│   ├── rec-tmall/         analysis scripts (+ GOAL.md research log, results/ small measured outputs)
│   ├── AGENTS.md          the OLD project's handbook (not this one)
│   └── README_LEGACY.md
├── docs/
│   ├── MDRQVAE.md         ★ tokenizer: Part A current Amazon implementation + official SID (v1); Part B Tmall reference
│   ├── MFD.md             old decoder: block layout, scoring, candidate construction, results, obsolete parts
│   ├── BASELINE_REPORT.md ★ baseline reproduction: results, diagnostics, deviations, open questions
│   ├── MDRQVAE_REPORT.md  ★ MD-RQ-VAE on Amazon: implementation, diagnostics, chain decoder vs baselines, official SID
│   ├── MDRQVAE_LOG.md     every MD-RQ-VAE attempt and control, in order (Part 2 log)
│   ├── MFD_REPORT.md      ★ MFD stage 1 (two-branch decoder) vs the chain decoder on Instruments
│   ├── data/reported_macrec_table2.csv   MACRec arXiv:2511.15122v2 Table 2 values (copied; † rows of the main table + MACRec's own row for the reproduction gap)
│   ├── PAPER_REPORT.md    ★ paper-aligned summary of the MAIN LINE only (MD-MFD), paper names, master table §0, every number with its source section; update it together with MFD_REPORT
│   ├── PORTING.md         ★ MACRec component map + how/where to port MD-RQ-VAE + MFD + OPEN DECISIONS
│   └── LEGACY_MAP.md      every legacy path with status KEEP-AS-REFERENCE / SUPPORT / OBSOLETE
├── envs/
│   ├── SETUP.md           environment: how it was built, conflicts, fixes, smoke-test results
│   ├── requirements.lock  pip freeze of the working env
│   └── grid_overlay_piplist.txt   package list of the ORIGINAL GRID overlay (for comparison)
└── sbatch/
    ├── template.sbatch            ★ start every new GPU job from this
    ├── build_env_macrec.sbatch    (re)build the env overlay copy (CPU job)
    ├── smoke_tiger_instruments.sbatch / .sh   STEP-4 smoke test (TIGER-style, Instruments)
    ├── data_fetch_images.sbatch   raw Amazon-18 meta + main images (CPU)
    ├── features.sbatch            LLaMA-7B text + CLIP ViT-L/14 image features (GPU)
    ├── baselines/tokenizers.{sbatch,sh}   baseline tokenizers (D="Arts Games" concurrent, ONLY= filter)
    ├── baselines/kmeans.sbatch    MACRec k-means pseudo-labels on CPU (run before tokenizers)
    ├── baselines/baseline.sbatch + run_baseline.sh   one (dataset, baseline, seed) train + valid/test eval
    ├── baselines/pack_train.sbatch   several trainings concurrently on one GPU (keeps utilisation >95%)
    ├── baselines/pack_eval.sbatch    sequential eval; ONE run per job (<2 h); use --partition=h200_tandon for cost comparable to the baselines
    ├── baselines/e_final_tok.sbatch  E-norm tokenizer rerun, indexed from the final epoch
    └── tools/                     sid_stats.py, summarize_run.py, check_features.py,
                                   collect_baselines.py (all runs -> baselines/baselines_all.json),
                                   ami_first_level.py (E vs A/B first-level AMI),
                                   rank_metrics.py (independent metric/merge check),
                                   freeze_md_sids.py (versioned SID sets; --lock makes them read-only),
                                   cmi_shared_image.py (first-level CMI without items sharing an image file),
                                   train_examples.py (examples per epoch/task, optimizer steps, examples seen)
    ├── md/tok_attempt.sbatch      MD-RQ-VAE tokenizer attempt: train -> SIDs -> diagnostics
    ├── md/reassign.sbatch         reassignment + diagnostics on the new index
    ├── mfd/train_mfd.sbatch, mfd/eval_mfd.sbatch   MFD stage 1 train (sanity on untrained model first) / eval on H200
    ├── mfd/pack_mfd_train.sbatch + run_mfd_train.sh   MFD (any CFG, AUG) / chain (mdmv122) trainings packed on one GPU, frozen code
    ├── mfd/sweep_mfd.sbatch       Part B: sweep on valid -> chosen.json -> that one setting on test (H200)
    ├── mfd/paired_mfd.sbatch      MFD vs chain per user (tools/mfd_paired.py: paired bootstrap, same-user coverage/ranking); tools/mfd_table.py = comparison table
    ├── mfd/paired_parts.sbatch    Parts A–C paired bootstrap from saved per-user ranks, CPU (tools/mfd_paired_parts.py); tools/mfd_parts_table.py = Parts A–C tables
    ├── plugin/views.sbatch        plug-in view index files (CPU); plugin/config_check.sbatch = dry runs + config diff vs C (gate)
    ├── plugin/pack_plugin_train.sbatch   plug-in trainings packed on one GPU; refuses to train unless tools/plugin_gate.py passes
    ├── plugin/first_token.sbatch  first-token accuracy for C and plug-in runs
    ├── plugin/paired.sbatch       plug-in vs C paired bootstrap (tools/plugin_paired.py, REF= picks another reference run) + tables (tools/plugin_table.py); CPU
    ├── plugin/paired_sharedf.sbatch   shared-f vs main plug-in, paired (CPU)
    ├── mfd/mt_gate.sbatch, eval_mt.sbatch, mt_paired.sbatch   task-mix gate (dry runs + task checks + config diff), eval (i)/(ii)/(iii), paired CIs (tools/mfd_mt_*.py)
    ├── geo/run_geo_train.sh, geo_gate.sbatch, eval_geo.sbatch   geometry runs (KIND chain|mfd, VAR A|C|AB1|AB2|V1-V4|P1a-e|V2s|P1a200|P2a|P2b; pack entry geo:<D>:<kind>:<var>), gate (sanity 1-3), eval + diagnostics; tools/geo_config_diff.py, geo_chain_paired.py, geo_data_check.py (next-f signal: codebook distance vs co-occurrence; soft-label T table; CPU)
    ├── struct/run_struct_train.sh, struct_gate.sbatch, eval_struct.sbatch   §16 runs (VAR E1|E2; pack entry struct:<D>:<var>), gate, eval + history truncation; tools/struct_config_diff.py; tools/geo_sec15_16.py = §15/§16 tables and paired CIs (CPU)
    ├── mfd/mv_infer.sbatch        §20 Task 1 (STAGE=sweep on valid | apply on test, H200 | kf = K_f 20/50/100 for the chosen 1c; VARIANTS=, LIMIT=N smoke test)
    ├── mfd/dense_eval.sbatch      §20 Task 2 fused evaluation (STAGE=sweep | apply; dense alone and with the 1c views, joint alpha x w_d grid)
    ├── mfd/p2_stage2.sbatch       §20 Task 2 stage 2 (CPU): lambda chosen on Arts validation -> Instruments/Games pack, eval and dense eval
    ├── r21/run_r21_train.sh, r21_gate.sbatch, pack_r21_train.sbatch, r21_eval.sbatch, r21_stage2.sbatch, r21_collect.sbatch   §21 runs (VAR G0|A01|A05|B01|B05|C033|C060|G0acc|A01acc|AC1|AC0; P1aref = dry-run reference; pack entry <D>:<VAR>[:<SEED>]), gate (macrec/r21_check.py + tools/r21_config_diff.py; writes only r21_* files), packs, H200 eval (K_f 50 plain + 1c + f diagnostics), Arts -> Instruments family choice (tools/r21_family_choice.py), CIs (tools/r21_collect.py -> geo/r21_<D>.json)
    ├── r21/r21_gain.sbatch, r21_combo_stage.sbatch, r21_tool.sbatch   §21.6 gain diagnostic (macrec/r21_gain_diag.py + tools/r21_gain_report.py), §21.4 combo -> Instruments stage (tools/r21_combo_choice.py), any §21 CPU tool (e.g. TOOL="r21_seeds.py Arts" = §21.5 3-seed table)
    ├── r22/run_r22_train.sh, r22_gate.sbatch, pack_r22_train.sbatch, r22_run.sbatch   §22 runs (VAR E2g01|E2g05|E1|E7a|E7b|E8a|E8b|E9k2|E9k4|E10b005|E10b02|E10b05|E10c; E10c = P1a's 256 x 4 path; SMOKE=1 = 5 real optimizer steps -> geo/gate/r22_smoke; pack entry <D>:<VAR>[:<SEED>]), gate (r22_check + tools/r22_config_diff.py vs A01's dry run), inference (STEP e3|e2diag|e2eval|e5|fdump|eval, SID=1+2+2|1+3+3); E5 partitions r22_e5_regions.sbatch (CPU), report tools/r22_e5_report.py; E6 tools/r22_e6_report.py (history-f competitors); E7 gate r22_e7_gate.sbatch, stage r22_e7_stage.sbatch (CPU), report tools/r22_e7_report.py; E8/E9 gate r22_e89_gate.sbatch, stage r22_e89_stage.sbatch (CPU), E9k4 cross-dataset stage r22_e9x_stage.sbatch (CPU), pooled E9k4 tool tools/r22_e9_pooled.py; common E1/E7/E8/E9 report tools/r22_runs_report.py; E10a r22_e10a_views.sbatch + tools/r22_e10a_report.py; E10 gate r22_e10_gate.sbatch (E10c check + dry runs + smoke), stage r22_e10_stage.sbatch (CPU; pooled-valid selection, seeds 43/44 chaining), report tools/r22_e10_report.py (--stage / --final 3x3 table); reports tools/r22_e3_report.py, r22_e2_report.py; E4 r22_e4.sbatch + tools/r22_e4_report.py (level-1 predictability, HR@10 by level-1 rank, partition NMI/ARI); §21.9 table tools/r21_seeds_all.py
    ├── r23/r23_job.sbatch, r23/r23_submit.sh   §23 timing jobs (STEP prep|time|profile|p1aoptverify|p1aoptbench|smoke|smokeprof|smoketime|smokeopt; one H200, frozen code snapshot timing/r23/code_<commit>), per-dataset serial chains + CPU report (tools/r23_report.py)
    ├── r24/run_r24_train.sh, r24_gate.sbatch, pack_r24_train.sbatch, r24_stage.sbatch, r24_submit.sh, r24_wave2.sh, r24_wave3.sh, r24_base.sh, r24_base_gate.sbatch, r24_base_pack.sbatch, r24_base_eval.sbatch   §24 runs (VAR tokens lr3e4 lr1e3 lr2e3 lr3e3 lr4e3 do02 do03 wd01 gn5 dm256 l6 B1 B2 joined by _; §24.6 model tokens v2 = V2-MFD, noinit = P1a without codebook init; P1aref), gate (incl. built-model check on the smoke run), packs, chaining stages (CPU), submission (r24_wave4.sh = §24.5 / §24.6; r24_cont.sh = 2026-11-29 continuation: §24.6 Games, §24.8 start, §24.7 latency); tools/r24_report.py (report + selection), tools/r24_config_diff.py, tools/r24_valid_loss.py (B validation-loss check, CPU); baseline tuning (§24.4; TAG lr3e4|lr1e3|lr2e3|lr3e3|lr4e3[_b256] -> mmgen_runs/baselines_tuned/<D>/<B>_<TAG>/; B also md122_a05_ep500_reassign = MD chain, §24.6), gate diff tools/r24_base_diff.py, comparison tools/r24_baselines.py; lr-specificity report tools/r24_lrspec.py; 3 datasets x 3 seeds main-method / re-test tables tools/r24_main.py (M = P1a lr 2e-3 vs C, D, P1a; M+1c vs M, C; --model r24_<VAR> = re-test vs M, C); §24.8 re-tests at lr 2e-3: VAR suffix `_lr2e3` in run_r21_train.sh / run_r22_train.sh (-> mfd/<D>/r24_<VAR>_lr2e3; no suffix = unchanged command; run_r21_train.sh also has SMOKE=1 now, both DRYDIR=), gate r24_retest_gate.sbatch (dry runs vs the method's own command, tools/r24_retest_diff.py = lr only, 5-step smoke with lr 2e-3), chaining r24_retest_stage.sbatch (STAGE start -> screen vs M on pooled valid -> Games -> seeds; r24_report.py --stage retest); r24_report.py now also compares every run with M
    ├── r25/run_r25_train.sh, run_r25_eval.sh, pack_r25.sbatch, r25_gate.sbatch, r25_check.sbatch, r25_submit.sh, r25_stage.sbatch   §25 runs (M + tokens sel cos100 wu05 bs2048 b2098 lr1e3 lr3e3 dm256 l6), merged train + eval packs (entries r25:<D>:<VAR> / r22:<D>:<VAR>), gate, identity check of the merged evaluation, submission, chaining (STAGE e1 -> seeds; t -> combination -> best -> seeds -> final); tools/r25_config_diff.py, tools/r25_smoke_check.py, tools/r25_report.py (screen vs M / C on pooled 3-dataset seed-42 validation, stages, --final 3 x 3 vs M / C / D and the targets), tools/r25_rankcmp.py (merged vs H200 evaluation, ranks <= 10), tools/r25_targs.py (fields of a run's real training_args.bin); §25.6 C + EMA: cema.sbatch (MODE gate | train | eval), cema_stage.sbatch (plan -> snapshot eval waves -> report), tools/r25_cema.py (plan / report -> geo/r25_cema_<B>.json); run_baseline.sh env CEMA_ARGS (route through finetune_cema.py), SPLITS (eval only these splits), NO_SUMMARY; §25.7 ablations under F: `r25_ablate_submit.sh [f|lr5e4|all]`; §25.8 `tools/r25_main.py` (main table every metric, F / F+1c / M / P1a / C / D / TIGER-text lr 1e-3 / TIGER-image / E-raw, paired pooled 3 × 3, C + EMA appendix → geo/r25_main.json, mmgen_runs/paper/r25_main_{test,valid}.csv), `r25_tiger_submit.sh` (TIGER-text lr 1e-3 seeds via r24_base_pack / r24_base_eval, RUNS D:B:TAG[:SEED]) (run_r25_train.sh tokens noinit / noitem / nomv / lr5e4, packs with EVAL_RULES=ema999hr in run_r25_eval.sh; chain = mdmv122 through cema.sbatch TAG / LR / EPOCHS / REF_B (finetune_cema --cema_ref_allow, run_baseline.sh EPOCHS_OVERRIDE) and cema_stage.sbatch TAG / START (single-list seqrec evaluation, runs baselines_tuned/<D>/mdmv122_<TAG>_ema)
    ├── eattn/eattn_tok.sbatch, eattn_down_gate.sbatch, eattn_stage.sbatch, eattn_submit.sh   §25.10 E-attn: tokenizer (MODE gate | train: SIDs -> $DATA/<D>/<D>.index_feattn_tiger.json + mmgen_runs/e_attn/<D>/index.json + index.sha256, diagnostics), downstream gate (r24_base gate + E-raw dry-run diff), stage (lr select on pooled seed-42 valid -> seeds 43/44 iff > TIGER-text -> final); tools/eattn_tok_diff.py, eattn_diag.py, eattn_down_diff.py, eattn_report.py; `TOK_D=Instruments bash sbatch/eattn/eattn_submit.sh` = retrain a subset, then the downstream chain; MODE=debug + tools/eattn_nan_debug.py = replay with per-step NaN checks (seed 2023 makes the tokenizer run deterministic, so an unchanged retry repeats a NaN); baseline B=tiger_feattn in run_baseline.sh; r24_base.sh TAG token lr5e4 (explicit default)
    ├── syngr/syngr_tok.sbatch + syngr_tok.sh   round 26 T1: SynGR tokenizer (its cross RQ-VAE, shipped settings, --datasets <D> only; CPU) ->
    │                              data/<D>/<D>.index_{lemb,vitemb}_syngr.json; syngr/syngr_pack.sbatch + syngr_run.sh = SynGR fine-tuning (shipped
    │                              finetune.sh minus --load_model_name), RUNS="<D>:<SEED>:<SETTING>:<TFV> ..." (SETTING code = shipped 2048 x 4, alpha 0.1 |
    │                              paper = batch 1,024 (256 x 4), lambda 0.003; TFV 447 = our transformers (default) | 445 = README pin), SMOKE=5 = gate;
    │                              evaluation = run_baseline.sh B=syngr STAGE=eval OUTROOT=mmgen_runs/syngr/<D> (own rule) or <run>/snaps/ep<EEE>
    │                              syngr_next.sbatch (CPU driver after every training part: resume / latency + stage / stop), submitted afterany:<part>;
    │                              syngr_eval.sbatch (EVALS="<D>:<S>:<OUTROOT>:<SPLITS> ...", sequential), syngr_stage.sbatch (CPU, SEEDS=42 or 42+43+44:
    │                              plan -> eval waves -> report); tools/syngr_watch.py = read-only watcher of the SynGR + T3 jobs (exits on new events, restart it; state + log in
    │                              logs/syngr_watch*); tools/syngr_report.py plan|report -> geo/r26_syngr{_plan}.json (both rules, paired vs MD-MFD / MQL4GRec, T2 gate); tools/r26_fp_equal.py <timing dir> = T3 FP16 vs FP32 top-10 / HR@10 equality
    ├── mfd/round20_collect.sbatch §20 Tasks 2/3 + Task 0-dense collection (CPU, tools/round20_collect.py: per-seed CIs vs C of the same seed, dense CIs, rescue split -> geo/round20_<D>.json)
    ├── mfd/timing_h200.sbatch     ms/user on an H200 into a separate folder (MODE=mfd one setting | MODE=c C's test beam search)
    ├── expl/expl.sbatch           exploration jobs (STEP=first|infer|group|firstc|topk|decomp); tools/expl_part1.py = C-vs-ours per-user error analysis (CPU);
    │                              tools/expl_top10.py = §18 top-10 diagnostics (HR@k, concentration, overlap, misses; --fix = per-f cap / penalty); tools/sec17_18.py = §17/§18 tables + paired CIs
    ├── md/repro_v1.sbatch         reproduction check of the v1 sets (MODE=full retrain | reassign = stage 2 on the locked tokenizer)
```

Where to look for what:

| task | look at |
|---|---|
| implementing the port | `docs/PORTING.md`, then `docs/MDRQVAE.md` / `docs/MFD.md` |
| understanding an old file | `docs/LEGACY_MAP.md` |
| running anything | §4 and `sbatch/template.sbatch` |
| environment problems | `envs/SETUP.md` |

---

## 3. Key paths (outside the repo)

| what | path |
|---|---|
| this repo | `/scratch/yw8866/mmgen` |
| env overlay (copy, used by all jobs) | `/scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3` |
| original GRID overlay (**never modify**) | `/scratch/yw8866/grid_env/overlay-25GB-500K.ext3` |
| Singularity image | `/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif` |
| run outputs (all generated data, checkpoints, results) | `/scratch/yw8866/mmgen_runs/` |
| job logs | `/scratch/yw8866/mmgen_runs/logs/` |
| W&B offline runs | `/scratch/yw8866/mmgen_runs/wandb/` |
| HF cache | `/scratch/yw8866/hf_cache` (LLaMA-7B in `hf_cache/macrec_plm`) |
| secrets (W&B key), **outside git** | `~/.config/mmgen/secrets.sh` (chmod 600) |
| smoke-test run dir | `/scratch/yw8866/mmgen_runs/smoke_tiger_Instruments/` |
| baseline data (processed + features + SID index files) | `/scratch/yw8866/mmgen_runs/data/<D>/` |
| raw Amazon-18 meta + downloaded images | `/scratch/yw8866/mmgen_runs/raw/amazon18/{Metadata,Images}` |
| tuned baselines (§24.4; never in `baselines/`, which `collect_baselines.py` globs) | `/scratch/yw8866/mmgen_runs/baselines_tuned/<D>/<baseline>_<TAG>/seed42/` |
| SynGR runs (round 26) | `/scratch/yw8866/mmgen_runs/syngr/<D>/tok/`, `.../<D>/<SETTING><TFV>/seed<S>/` (e.g. code447, paper447) (own-rule model at the run dir top, snapshots `snaps/ep<EEE>/seed<S>/`, gate `syngr/gate/<D>/`); transformers 4.45 side dir `/scratch/yw8866/envs/syngr_tf445` |
| baseline runs | `/scratch/yw8866/mmgen_runs/baselines/<D>/<baseline>/seed<S>/` (`run_summary.json`) and `.../<D>/tok/` |
| MD-RQ-VAE tokenizer runs | `/scratch/yw8866/mmgen_runs/md/<D>/tok/<attempt>/` |
| frozen MD SID sets (official) | `/scratch/yw8866/mmgen_runs/md/sids/v1/<D>/1+X+X/` (see `docs/MDRQVAE.md` §A2) |
| MQL4GRec reference clone (ships Instruments LLaMA/CLIP features + index files) | `/scratch/yw8866/tmp/ref/MQL4GRec` (@5ad9c27) |
| old GRID repo (source of `legacy/`) | `/scratch/yw8866/GRID` (contains an un-rotated W&B key) |
| old Tmall data, embeddings, dumps | `/scratch/yw8866/rec-tmall/` |
| old checkpoints / SIDs | `/scratch/yw8866/logs/{train,inference}/...` (see `PROVENANCE.md`) |
| upstream MACRec clone | `/scratch/yw8866/tmp/macrec_upstream` |

---

## 4. Setup and running

**Cluster:**
- Slurm + Singularity.
- GPU account `torch_pr_69_tandon_advanced`; CPU account `torch_pr_69_general`.
- **Default GPU is A100** (`--gres=gpu:a100:1`), which queues faster than H100. Override at submit
  time with `sbatch --gres=gpu:h100:1 ...`.
- **GPU-utilization policy:** HPC cancels jobs whose mean GPU utilization stays below about 60%
  for more than 2 h. One 13M-parameter T5 training uses only about 30% of a GPU (job 20617403 was
  cancelled at 32%). So **train with `sbatch/baselines/pack_train.sbatch`**, which runs several
  runs concurrently (5 runs: 97% utilization, job 20637308), and run evaluation as separate short
  jobs (`baseline.sbatch STAGE=eval`, under 1 h each).
- Do not run heavy Python on the login node: submit an sbatch.

**Environment (already built).** Python 3.10.20, conda env `py310`, torch 2.6.0+cu124,
transformers 4.47.0. Details and the rebuild procedure are in `envs/SETUP.md`.

```bash
# rebuild the env copy (only if lost/broken; never while a job has it mounted)
sbatch /scratch/yw8866/mmgen/sbatch/build_env_macrec.sbatch

# interactive use (read-only)
singularity exec --nv --bind /scratch/yw8866 \
  --overlay /scratch/yw8866/envs/macrec/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif \
  bash -c "source /ext3/env.sh && conda activate py310 && cd /scratch/yw8866/mmgen/macrec && python ..."
```

**Required environment variables.** All are set in `sbatch/template.sbatch`:
- `USE_TF=0`: the overlay has TensorFlow + Keras 3, which crashes transformers.
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`: torch 2.6 `torch.load` default vs MACRec's checkpoints.
- `HF_HOME=/scratch/yw8866/hf_cache`.
- `TMPDIR` under `/scratch/yw8866/tmp/`.
- The W&B key, sourced from `~/.config/mmgen/secrets.sh`. If absent, `WANDB_MODE=offline`.

**New job:**
1. `cp sbatch/template.sbatch sbatch/<name>.sbatch`.
2. Edit the job name, time, and the payload. For long payloads, use a separate `.sh` file as the
   smoke test does.
3. `sbatch sbatch/<name>.sbatch`.
4. The log goes to `/scratch/yw8866/mmgen_runs/logs/<name>_<jobid>.out`.

**Smoke test / TIGER-style baseline:**
```bash
sbatch sbatch/smoke_tiger_instruments.sbatch                                     # 5 epochs (default)
sbatch --export=ALL,T5_EPOCHS=50 sbatch/smoke_tiger_instruments.sbatch           # 50 epochs
```
The pipeline is: LLaMA-7B text embedding → text-only RQ-VAE (4×256) → MACRec SID assignment and
collision fix → T5 `seqrec` → trie beam search (20 beams). Steps whose outputs already exist in
the run dir are skipped. Set `RUN=` for a fresh run dir.

**Baselines (§4b):**
```bash
sbatch sbatch/data_fetch_images.sbatch                 # meta + images (CPU)
sbatch sbatch/features.sbatch                          # LLaMA + CLIP features
sbatch --export=ALL,D=Instruments sbatch/baselines/tokenizers.sbatch
sbatch --export=ALL,D="Arts Games" sbatch/baselines/kmeans.sbatch     # MACRec k-means on CPU FIRST (GPU would sit idle)
sbatch --dependency=afterok:<kmeans job> --export=ALL,D="Arts Games",ONLY="mql macrecpaper" sbatch/baselines/tokenizers.sbatch   # datasets run concurrently
sbatch --export=ALL,RUNS="Instruments:mql:43 Instruments:macrecpaper:43" sbatch/baselines/pack_train.sbatch   # packed training
sbatch --export=ALL,RUNS="Instruments:mql:43" sbatch/baselines/pack_eval.sbatch    # ONE run per eval job (<2 h, see §6)
sbatch --export=ALL,D=Instruments,B=mql,SEED=42 sbatch/baselines/baseline.sbatch   # B in tiger_text|tiger_image|mql|macrec|macrecpaper
```
- Fine-tuning settings live in `sbatch/baselines/run_baseline.sh`. Before training, each run writes
  `run_config.json` (shell settings + every resolved argument + T5 config + GPU, via
  `finetune_ext.py --run_config_file`). **`config.json` in a run dir is the HF model config** and is
  overwritten on every save; runs before 2026-10-26 have their settings only in `config_eval.json`
  and `training_args.bin`.
- Baselines: `tiger_text` (A), `tiger_image` (B), `tiger_fnorm` / `tiger_fraw` (E early fusion),
  `mql` (C), `macrecpaper` (D, official), `macrec` (D as shipped, deviation). Controls: `mqltext` /
  `mqlimage` (C's SIDs, seqrec only), `mdmt122` (MD 1+2+2 + C-style multi-task), `mdmv122` (MD 1+2+2 +
  multi-view history augmentation), `plug122|plug122s|plug133|plug133s` (plug-in, C's recipe). `DRYRUN=1` runs the exact
  training command through `config_dryrun.py` into `mmgen_runs/plugin/dryrun/` (no training). `run_baseline.sh` uses `MACREC_DIR` (frozen code copy) when set;
  `pack_eval.sbatch` and `pack_mfd_train.sbatch` set it.
- Effective batch = per-device × 2 GPUs × grad-accum 2, as in both repos' launchers, emulated on
  1 GPU with grad-accum 4.

---

## 5. MACRec pipeline in one paragraph

Text embeddings come from `data_process/amazon_text_emb.py` (LLaMA-7B, title and description,
mean-pooled → `<D>.emb-llama-td.npy`). Image embeddings come from `clip_feature.py` (CLIP
ViT-L/14 → `<D>.emb-ViT-L-14.npy`), which **needs raw Amazon-18 meta with image URLs, not in the
repo**. Next, `data/kmeans.py` makes pseudo-classes, `cross_index/main.py` trains the tokenizer
(two RQ stacks, text and image, 4×256, optional cross-modal contrast), and
`cross_index/generate_indices_distance.py` assigns SIDs. That script resolves collisions by
re-assigning the last levels to the next-nearest codes, and writes
`<D>.index_{lemb,vitemb}_<name>.json` with token strings `<a_k><b_k>…` (text) or `<A_k>…`
(image). Then `finetune_contrastive.py` trains T5 on tokenized SID strings (tasks `seqrec`,
`seqimage`, cross-modal tasks), and `test_ddp_save.py` runs trie-constrained beam search with
hit@{1,5,10} and ndcg@{5,10}. Finally `ensemble.py` merges the text-SID and image-SID runs into
the MACRec number. Splits are leave-one-out: train = prefixes of `items[:-2]`, valid
`items[-2]`, test `items[-1]`, history ≤ 20. Full component map with line numbers:
`docs/PORTING.md` §1.

---

## 6. MACRec gotchas (all verified; work around without editing `macrec/`)

| issue | workaround |
|---|---|
| `--use_cross_rq` is `type=bool`: `--use_cross_rq False` **enables** it (`cross_index/main.py:41`) | omit the flag to disable |
| `generate_indices_distance.py` crashes for checkpoints trained without cross-RQ (expects per-level distance lists) | text-only tokenizer: `--use_cross_rq True --begin_cross_layer 4` (with 4 levels the cross branch never fires, so the model is a plain RQ) |
| under numpy ≥ 2 the collision fix silently leaves duplicate SIDs (`np.int64` repr in str-based de-dup); symptom `check: False` | run it with `np.set_printoptions(legacy='1.25')` via `runpy` (see `sbatch/smoke_tiger_instruments.sh`) |
| `main.py` parses `--{text,image,recon}_contrast_weight` but never passes them to `CrossRQVAE` | defaults 1.0 / 1.0 / 0.001 always apply |
| `cross_index/main.py` always loads both modalities; `data.py:47-50` always opens both index files | text-only: pass the text `.npy` as `--image_data_path`, and the text index as `--image_index_file` |
| `cross_index/scripts/gen.sh` calls a non-existent script | use `gen_code.sh` |
| `data/kmeans.py` hard-codes `dataset="Games"` | edit a copy, not the original |
| sequential beam-search eval keeps the GPU ~12% busy; job 20819917 (4 runs) was cancelled at 2 h 09 | `pack_eval.sbatch` with ONE C/D run per job (~40 min); submit several jobs |
| bash reads a script while it runs: editing `run_baseline.sh` during a job broke job 21047067 (syntax error after its last eval) | `pack_*.sbatch` / `baseline.sbatch` now run a snapshot copied to `$TMPDIR` at job start |
| k-means (sklearn, CPU) inside a GPU job leaves the GPU idle; Arts+Games took >2 h and the cluster cancelled job 20806460 | run `sbatch/baselines/kmeans.sbatch` on the CPU account first; `tokenizers.sh` skips existing k-means files |
| `scontrol update` / `hold` / `nice` on our pending jobs fails with "Unspecified error" | job order can only be set at submit time (`--dependency=after:<job>`); otherwise cancel and resubmit |
| `tokenizers.sbatch` asks for `gpu:a100` only; job 21251957 waited 17 h for an A100 | submit with `--partition=a100_tandon,h100_tandon,h200_tandon --gres=gpu:1` |
| HF schedules `epochs × floor(batches / grad_accum)` steps, so runs can end at a fractional epoch (Arts 1+3+3: 21,000 steps = epoch 198.1) | normal; the cosine schedule has finished |
| MD-RQ-VAE tokenizer training is not bit-deterministic (GPU kernels, sklearn k-means init): a rerun gives SIDs of the same quality but different codes | expected; check it with `docs/MDRQVAE.md` A3.7; use your own NAME/TAG so the official files are not overwritten; for exact v1 use the locked files |
| HF `resize_token_embeddings` (mean-resizing) gives every added token (all SID codes) the SAME embedding row, so an untrained model cannot distinguish codes | sanity checks on untrained models must re-init the added rows randomly (`mfd_eval.py --random_init`); trained models are unaffected ; finetune_r25's 5-step smoke compares ranks inside the near-tie interval (noinit), and checks the HR rules by replaying them on the logged simulation values (HR of the same weights varies between passes) |
| C's seed-42 train.log prints `deepspeed='./config/ds_z3_bf16.json'`, but `finetune_contrastive.train()` sets `args.deepspeed = None` right after that print | not a config difference; compare printed args with printed args (`plugin_config_diff.py`) |
| the chain eval's `save_seqrec_20.json` stores users in sampler order, not dataset order | align by `all_users` (= dataset index), as `sbatch/tools/mfd_paired.py` does |
| `pack_train.sbatch` (24 CPUs, long time limit) is rejected on h200_tandon ("partition not valid for this job") | train with `--partition=a100_tandon,h100_tandon --gres=gpu:1`; H200 only for evals |
| ms/user is GPU-dependent; every baseline cost file is from an H200 | evaluate with `--partition=h200_tandon` (queue reason `QOSGrpGRES` = account H200s busy) |
| transformers 4.47.0 does **not** divide the loss by `gradient_accumulation_steps` (accelerate's division is disabled in `create_accelerator_and_postprocess`; `training_step` does not divide), so 256 x 4 runs backprop the SUM of 4 micro-batch means (~4 x the gradient) and are clipped at max_grad_norm 1.0 on every step (P1a pre-clip median 2.7) | all runs in this repo share it, so comparisons between 256 x 4 runs are fair; a run with a different accumulation (e.g. §21's grouped runs, 1 micro-batch, median 0.76, 12–14% clipped) is in a different optimisation regime — match the accumulation, not just the rows per step (`docs/MFD_REPORT.md` §21.2) |
| `config_dryrun` stops before `trainer.train()`, so gate dry runs never draw a batch: a collator / dataset mismatch passed both gates and crashed packs 23398867 / 23291837 at step 0 | `finetune_r21.py` collates one training example at trainer init (also in dry runs); from §22.7 on, gates also run 5 real optimizer steps (`--smoke_steps 5`) |
| a timing job of Python-trie beam search keeps the GPU ~12% busy, so it is cancelled after 2 h like the evals; one protocol job for all methods would take ~35 h | §23 splits into serial jobs < 2 h on the same GPU type, each repeating an anchor measurement (P1a K_f 50 + C on fixed users); Games C / D / C-fast run one pass per job |
| P1a inference calls `model.encoder` / `model.decoder` directly, so `FlopCounterMode` names both `T5Stack` and a name-based encoder/decoder split gives 0 | split FLOPs with forward hooks on the modules (`r23_timing.flops`) |
| dry runs (`config_dryrun`) never pass through `transformers.TrainingArguments` wrappers (finetune_mfd's `prediction_loss_only`, finetune_ext's workers, §24's max_grad_norm), so a dry-run dump shows HF defaults for those fields | check such settings in the 5-step smoke run of the exact command (`smoke.json`), as `tools/r24_config_diff.py` does for gn5; gate scripts must make a failing config diff fatal (no `&&` chains under `set -e`) |
| a stage job with `--dependency=afterany:<evals>` starts when those evals are CANCELLED | cancel the dependent job before the evals; stage decisions must stop on missing results (`r24_report.py --stage a1` exits 2) |
| the r21 / r24 runs (incl. M) trained with `prediction_loss_only=False` (their `training_args.bin`), although finetune_mfd's wrapper sets True by default: wrapper order decides; a new entry that imports finetune_contrastive earlier can change it (round-25 gate caught it) | finetune_r25.py pins it to M's value; check real values with `tools/r25_targs.py`, not only dry runs |
| evaluation on different GPU types (H200 vs H100) can change a few DEEP ranks (≥ 13; fp32 kernels) but not ranks ≤ 10 or any reported metric | compare at ranks ≤ 10 (`tools/r25_rankcmp.py`); merged train + eval packs are fine for accuracy, latency stays on H200 |
| several C / D trie beam-search evaluations CONCURRENT on one GPU time-slice their tiny kernels: 98% "utilisation" but 277–375 ms/user instead of 17–21 ms alone (§25.6 jobs 26291116–28 / 26296514–16 all hit 2 h) | run C / D evaluations one at a time per job (`cema.sbatch` MODE=eval is sequential), several per job only sequentially, each job < 2 h |
| `amazon_text_emb.py` sets `local_files_only=True` whenever `--model_cache_dir` exists | pre-download (`snapshot_download`) into that dir first |
| HF Trainer `report_to=None` means *all*, so it logs to W&B and TensorBoard; upstream `finetune_full.sh` sets `WANDB_MODE=disabled` | our jobs keep W&B on (offline when there is no key) |
| `evaluation_strategy=` is deprecated | works in transformers 4.47; **do not upgrade transformers past 4.47** |
| "missing keys … lm_head.weight" when the best model reloads | benign (T5 tied embeddings) |
| `OSError: Device or resource busy: .nfs…` at the end of DataLoader runs | benign NFS temp cleanup |

---

## 7. Results so far (Amazon)

| run | dataset | hit@1 | hit@5 | hit@10 | ndcg@5 | ndcg@10 | job / where |
|---|---|---|---|---|---|---|---|
| TIGER-style smoke, 5 epochs | Instruments | 0.0001 | 0.0011 | 0.0029 | 0.0006 | 0.0012 | 20532665 (6,232/6,250 unique SIDs, numpy-2 bug) |
| TIGER-style smoke, 50 epochs | Instruments | 0.0127 | 0.0396 | 0.0615 | 0.0268 | 0.0338 | 20539125, `mmgen_runs/smoke_tiger_Instruments/t5_seqrec_50ep/` |

These are pipeline checks, not tuned baselines: 50 epochs vs MACRec's 200 with early stopping,
on 1 GPU instead of 2. Every future result goes here and in `docs/` as appropriate.

**Final baseline table (TEST, mean over seeds 42/43/44, HR@10 / NDCG@10; C/D merged list).**
Full tables, std, single-list results and cost: `docs/BASELINE_REPORT.md`;
raw: `mmgen_runs/baselines/baselines_all.json` (`python3 sbatch/tools/collect_baselines.py`).

| baseline | Instruments | Arts | Games |
|---|---|---|---|
| A TIGER-text | 0.1154 / 0.0876 (−5.5% / −7.8%, miss) | 0.0986 / 0.0661 (−15.5% / −18.0%, miss) | 0.0885 / 0.0471 (+3.3% / +4.1%) |
| B TIGER-image (no target) | 0.1139 / 0.0883 | 0.0957 / 0.0657 | 0.0782 / 0.0415 |
| C MQL4GRec | 0.1310 / 0.1006 (+1.4% / +0.9%) | 0.1262 / 0.0898 (+0.6% / 0.0%) | 0.1007 / 0.0537 (0.0% / −0.2%) |
| D MACRec paper setting | 0.1310 / 0.1011 (−3.9% / −3.4%) | 0.1255 / 0.0893 (−5.6% / −6.3%, miss) | 0.1020 / 0.0539 (−5.4% / −4.5%, miss) |
| D MACRec as shipped (1 seed) | 0.1221 / 0.0949 (−10.4% / −9.3%, miss) | — | — |

**MD-RQ-VAE chain decoder and E (seed 42, TEST, one list; HR@10 / NDCG@10; decoder passes /
user).** Full tables, controls and cost: `docs/MDRQVAE_REPORT.md` §5, §5.1, §7.3.

| method | passes | Instruments | Arts | Games |
|---|---|---|---|---|
| MD 1+2+2 (official SID) | 6 | 0.1181 / 0.0932 | 0.1059 / 0.0739 | 0.0885 / 0.0468 |
| MD 1+3+3 (official SID) | 8 | 0.1161 / 0.0916 | 0.1027 / 0.0726 | 0.0899 / 0.0475 |
| E-norm (rescaled) | 5 | 0.1055 / 0.0822 | 0.0825 / 0.0520 | 0.0843 / 0.0454 |
| E-raw | 5 | 0.1132 / 0.0870 | 0.0902 / 0.0565 | 0.0859 / 0.0448 |
| C's SIDs, seqrec only (text / image) | 5 | 0.1036 / 0.0832, 0.1081 / 0.0853 | 0.0880 / 0.0603, 0.0921 / 0.0625 | — |
| MD 1+2+2, C-style multi-task | 6 | 0.1126 / 0.0894 | 0.1007 / 0.0726 | — |
| MFD stage 1, joint / C-style merge (3 passes, 6.7 ms/user) | 3 | 0.1177 / 0.0923, 0.1183 / 0.0926 | 0.0990 / 0.0685, 0.0980 / 0.0678 | — |
| MFD 1+2+2, Part B setting (K_f=100, w=1/0.5/0.5) | 3 | 0.1210 / 0.0936 | 0.1044 / 0.0705 | — |
| MD 1+2+2 chain + multi-view aug | 6 | 0.1188 / 0.0940 | 0.1061 / 0.0736 | — |
| MFD 1+2+2 + multi-view aug, K_f=20 / Part B setting | 3 | 0.1208 / 0.0948, 0.1237 / 0.0959 | 0.1023 / 0.0710, 0.1066 / 0.0729 | — |
| MFD 1+3+3, K_f=20 / own Part B setting (K_f=256) | 4 | 0.1196 / 0.0931, 0.1221 / 0.0938 | — | — |
| Plug-in 1+2+2 main in C's recipe: text / image / merged (2 × 4 passes) | 4 | 0.1227 / 0.0960, 0.1238 / 0.0966, 0.1246 / 0.0975 | 0.1143 / 0.0805, 0.1144 / 0.0807, 0.1172 / 0.0826 | — |
| Plug-in 1+3+3 main in C's recipe: text / image / merged (2 × 5 passes) | 5 | 0.1207 / 0.0938, 0.1208 / 0.0942, 0.1217 / 0.0948 | 0.1119 / 0.0822, 0.1143 / 0.0829, 0.1162 / 0.0845 | — |
| MFD 1+2+2 + C's task mix A / B / C (K_f=100, w=1/.5/.5) | 3 | 0.1227 / 0.0949, 0.1202 / 0.0933, 0.1245 / 0.0962 | — | — |
| MFD 1+2+2 + multi-view aug, K_f=100, w=1/.5/.5 (Games row new) | 3 | 0.1237 / 0.0959 | 0.1066 / 0.0729 | 0.0908 / 0.0478 |
| + codebook init + soft f (AB2) / codebook init only (V2) | 3 | 0.1239 / 0.0962, — | 0.1180 / 0.0827, 0.1177 / 0.0833 | 0.0962 / 0.0508, — |
| **P1a lr 2e-3 (main method since 2026-11-29, §24.7), K_f 50, mean of seeds 42/43/44** | 3 | **0.1325 / 0.1020** | **0.1289 / 0.0937** | **0.1023 / 0.0538** |
| P1a (previous main method, §19), setting (ii) | 3 | 0.1291 / 0.1006 | 0.1227 / 0.0904 | 0.1009 / 0.0534 |
| V2-MFD at (iii) / P1a at (iii) (§17; **bold** = chosen on valid) | 3 | **0.1269 / 0.0981**, 0.1299 / 0.1013 | 0.1184 / 0.0834, **0.1227 / 0.0904** | 0.0938 / 0.0488, **0.1009 / 0.0534** |
| C seed 42 + codebook init, merged (§17 Part 3) | 5 | — | 0.1304 / 0.0931 | — |
| MD 1+2+2 chain + E1 / E2 (item-level encoder, §16) | 6 | 0.1157 / 0.0902, 0.1177 / 0.0929 | 0.1018 / 0.0706, 0.1064 / 0.0772 | — |
| Plug-in shared-f merged, 1+2+2 / 1+3+3 | 4 / 5 | 0.1201 / 0.0946, 0.1199 / 0.0934 | — | — |
| C seed 42 merged (paired reference for the plug-in; `docs/PLUGIN_REPORT.md`) | 5 | 0.1301 / 0.0998 | 0.1267 / 0.0897 | 0.1016 / 0.0544 |
| C / D, best single list (3 seeds) | 5 | 0.1287 / 0.0988, 0.1302 / 0.0997 | 0.1217 / 0.0871, 0.1218 / 0.0861 | 0.0970 / 0.0514, 0.0976 / 0.0513 |

Earlier per-seed notes:

**Baselines, Instruments, seed 42, TEST** (HR@10 / NDCG@10; C/D = merged list; pack_train 20637308,
pack_eval 20769295 + 20802837; runs in `mmgen_runs/baselines/Instruments/<B>/seed42/run_summary.json`):

| baseline | test HR@10 | test NDCG@10 | target | gap | status |
|---|---|---|---|---|---|
| A TIGER-text | 0.1131 | 0.0859 | 0.1221 / 0.0950 | −7.4% / −9.6% | miss |
| B TIGER-image | 0.1120 | 0.0867 | none published | n/a | n/a |
| C MQL4GRec | 0.1301 | 0.0998 | 0.1291 / 0.0997 | +0.8% / +0.1% | match |
| D MACRec, paper setting (`macrecpaper`) | 0.1321 | 0.1021 | 0.1363 / 0.1046 | −3.1% / −2.4% | match |
| D MACRec, repo as shipped (`macrec`) | 0.1221 | 0.0949 | 0.1363 / 0.1046 | −10.4% / −9.3% | miss |

Test beam search: 5 decoder steps × 20 beams per user, ≈21.7 ms/user on an H200 (uncontended).
The valid seqrec cost files come from a contended concurrent job and are not usable for cost.

Seeds 43/44 (test merged HR@10 / NDCG@10): MQL4GRec 0.1324 / 0.1013, 0.1304 / 0.1008;
MACRec paper setting seed 43 0.1304 / 0.1005, seed 44 0.1306 / 0.1007.

Data note: in Games, 2,287 items' first image URL is the same generic banner (`31BDm2VqflL.jpg`);
3,475 Games items (25.1%) share an identical image file with another item, which is why the
Games image tokenizers collide 25.8% before reassignment (Instruments 164 items, Arts 425).

---

## 8. Legacy facts worth knowing (Tmall; details in `docs/`)

- **MD-RQ-VAE (Tmall):** SigLIP2 1152-d, latent 512, codebooks 2048/1024/1024, EMA VQ.
  - Verified properties: additivity 0.9918 / 0.9885; normalized separation ratios text 1.105,
    image 0.745; shared balance +0.0798; CMI(t;i|f) ≈ 1.7% of H(t|f).
  - Collisions (36.2%) were left in.
- **MFD (Tmall):**
  - The best decoder was Run-C (PMQ + Query-f).
  - The "+27% t2" claim in `legacy/grid/AGENTS.md` is **invalid** (chain beam-collapse bug).
    The true t2@10 lead is about +0.003–0.006.
  - End to end, matched at 808 decoder states over 5 seeds: MFD 0.2152 vs chain 0.2135.
  - MFD gains coverage cheaply but orders worse inside the pool.
- **Licensing:** legacy code is Snap Inc. non-commercial research-only. MACRec ships no license.
  **Keep any git remote private** (§11).

---

## 9. Conventions and rules

- **`macrec/` upstream files stay unmodified.** Put new code in new files next to MACRec's
  (planned names in `docs/PORTING.md` §2.3), and subclass when behavior must change. The first
  git commit is pristine upstream, so `git diff f3c9707 -- macrec/` shows every local change.
- **`legacy/grid/` is read-only and never imported.** Cite it as `legacy/grid/<path>:<line>`.
- **No artifacts in git.** `.gitignore` blocks `*.pt *.pth *.ckpt *.pkl *.npy *.safetensors
  *.bin *.tfrecord* *.ext3 *.out wandb/ logs/ outputs/` plus generated MACRec embeddings and
  index files. Generated data goes to `/scratch/yw8866/mmgen_runs/`.
- **No secrets in git.** Before every commit:
  `git diff --cached | grep -nE 'wandb_v1_|WANDB_API_KEY=[0-9a-f]{40}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_'`
  must print nothing. Keys live only in `~/.config/mmgen/secrets.sh`. Never use `set -x` in jobs.
- **W&B stays enabled.** Do not set `WANDB_MODE=disabled`. Offline mode is acceptable when there
  is no key.
- **Overlays.** Jobs always mount the overlay `:ro`. Writes need `--fakeroot`, and only when no
  job is using it. Never touch the original GRID overlay.
- **Comparisons** (lessons from Tmall):
  - match the decoder-state budget between MFD and chain;
  - use paired bootstrap over the same test users;
  - use ≥ 3 seeds;
  - report coverage@pool and `P(rank<10 | covered)` alongside recall.
- Read SID widths and sizes from the files; never assume them.

---

## 10. Git history

| commit | content |
|---|---|
| `f3c9707` | pristine MACRec upstream `7a48e74` |
| `232a611` | legacy GRID reference, docs, env spec, job scripts |
| `7bef831` | smoke-test fixes and results; MACRec bugs documented |
| `f5144fc` | AGENTS.md, CLAUDE.md |
| `747c6c0`…`6202cc8` | baseline entry points, PlainT5 fix, packed train / sequential eval jobs |
| `84fc4d2`…`24ef25a` | Instruments results; tokenizer ONLY filter; CPU k-means job; one run per eval job |
| `bd4bb27`…`3e026d1` | MD-RQ-VAE model, attempts a01–a06, diagnostics, distance reassignment |
| `f6e5b9d`…`714968b` | official SID (reassigned), final-epoch checkpoint rule, v1 sets, CMI without shared images, E final-epoch tokenizer, TIGER A/B 3-seed report |
| `69b23fd`…`a7e6801` | Instruments chain decoder results, controls, `docs/MDRQVAE_REPORT.md`, v1 lock, docs restructure |
| `a6f8637` | Arts/Games chain decoder results (report §5.1) |
| `5f782e1`…`856de37` | C/D-gap controls code, E-raw Arts/Games results |
| `0ec4749`…`b0b54b4` | C/D-gap control results (report §5.2, BASELINE_REPORT §11), stale-status cleanup |
| `d4cf286`…`6171446` | v1 reproduction recipe (`docs/MDRQVAE.md` A3), `repro_v1.sbatch`, reproducibility check, newcomer wording |
| `15b6002`, `4c30cb2` | MFD stage 1 code (`macrec/mfd_*.py`, `sbatch/mfd/`); untrained-sanity embedding fix, `mfd_table.py` |
| `93b32d9` | MFD stage 1 results: `docs/MFD_REPORT.md`, `mfd_paired.py`, `paired_mfd.sbatch` |
| `4a6adca`…`5e29eca` | MFD Parts A–C code: L-level MFD, sweep, multi-view augmentation, pack training, eval jobs |
| `57a585f`, `df0a5f8` | MFD Parts A–C results: `docs/MFD_REPORT.md` §7–§12, `mfd_parts_table.py`, `mfd_paired_parts.py` |
| `15a2e1a`…`20db1ca` | Plug-in (MD SIDs in C's framework) code: views, config gate, training/eval jobs, first-token, paired + table tools |
| `e87ae13` | Plug-in results: `docs/PLUGIN_REPORT.md` (MD loses to C under C's recipe) |
| `91ff52e`…`bc8c0bc` | MFD with C's task mix: datasets, checks, gate, eval, paired tools; pack seed field |
| `84ab720`…`29e1744` | codebook-geometry-aware T5: model, entry, checks, gate, diagnostics, run scripts |
| `034c7af` | MFD task-mix results (`docs/MFD_REPORT.md` §13) |
| `79e5937`… | geometry data check; exploration tools |
| `c41a87a`…`48a2ce6` | `docs/EXPLORATION.md` |
| `41c9f46`…`f6e42a7` | §15 variants V1–V4, §16 encoder structure code, §14 report |
| `82ce9e5` | §15, §16 results |
| `5135802`…`8378533` | §17 code (f weight, offset penalty, ItemMFDT5, C + codebook init), sanity fixes, §18 tools (top-N lists, top-10 diagnostics, schedule-check runs) |
| `325f5de` | §17, §18 results (`docs/MFD_REPORT.md`), `sec17_18.py` |
| `abc953a`, `64d07ee` | `docs/EXPLORATION.md`: outcome of the proposals; wording |
| `c96ef7f`…`d372ac0` | §19 results summary; main method P1a + reproduction section |
| `b79db57`…`8e10f06` | §20 tools: expl_decomp, mfd_mv_infer, dense_head, dense_eval, timing job, P2 gate checks and fix |
| `fec088b` | §20 Tasks 0–1 results; 1c adopted (§19.7) |
| `b951848` | §20.5–20.9: Task 3 seeds, K_f check, Task 2 Arts, Task 0 dense extension; `round20_collect` |
| `60b73f8` | §21 code: r21 views / entry / eval / checks, gate, packs, eval, collection, stage 2 |
| `7113441`, `d9cc025` | K_f = 50 main setting, §21 setup; grouped loss = mean over views (clipping), per-step grad-norm logging |
| `b823838`…`574381c` | §19.5 clipping row; §21.2 Arts results; accumulation/clipping gotcha |
| `9d189dd` | §21 follow-up code: G0acc/A01acc, AC combos, gate checks, gain diagnostic, 3-seed / pairwise tools |
| `d65db02`…`7ae8a04` | §21.3–21.7 results, 3-seed Arts table, merged packs |
| `6b9bdda` | §21.9 tool; §22 code (E3, E2, E1) |
| `8904100` | r21 gate: P1aref dry run before the checks (Games gate fix) |
| `40036b7` | §22.4 E4 code |
| `9341b52` | finetune_r21: grouped collator for every grouped mode; collate-at-init guard |
| `b986758` | §20.7 closed, §22.1 / 22.2 step 1 / 22.4 results |
| `fa97f5b` | §22.5 E5 code |
| `21284c4` | §22.2 step 2, §22.5 results |
| `4bab1f8` | §22.6 E6 / §22.7 E7 code, smoke-step gate |
| `dec3646` | §22.6 E6 results |
| `6157ad3`, `4dad819` | §22.8 E8 / §22.9 E9 code, common round-22 run report; E8/E9 gate check device fix |
| `e09b0bd` | §21.9 table, §22.1/22.3/22.5/22.6/22.7 results |
| `2da1199`, (this) | E8/E9 check NFS fix; §22.10 E10a/E10b/E10c code, gates, reports |
| `7518dc3` | §22.10 E10a results; E10b/E10c pending |
| `8b3e050` | §23 inference-speed code (C-fast, timing harness, prep gate, jobs, report), §23.1 setup |
| `cad4463`…`2f0d2aa` | r23 submit / prep-resume / profile-flag fixes; C-opt lower bound; r22 E9k4 cross-dataset stage |
| `8c7caee` | §23 P1a-opt (exact faster P1a inference), its check and benchmark; report headline P1a-opt vs C-fast |
| `f918ba0` | r22 E9k4 x-dataset stage: round-22 gate on Instruments/Games |
| `4a53745` | §23.2–23.12 results (headline, all methods, figure, attribution, stage / FLOP / C-opt appendices, training cost); figure layout |
| `7a59aa8` | §22.8–22.11 results (E8, E9 incl. E9k4 seeds + Instruments/Games + pooled, E10b, E10c, round-22 summary); `r22_e9_pooled.py` |
| `055af48` | §24.2 Track B step 0 |
| `c39d593` | §24 code: finetune_r24 / r24_items / r24_check, run / gate / pack / stage / submit scripts, r24_report / r24_config_diff, P1a-opt on any checkpoint (opt@<dir>); §24.0–24.3 setup |
| `537883c` | §24 A1 carry rule: lr is part of A-best (lr + regularisation carried together into A2 and A+B), reasons logged |
| `ea7e3d0`, `dec0610`, `2dcf0a1` | r24 gate fixes: check-script label unpacking, float32 item-weight assertion, gn5 config diff via the smoke run, fatal config diff |
| `480faac` | r24 wave 2: lr2e3 / lr1e3_do02, A1 decision with the tested pair, short eval limits, B validation-loss check |
| `acb16d4` | r24 wave 3: baseline tuning path (LR_OVERRIDE / BS_OVERRIDE in run_baseline.sh), P1a lr 3e-3 / 4e-3, STAGE lrpeak, STAGE ab waits, stability metrics |
| `34ec18c` | §22.9 (continued) E9k4 3 x 3; §24.1 A1 results and decision, §24.2 Track B results, §24.4 baseline tuning (in progress; nothing vs baselines final) |
| `3f246ff` | §24.1.3 lr peak / A2 / A+B / best / Games s42, §24.4 baseline lr grid results (C / D best at own settings); wave 4: §24.5 C lr 3e-4, §24.6 lr-specificity (model tokens v2 / noinit, finetune_geo assert allows --geo none with --item_enc, chain in r24_baselines, r24_lrspec.py) |
| `202ac81` | r24 wave 4 resubmit: v2 config-diff whitelist gains model_config.struct_mode; r24_wave4.sh PART=mfd |
| `5d59d57` | §24.1.4 lr 2e-3 3 datasets × 3 seeds (goal vs C met on test; validation n.s.); §24.6 resubmission note |
| `7d425a8` | §24.6 lr-specificity results (only full P1a gains); §24.5 Arts C lr 3e-4; Instruments C lr 3e-4 eval resubmitted (EADDRINUSE) |
| `ceda62e`, `ac5bba8` | r24_main.py; §24.8 re-test code (r21/r22 `_lr2e3`, retest gate / diff / stage), r24_report vs M, r24_lrspec 3 datasets + grad norms + plot, r24_cont.sh |
| `d759316` | §24.7 main method P1a lr 2e-3 (reproduction, 3 × 3 vs C / D / P1a), §19 marked previous; §24.8 4a (1c) results, 4b setup; docs/MFD.md |
| `2124ce4`, `5acc4c7` | §24.5 final (baseline lr grid, C stays own), BASELINE_REPORT §12; §24.7 latency check |
| `36d10e3`, `eec7d7b` | §24.6.1 lr-specificity on 3 datasets (tables, gradient norms, figure) |
| `2860c6f` | §24.8.2 4b results (A01 / C033 / E9k4 at lr 2e-3: none qualifies) |
| `6cfcd76`, `4c5f7a9` | §25 code: finetune_r25 (selection / EMA / beta2), r25 run / eval / pack / gate / check / submit scripts, r25 config diff + smoke check, run_r22_train.sh lr1e3 / lr3e3 suffixes; §25.0 setup; report / stage tools |
| `51220f2` | §25 gate fix (prediction_loss_only pinned to M's False), identity criterion at ranks ≤ 10, rankcmp / targs tools, resubmission |
| `4988a78` | §25 smoke simulation: scripted loss for every kind (re-measured EMA loss noise ~1e-8 reset the strict-< patience); second resubmission |
| `6bc4695` | §25 smoke: save -> reload rank checks at >= 0.99 (untrained near-ties; Games 1 / 512); third resubmission |
| `9316664` | pack_r25 EVAL_ONLY=1 (Arts E9k4 lr 3e-3 eval OOM with 4 evals on one GPU); round-25 results so far |
| `a5fda99` | §25.2–25.4 T1–T4 results (EMA 0.999 + HR@10 checkpoint +0.0047 test vs M); A100 identity check passed |
| `0b30059` | §25.5 combination rule (> EMA-by-HR + 0.001), `sel` seeds 43 / 44 now, E1 seeds nice 100; §25.6 C + EMA fairness control (finetune_cema, cema / cema_stage sbatch, r25_cema tool; run_baseline.sh CEMA_ARGS / SPLITS / NO_SUMMARY) |
| `dc0e957` | §25.6 C + EMA evaluations sequential per job (concurrent beam searches 13–18× slower); STAGE best result (combination not adopted) |
| `1b5140f` | §25.1 E1 final (E9k4 below M at every lr, closed); §25.5 EMA-by-HR seeds 42–44 (Games s43 pending): targets met on Arts / Games, Instruments at target |
| `04683f9` | §25.7 ablation code: r25 tokens noinit / noitem / nomv / lr5e4 (+ config diff / smoke check), EVAL_RULES, chain under F via cema (TAG / LR / EPOCHS, --cema_ref_allow, EPOCHS_OVERRIDE, single-list stage), r25_ablate_submit.sh |
| `5ac3bc7` | §25.8 TIGER-text lr 1e-3 seeds: r24_base_pack / r24_base_eval optional seed field, r25_tiger_submit.sh |

---

## 11. Remote

None configured yet. The repo must be **private**, for licensing reasons (§8).
Once configured, record the URL here.

---

## 12. Keeping this file current

Update AGENTS.md in the **same commit** as any change that:
- adds, moves or removes a top-level file, a module, or an sbatch;
- changes a setup step, an env variable, a package version, or a path;
- discovers a new gotcha (§6);
- produces a result worth comparing (§7);
- resolves an open decision from `docs/PORTING.md` §6 (record the choice here and there).

Also update the "Last updated" date and the status line in §1.
The PAPER_REPORT §4.1 main table is GENERATED: `python3 sbatch/tools/paper_main_table.py > mmgen_runs/paper/main_table.md` (bold / underline over all rows incl. † reported rows; also prints the MACRec reproduction-gap table); never hand-edit it.

**`docs/PAPER_REPORT.md` is the paper-aligned summary (main line only, paper names, master table §0). Whenever a result lands,
update `MFD_REPORT.md` as usual AND the affected rows / sections of `PAPER_REPORT.md` (incl. the master table's status) in the same
commit. Internal codes appear there only in its §10 mapping table.**
| `2441031` | §25.8 main table tool r25_main.py + interim table, §25.9 1c on F, §25.6 interim C + EMA, §25.7 setup, §25.5 Games seed 43 |
| `240d55c` | §25.7 gate fix: nomv soft-prompt key rename (seqrec_mv -> seqrec, same prompt) allowed in r25_config_diff; r25_ablate_submit.sh PART=mfd (MFD gates + packs only) |
| `318e554` | §25.7 gate fix 2: finetune_r25 smoke rank checks tie-aware (rank inside the target's near-tie interval, tol 1e-4; noinit's identical initial SID rows gave exact agreement 0.84); exact shares still logged |
| `412e030` | §25.8 final main table (TIGER-text row at own lr, lr 1e-3 side row), §25.6 C + EMA final (Games) |
| `4d10282`, `20f690d` | §25.10 E-attn code (tokenizer model / entry / SID wrapper, gates, diagnostics, downstream baseline tiger_feattn, stage + report) and setup |
| `661b9cd` | §25.10 tokenizer smoke: wrap the loader for small catalogs (Instruments has 4 batches of 2048; gate 26699484); chain resubmitted |
| `4b8bb5b` | §25.10 Instruments E-attn tokenizer NaN at epoch 63 (26702013; Arts / Games fine): one unchanged retry per dataset in eattn_tok.sbatch, diagnostics always on all 3, eattn_submit.sh TOK_D= retrains a subset without the gate |
| `15030f7` | §25.7 gate fix 3 (gates 26692700–02): finetune_r25 smoke HR rules checked by replaying the rule on the logged simulation values (noinit near-tie HR noise across passes of the same weights), class check ignores the `Geo` prefix (noitem reloads as GeoMFDT5 in the smoke process); E-attn: retry was useless (tokenizer run is deterministic, NaN at epoch 63 both times) -> eattn_tok.sbatch MODE=debug + tools/eattn_nan_debug.py (NaN localisation) |
| `b9fa113` | §25.10 E-attn projection pre-norm (LayerNorm per projection before v1's fusion, `--pre_ln 1`; v0 without it diverged on Instruments by scale drift of the projections, localised with eattn_nan_debug.py); v0 outputs moved to e_attn/v0_nopreln/; no retry loop (run is deterministic); full chain resubmitted |
| `6ef76cb` | §25.10.1 E-attn tokenizer diagnostics (all 3 datasets, 500 epochs, no NaN; SID hashes); §25.7 ablation gates passed (26710510–12) |
| `076b286` | `docs/PAPER_REPORT.md` (paper-aligned main-line report, paper names, master table, source per table); §25.7 interim ablation results (Arts / Instruments seed 42) in MFD_REPORT; rule: update PAPER_REPORT with MFD_REPORT |
| `931f402` | BASELINE_REPORT §13: baselines we did not run (BERT4Rec, SASRec, FDSA, S3-Rec, MISSRec, P5-CID, VIP5) as reported in MACRec arXiv:2511.15122v2 Table 2 (rule: anything we ran uses our own numbers); PAPER_REPORT §4.4 + master table rows |
| `cd18324` | MISSRec provenance (BASELINE §13, PAPER_REPORT §4.4), main table generated by `sbatch/tools/paper_main_table.py` († block, bold / underline over all rows; MD-MFD best in 12 / 15), draft table note + sentence and MACRec reproduction gap (PAPER_REPORT §9); `docs/data/reported_macrec_table2.csv` |
| `f40ec08` | PAPER_REPORT §9: MACRec reproduction statement (shipped vs paper configuration, checks done, unresolved pattern) for reviewers |
| (this) | PAPER_REPORT §9: "remaining pattern" bullet removed from the MACRec reproduction note (user: minor, not for the paper) |
| (this) | round 26 T1 setup: SynGR vendored (third_party/SynGR @60c76cb, PROVENANCE), syngr_wrap/syngr_train.py, sbatch/syngr/ (tokenizer on CPU, gate + pack), run_baseline.sh B=syngr (eval only) |
| (this) | round 26 T3: r23_timing --dtype fp32/fp16/bf16 (weights cast; anchor stays fp32), --b64_users (fixed batch-64 subset), SynGR beam method; r23_p1aopt fp16-safe (RMS norm cast + bias dtype as HF; fp32 unchanged); r23_job STEP=time26 -> timing/r26/ |
| (this) | round 26 T4 wording (PAPER_REPORT §1.1 target-domain-only note, §2.1 shared-specific framing, §3 exclusions + SynGR row, §4.4 / §9 MISSRec factual note, §6.1 caveat, master rows); MFD_REPORT §26.0 (SynGR alignment table, code-vs-paper list, T3 protocol) |
| (this) | round 26 T1: syngr_eval / syngr_stage sbatch, tools/syngr_report.py (snapshot plan, both selection rules, paired CIs vs MD-MFD / MQL4GRec, T2 gate) |
| `7768341`, `a5e147a`, (this) | syngr_stage in-flight markers (no duplicate evaluations between stages); §26.1 SynGR tokenizer results (all SIDs unique; collisions text 2.6–4.8%, image 3.3–25.7%) |
| (this) | round 26 T1 change (user): SynGR code vs paper setting under our transformers 4.47, seed 42 first; wrapper turns off 4.47's model_accepts_loss_kwargs (SynGR's **kwargs forward would pass num_items_in_batch to T5) = how 4.47 trains our plain-T5 baselines; run dirs syngr/<D>/<SETTING><TFV>/; report / stage / timing take the run name |
| (this) | MFD_REPORT §26.2 (code vs paper setting, job chain), PAPER_REPORT master-table job IDs |
| (this) | syngr_pack GATE_FIRST=1: 5-step gate inside the training job; SynGR now ONE run per GPU (3 runs sharing a GPU: 5-7 s/step at 24% utilisation; code setting OOM at > 54 GB per run) |
| (this) | syngr_watch.py; ablations paused (user); MFD_REPORT §25.7 update (Games pack 26710515 timed out; lr 5e-4 Instruments: gaps of w/o codebook init / item-level encoder shrink to +0.0051 / +0.0078), §26.2 jobs; PAPER_REPORT statuses |
| (this) | lr 5e-4 ablation packs 26710517 (Arts) / 26710520 (Games) cancelled by the user to free GPUs for SynGR; statuses |
| (this) | §25.10.2 E-attn downstream results, §25.7 chain under F (lr 2e-3 final); Games r21_eval / r22_run evals need > 2 h on an A100 (log written only at the end: an empty log is not a hang) |
| (this) | §25.10.2 placement wording: E variants to the appendix (pre-set rule) |
| (this) | SynGR exact resume + part chaining (syngr_next.sbatch, resume_test.py), training-time estimate (§26.2); T3 latency on A100 (r23_job OUT26=r26_a100) |
| (this) | SynGR resume tests on CPU exact (§26.2); early-stopping-counter test 27188022 running |
| (this) | §26.3 T3 latency interim (Arts, H200: FP16 equality, speedups), sbatch/tools/r26_fp_equal.py; decisive early-stopping resume test 27199482 (lr 0) |
| (this) | §26.3 T3 latency Instruments (H200) |
| (this) | SynGR code setting: OOM on 80 GB fixed in the wrapper (SYNGR_SPLIT=4, gradient-equal), split_test.py; Games code resubmitted (27205744, driver 27205745) |
| (this) | SynGR early-stopping resume test 27199482 passed (§26.2): all resume state covered except the fp16 scaler (GPU gate) |
| (this) | §26.3 T3 latency Games: H200 comparison MD-MFD vs MQL4GRec complete |
| (this) | T3: standalone A100 jobs cancelled (user: H200 table = main); SynGR latency = one job with MD-MFD + MQL4GRec (r23_job REPEATS=auto, OUT26=r26_syngr), code drivers replaced (27207977–79) |
| (this) | SynGR batched masking (fast_mask.py, bitwise-identical training; GPU was 17–27% busy), sbatch/syngr/syngr_inplace.sh (switch a running job to new wrapper code without giving up its GPU), syngr_pack REPLACES=<job> (take over an older job) |
| (this) | SynGR look-ahead tokenisation (prefetch.py, identical results): GPU 95–99% busy, ~9 min per Games epoch; watcher SPEED from train_s |
| (this) | §25.7 chain under F at lr 5e-4 final; MD-MFD timed directly on Arts (same cost as P1a) |
| (this) | §26.3 SynGR joint latency Arts (A100, official trie constraint); like-for-like rerun with SynGRfast (27345630), syngr_next.sbatch + watcher use SynGRfast, code drivers replaced (27345632 / 33) |
| (this) | §26.2 first SynGR accuracy (seed 42, own rule): Arts both settings, Instruments paper setting |
| (this) | §26.5 round 26b Step 1: SynGR pre-training / setup claims checked against its code (no runs) |
| (this) | §26.6 round 26b Step 2: SynGR variant runs (syngr_var.sbatch, syngr_var_stage.sbatch, tools/syngr_var.py); alpha 0 queued, transformers 4.45 blocked |
| (this) | SynGR wrapper: training_step call works with transformers 4.45 (user OK); 4.45.0 run 27420952 queued |
| (this) | §26.6 job set named "Round 26: SynGR ablation" (user) |
| (this) | Round 27: musicrec_tok.py, models/musicrec_tok.py, sbatch/r27/, tools/r27_report.py, run_baseline.sh B=musicrec; one watcher for rounds 26 + 27 |
| (this) | §27 tokenizer table (3 datasets), watcher rechecks before EMPTY |
| (this) | §26.3 SynGR like-for-like latency on Arts (27345630), list equality check |
| (this) | §26.6 SynGR ablation on Arts + Games: syngr_var.py / syngr_var_stage.sbatch take VAR_D, VAR_OWN |
| (this) | SynGR snapshot sweep trimmed (syngr_report.py SNAP_START / SNAP_STEP), EVAL_NICE in syngr_stage / syngr_var_stage / cema_stage |
| (this) | PAPER_REPORT §7.5 FP32 / FP16 latency (from MFD §26.3) |
| (this) | PAPER_REPORT §5.2: lr 5e-4 ablation rows from MFD §25.7 |
