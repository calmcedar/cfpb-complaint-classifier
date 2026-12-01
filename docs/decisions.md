# Decision log

Every significant choice: context → options → data/experiment → decision → who decided → caveats.
"Who decided": **owner** = project owner decided after the agent proposed options; **proposed by the agent, accepted by the
owner** = the agent proposed the detail and the owner accepted it at the review dated in the entry (not necessarily when it was
first applied).

---

## D1 — Target definition: map the pre-2017 product labels onto the new taxonomy
- **Context.** The `Product` column has 18 distinct values in the narrative subset.
- **Options.** (a) use raw labels; (b) keep only post-2017-04-23 complaints; (c) map old labels onto the new 9-class taxonomy.
- **Data.** `notebooks/01_eda.ipynb` §2: old-only labels end 2017-04-20…22, new labels start 2017-04-24 — a hard switch, not a gradual change.
  Option (b) would drop 42.8 % of the complaints (164,076 of 383,564 were filed before 2017-04-23); (a) lets the model learn the filing date.
- **Decision.** (c). *Consumer Loan* is split by `sub_product` (vehicle → *Vehicle loan or lease*; installment/title/personal line/pawn → *Payday loan, title loan, or personal loan*).
  Implemented in `sql/prepare_target.sql`.
- **Who.** Owner (accepted the agent's proposal).
- **Caveats.** The mapping is the agent's own and was **not** validated against an official CFPB table.
  *Bank account or service → Checking or savings account* (incl. CDs and check cashing) is an assumption. Option (b) was not evaluated experimentally.

## D2 — Rare classes
- **Data.** *Other financial service*: 292 rows (no counterpart in the new taxonomy); *Virtual currency*: 16 rows.
- **Decision.** Drop *Other financial service*; merge *Virtual currency* (and *Money transfers*) into *Money transfer, virtual currency, or money service*.
- **Who.** Owner (accepted the agent's proposal). **Caveats.** None of these alternatives was tested.

## D3 — Deduplication before the split
- **Data.** After lower-casing and whitespace normalization, 19,450 of 383,564 rows (5.1 %) are redundant copies; one text appears up to 978 times;
  187 distinct texts have conflicting labels after mapping (`notebooks/01_eda.ipynb` §5, `src/prepare_data.py`).
- **Decision.** Keep the earliest complaint per normalized text; drop all copies of texts with conflicting labels. Final dataset: 363,636 rows.
- **Who.** Owner (accepted the agent's proposal).
- **Caveats.** Only exact duplicates after normalization; near-duplicates are not handled and may still inflate scores slightly.
  How much dedup changes the metrics was **not** measured.

## D4 — Split strategy
- **Options.** (a) random stratified 80/10/10; (b) time-based (train up to 2018, test 2018–2019).
- **Decision.** (a), seed 42; train 290,908 / val 36,364 / test 36,364; IDs saved in `data/processed/*_ids.csv` and reused by all models.
- **Who.** Owner (accepted the agent's proposal).
- **Caveats.** A random split is optimistic compared with a time-based one (same companies/templates on both sides). Option (b) was not run, so the size of the optimism is **unknown**. Measured later for TF-IDF + LinearSVC only (D23).

## D5 — Primary metric
- **Decision.** macro-F1 (primary), weighted-F1 and per-class report alongside. Imbalance ≈ 15× (`notebooks/01_eda.ipynb` §3).
- **Who.** Owner (task brief).

## D6 — Training subsample for the transformer: 60,000 rows (**closed: full train used, see D18**)
- **Context.** Fine-tuning on the full 290,908 rows is slow on a single RTX 3060.
- **Decision.** Stratified subsample of train, saved as `data/processed/train_subsample_ids.csv`.
- **Who.** Agent proposed the size. **Owner decided (2026-11-18): postpone until phase 4.** The size will be chosen after measuring fine-tuning speed and a learning curve on TF-IDF + LinearSVC (30k / 60k / 120k / full train). So far no model has used the subsample: stages 1, tuning and the saved models all use the full train split (290,908 rows).
- **Closed (owner, phase 4).** After the speed benchmark the owner chose the full train split; the subsample was never used. No learning-curve experiment was run, so the accuracy lost by subsampling stays unmeasured.

## D7 — TF-IDF baseline configuration
- **Decision.** Word 1–2-grams, 300k features, `sublinear_tf`, `class_weight='balanced'`, C chosen on val from {0.5, 2, 8} → C=8.
- **Who.** Agent proposed it. **Owner decided (2026-11-18): closed, superseded by D14.**
- **Outcome.** Tuning (D14) confirmed the suspicion: the best LogReg `C` is ≈ 14, above the old grid; the gain over the baseline is small (0.815 → 0.8191 val macro-F1).

## D8 — Embedding model for the embedding baseline: `bge-small-en-v1.5` (accepted)
- **Context.** Candidates: `BAAI/bge-small-en-v1.5` (512 tokens) and `sentence-transformers/all-MiniLM-L6-v2` (256 tokens).
- **Data.** `notebooks/02_embedding_model_selection.ipynb` (10 seeds + paired bootstrap, train/val only):
  bge-small@512 macro-F1 0.735 vs MiniLM@512 0.709 vs MiniLM@256 0.705 (mini-samples of 6,000 train texts).
  bge vs MiniLM@512: +2.6 pp, 10/10 seeds, CIs exclude zero. MiniLM@512 vs @256: +0.4 pp, **within noise**.
- **Decision.** The agent ran the full embedding baseline (`src/train_embeddings.py`, val macro-F1 0.759) with bge-small **before** the notebook existed and without approval.
- **Who.** Agent chose it without approval. **Owner decided (2026-11-18): accept bge-small.**
- **Full-scale check.** In notebook 03 (full train, one run per cell) bge-small@512 beats MiniLM@512 with all four classifiers by +0.9…+1.7 pp (CIs exclude zero); smaller than the pilot's 2.6 pp, same direction.
- **Caveats.** One run per cell; frozen embeddings + LR stay below TF-IDF (0.815), so the choice does not affect the best model.

## D9 — Test split protection
- **Decision.** `load_split("test")` raises `PermissionError` unless `allow_test=True`; only `src/evaluate.py` (final evaluation, run once) may pass it.
  `tests/test_test_guard.py` checks both the guard and (statically) that no other script opens the test split.
- **Who.** Owner (rules 6), implemented by the agent.
- **Caveats.** A guard in code, not a technical lock: a script could still read `data/processed/test_ids.csv` directly (the static test catches the file name in `src/`, not in notebooks).
  Before this guard existed, "test untouched" held only by reading the code; verified: no script, notebook or MLflow run used the test split.

## D10 — Environment and tooling
- **Decision.** Windows 11 + RTX 3060: PyTorch CUDA 12.6 build (not MPS as in the original brief); MLflow with a local SQLite backend (`mlflow.db`) and artifacts in `mlruns/`.
- **Who.** Hardware/OS: owner (stated in chat). MLflow SQLite backend: agent, not approved at the time; **accepted by the owner (2026-11-29)** (minor; the file-store backend was not compared).

## D11 — Where exploratory SQL lives
- **Context.** EDA queries existed twice: `sql/eda.sql` (run by `src/run_sql.py`) and `src/eda_queries.py` (called by notebook 01). Duplication, and the notebook did not show the SQL it relied on.
- **Options.** (A) SQL files in `sql/`, read by the notebook; (B) functions only in `src/`; (C) SQL inline in notebook cells via `con.sql(...)`.
- **Decision.** (C). `sql/eda.sql`, `reports/eda_output.txt`, `src/eda_queries.py`, `src/run_sql.py` removed. `sql/prepare_target.sql` stays (executed by the pipeline, `src/prepare_data.py`).
  Rule 3 ("logic in `src/`") is relaxed for one-off exploratory queries; anything reused by two places (metrics, plots, training data) stays in `src/`.
- **Who.** Owner (chose C after the agent listed A/B/C).
- **Caveats.** If an EDA query later turns out to be needed by a script, it must be moved to `src/` rather than copied.

## D12 — Classifier × feature-set comparison (stage 1, defaults) — [notebook 03](../notebooks/03_classifier_grid.ipynb)
- **Context.** LogReg as the baseline classifier was the agent's default; the owner asked for LR, SVM, RF and gradient boosting to be compared, with feature sets and embedding models as a second axis.
- **Options / design.** Feature sets: TF-IDF, TF-IDF+SVD256, bge-small@512, MiniLM@512, MiniLM@256; classifiers: LogReg, LinearSVC, RandomForest, HistGradientBoosting (+ classic GB on a 30k subsample). Defaults with `class_weight='balanced'`.
- **Data.** 22 cells, validation only. Best: TF-IDF + LinearSVC 0.823, TF-IDF + LogReg 0.806; best embedding combination 0.775; RandomForest overfits most (gap ≈ 0.25). Details and limitations in the notebook.
- **Decision.** Design: owner (feature sets incl. SVD for trees, 30k sample for classic GB, balanced weights, metrics incl. ROC-AUC/log-loss/recall, recall informational only). Per-cell 15-minute time budget that switches a cell to a subsample: agent's, delegated by the owner; in the run no cell exceeded it, all main cells used full train.
  Selection of candidates for tuning (the agent proposed four combinations in the notebook): **closed in D14**, the owner chose TF-IDF + LinearSVC, TF-IDF + LogReg and bge-small@512 + LinearSVC.
- **Caveats.** One seed per cell; defaults are not tuned (the ranking of tuned models may differ); trees saw only dense 256–384-dim features.

## D13 — Notebook numbering
- Notebooks are numbered in order of work: 01 EDA, 02 embedding pilot, 03 classifier grid. A separate "baseline comparison" notebook is dropped: it is covered by two cells of 03.
- **Revised with D14:** 04 = hyper-parameter tuning (Optuna), 05 = error analysis (was the other way round). The original numbering was agreed by the owner; the swap follows the owner's change of plan (D14) and was **confirmed by the owner (2026-11-29)**.
- **Who.** Owner (original numbering, agreed after the agent proposed it); agent (the 04/05 swap, confirmed by the owner on 2026-11-29).

## D14 — Hyper-parameter tuning with Optuna — [notebook 04](../notebooks/04_hyperparameter_tuning.ipynb)
- **Context.** After stage 1 (D12) the owner asked for the best candidates to be tuned. The agent first proposed a manual-sweep stage (5 combinations, 3 values per parameter) before Optuna; the owner reshaped the plan in conversation.
- **Options discussed.** (a) manual sweeps first, then Optuna with bounds taken from them; (b) Optuna directly. The owner chose (b), reasoning that Optuna's history and importance plots show the same sensitivity. The owner first proposed 300 trials × 5 combinations; the agent showed that is ≈ 29 h at full train (stage-1 fit times, not measured in Optuna) and the owner reduced it to 25 trials × 3 combinations, then allowed the agent to add trials and parameters for an unattended overnight run.
- **Decision.**
  - *Owner:* the three combinations (the two best by validation macro-F1 and the one with the lowest overfit among the five proposed: TF-IDF + LinearSVC, TF-IDF + LogReg, bge-small@512 + LinearSVC); Optuna without a manual stage; objective = validation macro-F1; include the TF-IDF parameters; **convergence rule**: extend a study when its best trial was found in the last 20 % of the trials.
  - *Proposed by the agent within the owner's permission to add trials and parameters for an unattended run, accepted by the owner (reviewed 2026-12-01):* trial counts (first batch 80 / 80 / 30, extension step 40 / 40 / 15, cap 160 / 160 / 60); search ranges (LinearSVC `C` 0.03–1 for TF-IDF and 0.1–4 for bge; LogReg `C` 1–32; `loss`; TF-IDF `max_features`, `min_df`, `max_df`, n-gram range, `sublinear_tf`); TPE sampler; two worker processes per TF-IDF study because memory (≈ 18 GB free) is the limit; a 7-hour wall-clock budget; building TF-IDF variants as column selections of one count matrix (tested to equal `TfidfVectorizer`).
- **Caveats.** The best of N trials is picked on validation, so its validation score is optimistically biased (the more trials, the more); the CI in the notebook covers only validation-set sampling. Parallel TPE is not bit-reproducible. Fit times are measured with parallel workers running. The first launch of the run was discarded and restarted from scratch after the agent deleted its log files while it was running; nothing from that launch is used. The best `max_features` of both TF-IDF studies is 500,000, the upper bound of the search range; larger vocabularies were not tried.
- **Outcome (agent's analysis; reviewed by the owner on 2026-11-29).** 119 / 83 / 33 completed trials. Tuned val macro-F1: TF-IDF + LinearSVC 0.8275 (+0.42 pp over default, paired CI [+0.19, +0.64]), TF-IDF + LogReg 0.8191 (+1.29 pp, but the train − val gap doubled to 0.163), bge-small + LinearSVC 0.7748 (within noise). TF-IDF + LinearSVC is the best classical candidate for the final comparison. Details and limitations: notebook 04.
- **Process incident.** The first 80 / 80 / 30 trials triggered no extension. Re-executing the notebook later added two extra trials per study (`optimize()` starts one trial per worker even when the target is reached); one gave a new svm best (trial 82), which triggered the 20 % rule and extended the svm study to 120. This was not intended, but the rule is the owner's and applied as designed; the other two studies kept 2 surplus trials. A guard in `_worker` now prevents re-runs from adding trials; two unfinished trials were marked FAIL.

## D15 — Changes to the project structure, driven by the owner (from the conversation)
Written because the structure changed several times on the owner's feedback and the history should be visible.
- **EDA SQL inline** in the notebook instead of a separate `.sql` file plus a runner script (D11): the owner chose option C so the queries and their results are seen together.
- **Runs inside the notebook.** The agent had first made notebook 03 a read-only report and run the grid from a command line; the owner asked where the runs can be seen, so the fits now happen in notebook cells (this is now also how notebook 04 works).
- **Notebook numbering** without gaps (D13) at the owner's request.
- **README goal.** The agent's wording ("rather than to chase the highest score") was changed at the owner's request: the aim is the best model that holds up, with trade-offs documented and the way models are chosen shown.
- **Permanent rules** (owner decides, decision log, notebook per question, plan before each phase, test only in `src/evaluate.py`, uncertainty on every comparison, no invented numbers) replaced the earlier generic rules.
- **Stage-1 design additions by the owner:** ROC-AUC and log-loss, recall as information only, SVD-reduced TF-IDF for trees, classic GradientBoosting on a 30k sample, full use of the hardware, overfit (train − val gap) as a selection criterion next to the score.
- **Tuning plan** (D14): manual stage dropped, shortlist of three, error analysis moved after tuning.

## D16 — Saving the tuned models — [notebook 04b](../notebooks/04b_reproduce_final_models.ipynb)
- **Context.** After tuning (D14) the owner wanted the three tuned combinations trained with their best parameters and saved, with a way for anyone to rebuild them and check the reported numbers.
- **Decision.**
  - *Owner:* fit on the train split only; one `Pipeline` per combination on the full train set; `.pkl` files stay local (gitignored), parameters and metrics as JSON in git (`models/`); a notebook that rebuilds everything; name `04b`.
  - *Proposed by the agent, accepted by the owner (reviewed 2026-12-01):* `joblib` with compression; the bge-small pipeline stores only the classifier plus the encoder id (`SentenceEncoder` step, weights not pickled); standard `TfidfVectorizer` instead of the count-matrix trick of notebook 04; threshold 0.01 pp for "reproduced"; `best_params.json` exported from `reports/tuning_trials.csv`.
- **Result.** SVC and bge-small reproduce the tuning numbers exactly; LogReg differs by −0.055 pp (probably non-convergence at `max_iter=300` amplifying tiny float differences; not tested), which is within noise but above the stated threshold, so it is reported as not exactly reproduced.
- **Deferred by the owner.** Removing the double encoding of train texts for bge-small (reuse the cached embeddings) was not done, because the text-in pipeline is needed for the service (phase 7). A final optimisation / full-run notebook is planned for the end of the project, together with the repo hygiene list (split `requirements.txt`, LICENSE, CI). **Closed in D23:** no full-run notebook; the requirements split, LICENSE and CI are done.
- **Caveats.** `.pkl` files depend on library versions (recorded in the JSON) and must not be loaded from untrusted sources; the GPU fp16 encoder gives slightly different vectors on CPU. The encoder is referenced by its model id only (no revision pinned), so an update of the published weights could change the bge-small results.

## D17 — Error analysis of the best classical model — [notebook 05](../notebooks/05_error_analysis.ipynb)
- **Context.** Before fine-tuning (phase 4) the owner wanted to see where the best classical model errs.
- **Decision.**
  - *Owner:* analyse only TF-IDF + LinearSVC (the strongest); show a few example complaint texts (the CFPB data is public and masked).
  - *Proposed by the agent, accepted by the owner (reviewed 2026-12-01):* slices (text-length quartiles, `XXXX` masks, before / after 2017-04-23), 95 % bootstrap CIs per class and slice, top words from coefficients, examples taken at random from the three largest error pairs.
- **Result.** About 23 % of errors are Credit reporting ↔ Debt collection (label ambiguity may contribute; not measured); weakest classes *Payday…* (F1 0.615) and *Vehicle loan* (0.768, precision-limited); short texts are hardest (F1 0.755 vs 0.851 for long); the model leans on company / brand names (effect size not measured at that point; partly measured later, D23).
- **Caveats.** One model, one split, validation only; slice comparisons are descriptive and unpaired; no manual relabelling.


## D18 — Fine-tuning DistilBERT — [notebook 06](../notebooks/06_finetuning.ipynb)
- **Context.** Phase 4: does a fine-tuned transformer beat the best classical model (TF-IDF + LinearSVC, val macro-F1 0.8275)?
- **Decision.**
  - *Owner:* model `distilbert-base-uncased` (not DeBERTa-v3-small); measure speed first; full train split (closes D6); `max_length` 512; 3 epochs; run immediately inside a visible new notebook; TF-IDF + LinearSVC is the only classical competitor from now on.
  - *Proposed by the agent, accepted by the owner (in the questionnaire; reviewed 2026-12-01):* AdamW, lr 5e-5, weight decay 0.01, batch 32, 6 % warm-up with linear decay, gradient clipping 1.0, fp16 autocast, class-weighted cross-entropy (same `balanced` rule), seed 42, best epoch by val macro-F1, hypotheses H1-H3, slices and paired bootstrap.
- **Result (val only, one run).** Macro-F1 0.8266 [0.8211, 0.8317] vs 0.8275 for LinearSVC; paired difference −0.09 pp, CI [−0.59, +0.40]: **within noise**. H1 fails, H2 not supported (Payday +1.55 pp, Vehicle −1.62 pp, no per-class CIs), H3 holds. The errors only partly overlap (both wrong 9.4 %).
- **Caveats.** One seed; hyperparameters not tuned (LinearSVC had 119 Optuna trials); 12 % of texts truncated; epoch chosen on val; CUDA out-of-memory warnings appeared in the log, the run finished normally. Training took about 2.7 h on one RTX 3060 versus about 85 s for the LinearSVC fit.

## D19 — LLM zero-shot / few-shot with Claude — [notebook 07](../notebooks/07_llm_zero_few_shot.ipynb)
- **Context.** Phase 5: can a general LLM match the trained classifiers without training, and what does it cost? Budget: 5 USD of API credit.
- **Decision.**
  - *Owner:* provider Claude API (Haiku 5.5 + Sonnet 5.5; Gemini was considered and not chosen); 5,000 stratified val texts; every run visible in a notebook with a cache so a re-run costs nothing; a 200-text pilot first; full Haiku zero and few-shot; Sonnet zero-shot; **Sonnet few-shot skipped** (not expected to add enough to the comparison); cost is reported in the README.
  - *Proposed by the agent, accepted by the owner (reviewed 2026-12-01):* texts cut to 2,000 characters; low effort; JSON-schema answer restricted to the 9 class names; Batch API (−50 %) in chunks of 500; few-shot = one train complaint per class (300–700 characters, seed 42); invalid answers count as errors; hard cap 4.50 USD per run; hypotheses H1–H3.
- **Result (val sample of 5,000, one run each).** Haiku zero 0.793 [0.776, 0.808], Haiku few 0.797 [0.781, 0.813], Sonnet zero 0.823 [0.807, 0.838]; LinearSVC 0.826 and DistilBERT 0.814 on the same texts. Sonnet vs LinearSVC −0.31 pp, CI [−1.7, +1.0]: **within noise**; Haiku is 2.8–3.3 pp below LinearSVC (CI excludes 0); few-shot vs zero-shot for Haiku +0.44 pp, CI [−0.55, +1.35]: within noise. Cost per 1,000 texts: 0.026 / 0.033 / 0.479 USD (2.58 USD spent in total per the Anthropic console; the cache-based sum was 2.69 USD, so the per-1,000 costs above are about 4 % high).
- **Caveats.** One sample, one run per setting, default sampling; truncation, effort and prompts were not tuned; few-shot tested on Haiku only; prices from a table cached 2026-11-03, not re-checked in the console; no per-class CIs. The LLMs saw only the first 2,000 characters of a complaint while LinearSVC used the whole text; the effect of this difference was not measured.

## D20 — Final evaluation on the test split (design fixed BEFORE the run) — [notebook 08](../notebooks/08_final_evaluation.ipynb), `src/evaluate.py`
- **Context.** Phase 6: quality of the selected models on the unseen test split (36,364 texts), the val → test gap, and a comparison with the best LLM.
- **Decision (owner).**
  - Final models: **TF-IDF + LinearSVC** (primary, the model of the future service) and **DistilBERT** next to it. Both are the saved models trained on train only (no refit on train + val); both are scored on the **whole** test split.
  - LLM: **Claude Sonnet 5.5 zero-shot** on a stratified test subsample of **3,000** texts (seed 42; ids in `data/processed/llm_test_sample_ids.csv`). Haiku 5.5 few-shot on the same texts only if budget remains, and only with the owner's separate approval.
- **Proposed by the agent, accepted by the owner (reviewed 2026-12-01).** Metrics: macro-F1 (primary), weighted-F1, accuracy, per-class precision/recall/F1, all with 95 % percentile bootstrap CIs (1,000 resamples, seed 42). Comparisons: DistilBERT vs LinearSVC on the whole test; Sonnet vs each trained model on the 3,000 shared texts; each with a paired bootstrap of the macro-F1 difference and an exact McNemar test (two-sided, on the texts where exactly one model is right). A difference whose CI contains 0 is called "within noise". Val → test gap = test macro-F1 minus the val macro-F1 reported earlier (different texts, so indicative only).
- **Procedure.** `src/evaluate.py` is the only file that opens test. Stage 1 (trained models, free) refuses to run a second time (`reports/final_lock.json`) and saves the predictions first. Stage 2 (Claude, paid) is capped at 1.9 USD per run and resumable from the cache; a resume is not a new evaluation. If stage 1 fails midway, the agent stops and reports to the owner instead of restarting blindly. No error analysis on test and no model change after the numbers are seen.
- **Caveats (known before the run).** The LLM comparison rests on 3,000 texts, so its CIs are wider and McNemar has less power than on the whole test; models were chosen on val, so val is optimistic and the test numbers are the honest ones; a single seed and single fine-tuning run; the cost of Sonnet per text is an estimate from val. Added at the review of 2026-12-01 (after the run): no correction for multiple comparisons was fixed in advance, although several comparisons are made.
- **Addition (owner, after the first LLM result).** Haiku 5.5 few-shot was also run on the same 3,000 test texts (0.10 USD).
- **Result (test, one run each; the design above was not changed).** LinearSVC 0.821 [0.815, 0.827], DistilBERT 0.828 [0.823, 0.833] on the whole test; DistilBERT − LinearSVC +0.71 pp, CI [+0.25, +1.23] (better by the macro-F1 rule), McNemar p = 0.117. On the 3,000 shared texts: Sonnet zero-shot 0.8155 [0.794, 0.835] (within noise of both trained models on macro-F1), Haiku few-shot 0.7987 [0.778, 0.819] (below DistilBERT, −2.3 pp, CI [−4.1, −0.4]). Spend on test: 1.545 USD (Sonnet 1.445, Haiku 0.100). LinearSVC stays the primary model of the service.


## D21 — withdrawn
- The entry was withdrawn; the number is not reused.

## D22 — Service: FastAPI, Docker and the serving trade-offs — [notebook 09](../notebooks/09_service_latency.ipynb)
- **Context.** Phase 7: the selected model (D20) as an HTTP service in a CPU Docker image, with the trade-offs against the fine-tuned model.
- **Decision.**
  - *Owner:* only TF-IDF + LinearSVC is served (no switch to DistilBERT); `/predict` returns the label and the top-3 classes with raw margins (no calibration); the model file is copied into the image from the local folder (not committed to git, 37.5 MB); Docker Desktop is installed first so that the image is built and checked; the idea of ~100 synthetic complaints was reduced to 18 examples for demos and tests only.
  - *Proposed by the agent, accepted by the owner (reviewed 2026-12-01):* endpoints `POST /predict` and `GET /health`; request validation (1 to 20,000 characters, blank text rejected); the text is never logged; margins are called "margin", not "score" or "probability"; a separate `requirements-serve.txt` with scikit-learn pinned to the version of the saved model (1.9.1); `python:3.11-slim`, non-root user, health check; latency measured on 300 val texts at batch size 1, in-process.
- **Result (one machine, batch size 1).** LinearSVC ≈ 0.5 ms median and ≈ 0.9 ms p95 per call (≈ 1.9 / 2.4 ms through `POST /predict` in-process); DistilBERT on the CPU ≈ 27 / 71 ms (≈ 50× slower at the median); disk 36 MB against 256 MB; memory growth ≈ 220 against ≈ 320 MB (about 1.5×, not "several times").
- **Docker check (Windows, Docker Desktop with WSL 2, engine 29.9.3).** The image builds, is about 700 MB and runs as the non-root user `app`; the container becomes `healthy`; `GET /health` and `POST /predict` answer over HTTP with the same top-3 margins as the in-process test; blank or missing text gives 422; the log holds no complaint text. Median per request over localhost ≈ 2.2 ms; p95 and p99 are noisy on a shared desktop (p95 from ≈ 2.5 to ≈ 15 ms over five runs).
- **Caveats.** The Docker image was not built or run on Linux or in CI (since D23 the tests run on Ubuntu in CI); not pushed to a registry; the image of a DistilBERT service was not built, so there is no image-size comparison; no load or remote-network test; no authentication or rate limiting; the length limit is a service setting; the margins are uncalibrated; the pickle depends on the scikit-learn version.

## D23 — Leakage check by company and time, and the finalisation of the repository — [notebook 10](../notebooks/10_leakage_check.ipynb)
- **Context.** The split is random after removing duplicate texts (D3). Two leaks were not excluded: the company (the same company on both sides) and time (a deployed model scores later complaints).
- **Decision.**
  - *Owner:* check it for TF-IDF + LinearSVC only (DistilBERT would need hours per hold-out); a short README on top with the details moved to `docs/results.md`; MIT license without a personal name in the copyright line ("cfpb-complaint-classifier authors"); no separate "full-run" notebook or code optimisation, a clear order of commands in the README instead.
  - *Proposed by the agent, accepted by the owner (reviewed 2026-12-01):* pool = train + val (test not opened); about 10 % hold-outs; 3 seeds for the random and the grouped scheme, one run for the time-ordered one; a company-name-only model as a shortcut probe; non-paired comparison read against the CIs; the CI workflow, `requirements.txt` as a list of the main dependencies (the full freeze in `requirements-lock.txt`).
- **Result.** Random hold-outs: macro-F1 0.820–0.822 (as on val and test). Whole companies held out: 0.70–0.73 (≈ −10 pp, but the hold-outs differ strongly in size and class mix, so it is not a clean estimate). Latest 10 %: 0.792 (≈ −2.9 pp). The company name alone reaches 0.711 on a random hold-out and 0.251 on unseen companies.
- **Consequence.** The test result (0.821) is fair for complaints about the same companies from the same period; for new companies or later complaints it is lower. The claim of an evaluation without leakage is limited to duplicate texts (D3). The README says so.
- **Caveats.** One model; DistilBERT and the LLMs were not tested on these hold-outs; other metadata not tested as shortcuts; no class-stratified grouped split; the time effect cannot be separated from the class-mix change and the 2017 label mapping; the hold-outs are not paired. Both company-name-only fits ended with a Liblinear `ConvergenceWarning`, so their values (0.711 and 0.251) are approximate.
