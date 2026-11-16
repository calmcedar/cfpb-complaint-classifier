# Decision log

Every significant choice: context → options → data/experiment → decision → who decided → caveats.
"Who decided": **owner** = project owner decided after the agent proposed options; **agent, not approved** = the agent decided
without explicit approval and the decision is under review.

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
- **Caveats.** A random split is optimistic compared with a time-based one (same companies/templates on both sides). Option (b) was not run, so the size of the optimism is **unknown**.

## D5 — Primary metric
- **Decision.** macro-F1 (primary), weighted-F1 and per-class report alongside. Imbalance ≈ 15× (`notebooks/01_eda.ipynb` §3).
- **Who.** Owner (task brief).

## D6 — Training subsample for the transformer: 60,000 rows
- **Context.** Fine-tuning on the full 290,908 rows is slow on a single RTX 3060.
- **Decision.** Stratified subsample of train, saved as `data/processed/train_subsample_ids.csv`.
- **Who.** **Agent proposal; not explicitly approved** (the size was part of a question that was answered with "Yes, phase 3"). To be confirmed before phase 4.
- **Caveats.** No experiment shows how much accuracy is lost versus the full train set.

## D7 — TF-IDF baseline configuration
- **Decision.** Word 1–2-grams, 300k features, `sublinear_tf`, `class_weight='balanced'`, C chosen on val from {0.5, 2, 8} → C=8.
- **Who.** **Agent, not approved.**
- **Caveats.** The best C is at the edge of the grid, so the baseline may be under-tuned; the TF-IDF vs embeddings vs transformer comparison could be affected. Open: extend the grid.

## D8 — Embedding model for the embedding baseline: `bge-small-en-v1.5` (**under review**)
- **Context.** Candidates: `BAAI/bge-small-en-v1.5` (512 tokens) and `sentence-transformers/all-MiniLM-L6-v2` (256 tokens).
- **Data.** `notebooks/02_embedding_model_selection.ipynb` (10 seeds + paired bootstrap, train/val only):
  bge-small@512 macro-F1 0.735 vs MiniLM@512 0.709 vs MiniLM@256 0.705 (mini-samples of 6,000 train texts).
  bge vs MiniLM@512: +2.6 pp, 10/10 seeds, CIs exclude zero. MiniLM@512 vs @256: +0.4 pp, **within noise**.
- **Decision.** The agent ran the full embedding baseline (`src/train_embeddings.py`, val macro-F1 0.759) with bge-small **before** the notebook existed and without approval.
- **Who.** **Agent, without approval — under review.** The owner decides after reading notebook 02.
- **Caveats.** Mini-sample evidence only; the ranking at full scale is not verified; frozen embeddings + LR stay below TF-IDF (0.815), so the choice does not affect the best model.

## D9 — Test split protection
- **Decision.** `load_split("test")` raises `PermissionError` unless `allow_test=True`; only `src/evaluate.py` (final evaluation, run once) may pass it.
  `tests/test_test_guard.py` checks both the guard and (statically) that no other script opens the test split.
- **Who.** Owner (rules 6), implemented by the agent.
- **Caveats.** A guard in code, not a technical lock: a script could still read `data/processed/test_ids.csv` directly (the static test catches the file name in `src/`, not in notebooks).
  Before this guard existed, "test untouched" held only by reading the code; verified: no script, notebook or MLflow run used the test split.

## D10 — Environment and tooling
- **Decision.** Windows 11 + RTX 3060: PyTorch CUDA 12.6 build (not MPS as in the original brief); MLflow with a local SQLite backend (`mlflow.db`) and artifacts in `mlruns/`.
- **Who.** Hardware/OS: owner (stated in chat). MLflow SQLite backend: **agent, not approved** (minor; the file-store backend was not compared).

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
  **Selection of candidates for tuning: pending the owner's decision** (the agent proposed four combinations in the notebook).
- **Caveats.** One seed per cell; defaults are not tuned (the ranking of tuned models may differ); trees saw only dense 256–384-dim features.

## D13 — Notebook numbering
- Notebooks are numbered in order of work: 01 EDA, 02 embedding pilot, 03 classifier grid; 04 error analysis and 05 hyper-parameter tuning come next. A separate "baseline comparison" notebook is dropped: it is covered by two cells of 03.
- **Who.** Owner (agreed after the agent proposed it).
