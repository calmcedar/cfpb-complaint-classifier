# Routing consumer complaints by financial product (CFPB)

Multi-class text classification of customer complaints from the CFPB Consumer Complaint Database.
Business framing: **automatically route an incoming complaint to the right product team**
(Credit card, Mortgage, Debt collection, ...) from the complaint text alone.

The goal of this repository is to show *how* a model is built end to end: a reproducible pipeline, leak-free evaluation,
and model selection driven by evidence. Candidates (classical ML, fine-tuned transformers, LLMs) are compared on several
metrics at once — macro-F1, ROC-AUC, rare-class recall, overfit gap, cost — with uncertainty estimates; the best
candidates are then tuned. The aim is the best model that holds up on unseen data, with every trade-off documented.

> Design decisions, with evidence and who made them: [`docs/decisions.md`](docs/decisions.md). Investigations are in `notebooks/`.
>
> **Status: work in progress.** Sections marked ⏳ are not finished yet; nothing in this README is filled in with
> numbers that were not actually measured.

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Data → DuckDB, SQL EDA | ✅ |
| 2 | Target mapping, deduplication, fixed split | ✅ |
| 3a | Baselines: TF-IDF + LR, sentence embeddings + LR, MLflow tracking | ✅ (embedding model bge-small accepted, D8) |
| 3b | Classifier × feature-set comparison (LR, LinearSVC, RF, HistGB on TF-IDF, TF-IDF+SVD, three embeddings) | ✅ run; three combinations shortlisted for tuning (D14) |
| 3c | Hyper-parameter tuning (Optuna) of the three shortlisted combinations, [notebook 04](notebooks/04_hyperparameter_tuning.ipynb) | ✅ |
| 3c+ | Tuned models rebuilt and saved as pipelines, [notebook 04b](notebooks/04b_reproduce_final_models.ipynb) | ✅ |
| 3d | Error analysis of the best classical model, [notebook 05](notebooks/05_error_analysis.ipynb) | ✅ |
| 4 | Fine-tuning DistilBERT, [notebook 06](notebooks/06_finetuning.ipynb) | ✅ |
| 5 | LLM zero/few-shot (Claude Haiku + Sonnet), [notebook 07](notebooks/07_llm_zero_few_shot.ipynb) | ✅ |
| 6 | Final evaluation on the test split (once), bootstrap CIs, McNemar, [notebook 08](notebooks/08_final_evaluation.ipynb) | ✅ |
| 7 | FastAPI service + Docker, trade-offs [notebook 09](notebooks/09_service_latency.ipynb) | ✅ (image built and checked on Windows with Docker Desktop) |

## Data

- Source: Kaggle [`selener/consumer-complaint-database`](https://www.kaggle.com/datasets/selener/consumer-complaint-database)
  (CFPB, 2011 – May 2019; 1,282,355 complaints, 18 columns). License: U.S. Government Works.
- Only ~30 % of complaints have a consumer narrative (383,564 rows); the task uses only those.
- Raw data and the DuckDB file are **not** committed (see `.gitignore`).

### Finding 1 — the product taxonomy changed on 2017-04-23

Old labels (e.g. *Credit card*, *Prepaid card*, *Consumer Loan*) stop on 2017-04-20…22 and new labels
(e.g. *Credit card or prepaid card*, *Vehicle loan or lease*) start on 2017-04-24. Training on raw labels would
let a model learn *when* a complaint was filed instead of *what it is about*.

![taxonomy switch](reports/figures/taxonomy_switch.png)

All labels are mapped onto the new taxonomy (9 classes, `sql/prepare_target.sql`). *Consumer Loan* is split by
`sub_product`; *Other financial service* (292 rows) is dropped. The mapping is my own judgement and has not been validated against an official CFPB mapping table; the
*Bank account or service → Checking or savings account* step in particular is an assumption.

### Finding 2 — class imbalance and text length

![class balance](reports/figures/class_balance.png)
![text length](reports/figures/text_length.png)

Imbalance (largest / smallest class) is about 15×, so **macro-F1 is the primary metric**; weighted-F1 and per-class reports are
reported alongside.

### Finding 3 — duplicate texts (leakage)

About 5 % of rows are redundant copies of the same text (one text appears hundreds of times), and 187 distinct texts carry
conflicting labels after mapping. Texts are normalized (lower-case, collapsed whitespace) and deduplicated **before** splitting;
conflicting texts are dropped entirely. Final dataset: **363,636** complaints. Near-duplicates (similar but not identical
texts) are not handled.

## Split

Random stratified 80/10/10 split, seed 42 — train 290,908 / val 36,364 / test 36,364. The same split (saved as ID
files in `data/processed/`) is used for every model. Hyper-parameters are tuned on val only; the test set is untouched until the final evaluation.
A random split is optimistic compared with a time-based one (same companies and templates appear on both sides); this is a known limitation.

## Results so far (validation set only)

| Model | macro-F1 | weighted-F1 | Notes |
|---|---|---|---|
| TF-IDF (1–2-grams, 300k) + LogisticRegression, `class_weight=balanced`, C=8 | 0.815 | 0.859 | best C is at the edge of the grid {0.5, 2, 8} |
| bge-small-en-v1.5 embeddings (max 512 tokens, frozen) + LogisticRegression, `class_weight=balanced`, C=1 | 0.759 | 0.812 | C barely matters (0.758–0.759) |

Weakest classes for TF-IDF: *Payday loan, title loan, or personal loan* (F1 0.59) and *Vehicle loan or lease* (F1 0.75).
Frozen embeddings + a linear classifier are **worse** than TF-IDF here (macro-F1 0.759 vs 0.815): the 384-dimensional
sentence vectors lose the product-specific vocabulary that bag-of-words keeps. Their weakest classes are *Payday loan, title loan,
or personal loan* (F1 0.48, precision 0.37) and *Vehicle loan or lease* (F1 0.68). This sets the bar for fine-tuning in phase 4.
Test-set numbers will be reported only in the final evaluation phase ⏳.

### Choosing the embedding model (pilot, [notebook 02](notebooks/02_embedding_model_selection.ipynb))

Three configurations compared on mini-samples (6,000 train / 3,000 val texts, train and val only), **10 sampling seeds** and a paired bootstrap
(numbers from `reports/embedding_pilot_results.csv` and `reports/embedding_pilot_paired_differences.csv`):

| Configuration | macro-F1 (mean ± std over seeds) | texts truncated | speed |
|---|---|---|---|
| bge-small-en-v1.5, 512 tokens | 0.735 ± 0.006 | 11.7 % | 856 texts/s |
| all-MiniLM-L6-v2, 512 tokens | 0.709 ± 0.008 | 11.7 % | 1,491 texts/s |
| all-MiniLM-L6-v2, 256 tokens (default) | 0.705 ± 0.010 | 34.3 % | 2,124 texts/s |

- bge-small beats MiniLM@512 by +2.6 pp macro-F1 (better in 10/10 seeds; both the seed interval and the paired bootstrap exclude zero).
- MiniLM@512 vs @256: +0.4 pp, **within noise**.
- At full training size (notebook 03) bge-small@512 still beats MiniLM@512 with every classifier, by +0.9…+1.7 pp. The full-data embedding baseline above was run with `bge-small` **before** this
  analysis existed; the choice was later reviewed and accepted by the owner (D8).

![embedding pilot](reports/figures/embedding_pilot_seeds.png)

### Classifier × feature-set comparison ([notebook 03](notebooks/03_classifier_grid.ipynb))

5 feature sets (TF-IDF, TF-IDF+SVD256, bge-small@512, MiniLM@512, MiniLM@256) × 4 classifiers (LogReg, LinearSVC, RandomForest, HistGradientBoosting) with
default-like settings and `class_weight='balanced'`; classic GradientBoosting on a 30k subsample as a reference. Validation only, one run per cell,
95 % bootstrap CIs. Full table: `reports/classifier_grid.csv`; per-class recall/AUC: `reports/classifier_grid_per_class.csv`.

| Combination | val macro-F1 (95 % CI) | train − val gap | macro ROC-AUC | fit, s |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.823 [0.818, 0.828] | 0.154 | 0.974 | 44 |
| TF-IDF + LogReg | 0.806 [0.801, 0.811] | 0.074 | 0.977 | 108 |
| bge-small@512 + LinearSVC | 0.775 [0.769, 0.780] | 0.001 | 0.966 | 119 |
| bge-small@512 + HistGB | 0.762 [0.757, 0.768] | 0.062 | 0.969 | 59 |
| bge-small@512 + RandomForest | 0.749 [0.743, 0.755] | 0.245 | 0.958 | 27 |

![classifier grid](reports/figures/grid_f1_heatmap.png)

TF-IDF beats frozen embeddings; RandomForest overfits most; the hardest class everywhere is *Payday loan, title loan, or personal loan*. See the notebook for overfit, cost, pairwise-difference and rare-class figures and for limitations.

### Hyper-parameter tuning ([notebook 04](notebooks/04_hyperparameter_tuning.ipynb))

Optuna (TPE) on validation macro-F1; 119 / 83 / 33 trials; trial 0 = the stage-1 default. Numbers from `reports/tuning_default_vs_best.csv`.

| Combination | default | tuned | gain (paired 95 % CI) | train − val gap |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.8234 | 0.8275 | +0.42 pp [+0.19, +0.64] | 0.154 → 0.127 |
| TF-IDF + LogReg | 0.8062 | 0.8191 | +1.29 pp [+0.93, +1.64] | 0.077 → 0.163 |
| bge-small@512 + LinearSVC | 0.7745 | 0.7748 | within noise | 0.001 → 0.001 |

Tuning moves the score by at most ~1.3 pp, much less than the ~5 pp gap between TF-IDF and frozen embeddings. The best trial is a maximum over
many noisy validation scores, so these values are optimistic; the unbiased estimate comes only from the test split. Several LogReg trials did not converge within
`max_iter` (not investigated further). Limitations and parameter effects: the notebook.

![tuning history](reports/figures/tuning_history.png)

### Saved models ([notebook 04b](notebooks/04b_reproduce_final_models.ipynb), D16)

The three tuned combinations are refit on the full train split and saved as scikit-learn pipelines (`models/*.pkl`, local only; parameters and metrics in `models/*.json`).
Numbers from `reports/saved_models.csv`:

| Model | rebuilt val macro-F1 | notebook 04 | train − val gap |
|---|---|---|---|
| TF-IDF + LinearSVC | 0.8275 | 0.8275 (exact) | 0.127 |
| TF-IDF + LogReg | 0.8186 | 0.8191 (−0.055 pp, within noise, not exact) | 0.151 |
| bge-small@512 + LinearSVC | 0.7748 | 0.7748 (exact) | 0.001 |

### Error analysis ([notebook 05](notebooks/05_error_analysis.ipynb), D17)

Tuned TF-IDF + LinearSVC on val (4,824 errors out of 36,364). Tables: `reports/error_*.csv`.

- About **23 %** of the errors are Credit reporting ↔ Debt collection; these products share vocabulary and some labels are genuinely ambiguous (not measured).
- Weakest classes: *Payday loan, title loan, or personal loan* (F1 0.615 [0.589, 0.641]) and *Vehicle loan or lease* (0.768, precision 0.71). Strongest: Mortgage 0.938.
- Short complaints (≤ 76 words) are hardest: macro-F1 0.755 vs 0.851 for the longer half.
- The highest-weight words are largely company names; with a random split this is partly a shortcut whose size is unknown.

![per-class F1](reports/figures/error_f1_per_class.png)
![confusion matrix](reports/figures/error_confusion.png)

### Fine-tuning DistilBERT ([notebook 06](notebooks/06_finetuning.ipynb), D18)

Full train split, `max_length` 512, 3 epochs, one run (seed 42), val only. Tables: `reports/finetune_*.csv`.

| Model | val macro-F1 [95 % CI] | accuracy |
|---|---|---|
| DistilBERT (epoch 3) | 0.8266 [0.8211, 0.8317] | 0.865 |
| TF-IDF + LinearSVC | 0.8275 [0.8219, 0.8327] | 0.867 |

- Paired difference −0.09 pp, CI [−0.59, +0.40]: **within noise**. The fine-tuned transformer does not beat the tuned linear model here, at ≈ 2.7 h of GPU training against ≈ 85 s.
- Per class the picture is mixed (Payday +1.55 pp, Vehicle loan −1.62 pp; no per-class CIs). Short complaints stay hardest for both (0.752 vs 0.755).
- The two models err differently (only DistilBERT right 3.9 %, only LinearSVC right 4.1 %); an ensemble was not tested.
- Limits: one seed, untuned hyperparameters, 12 % of texts truncated.

![training curves](reports/figures/finetune_curves.png)

### LLM zero/few-shot with Claude ([notebook 07](notebooks/07_llm_zero_few_shot.ipynb), D19)

5,000 stratified val texts, one run per setting, Batch API, answers constrained to the 9 class names; the same texts are scored by the trained models. Tables: `reports/llm_*.csv`.

| Model | val macro-F1 [95 % CI] | vs LinearSVC (paired) | cost per 1,000 texts |
|---|---|---|---|
| Claude Haiku 5.5, zero-shot | 0.793 [0.776, 0.808] | −3.3 pp, CI [−4.7, −1.9] (worse) | 0.026 USD |
| Claude Haiku 5.5, few-shot (1 example per class) | 0.797 [0.781, 0.813] | −2.8 pp, CI [−4.2, −1.6] (worse) | 0.033 USD |
| Claude Sonnet 5.5, zero-shot | 0.823 [0.807, 0.838] | −0.3 pp, CI [−1.7, +1.0] (within noise) | 0.479 USD |
| TF-IDF + LinearSVC (same texts) | 0.826 | | no per-call cost |
| DistilBERT (same texts) | 0.814 | | no per-call cost |

- A large LLM with no training examples **matches** the classifier trained on 290k complaints (within noise) but does not beat it. One example per class does not help Haiku (+0.4 pp, within noise); the model size does (+3 pp).
- All LLM runs struggle most with Credit reporting ↔ Debt collection (27–32 % of their errors against 25 % for LinearSVC); *Payday…* stays the weakest class.
- **Trade-off.** At equal quality, Sonnet would cost about 17 USD to score the 36k val texts, while LinearSVC fits in about 85 s on a CPU and scores them at no per-call cost. For this task, with labelled data available, a per-request fee is not justified. An LLM is the better choice when there are no labels, the class list changes often or an explanation is needed; that was not tested here.
- Limits: one sample and one run per setting, texts cut to 2,000 characters, prompts not tuned, few-shot not run for Sonnet (skipped by decision), prices from a table cached 2026-11-03 and not re-checked, hardware cost of the local models not measured in money.

- Reproducibility: `data/processed/llm_cache/` holds the saved model answers (no complaint texts, no keys), so notebook 07 re-runs without an API key and at no cost; new runs need `ANTHROPIC_API_KEY` in `.env`.

![per-class F1](reports/figures/llm_per_class.png)

### Final evaluation on the test split ([notebook 08](notebooks/08_final_evaluation.ipynb), D20)

The design was fixed in D20 before the run. The test split was opened once, in `src/evaluate.py` (a lock file prevents a second run); the notebook only reads the saved predictions. Tables: `reports/final_*.csv`.

| Model | test macro-F1 [95 % CI] | weighted-F1 | accuracy | texts |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.821 [0.815, 0.827] | 0.864 | 0.864 | whole test, 36,364 |
| DistilBERT | 0.828 [0.823, 0.833] | 0.868 | 0.867 | whole test, 36,364 |
| Claude Sonnet 5.5 zero-shot | 0.8155 [0.794, 0.835] | 0.846 | 0.847 | 3,000-text subsample |
| Claude Haiku 5.5 few-shot | 0.7987 [0.778, 0.819] | 0.833 | 0.834 | 3,000-text subsample |
| (same 3,000 texts) LinearSVC / DistilBERT | 0.8046 / 0.8221 | 0.858 / 0.862 | 0.858 / 0.861 | |

- **DistilBERT vs LinearSVC (whole test):** macro-F1 +0.71 pp, CI [+0.25, +1.23] (DistilBERT better by the D20 rule); exact McNemar on correctness p = 0.117 (no accuracy difference). A small effect from one training run. On val they were within noise.
- **Val → test:** LinearSVC −0.65 pp, DistilBERT +0.14 pp (different texts, indicative only): the selection on val was only slightly optimistic.
- **Sonnet zero-shot vs the trained models** (same 3,000 texts): macro-F1 +1.1 pp vs LinearSVC (CI [−0.7, +3.0]) and −0.65 pp vs DistilBERT (CI [−2.5, +1.4]), both within noise; by correctness it is below DistilBERT (McNemar p = 0.035, about 0.18 after Bonferroni correction). Haiku few-shot is below DistilBERT (−2.3 pp, CI [−4.1, −0.4]) and below LinearSVC by correctness (p < 0.001).
- **Per class:** Sonnet is clearly lower on the two largest classes (Credit reporting 0.843 vs 0.88, Debt collection 0.827 vs 0.86); on the small classes the CIs of the 3,000-text subsample are too wide to conclude anything. *Payday…* stays the weakest class for all models (0.60–0.64).
- **Decision for the service:** LinearSVC stays the primary model (fits in about 85 s on a CPU, needs no GPU); DistilBERT gives a small gain at much higher cost. Sonnet scoring 3,000 texts cost 1.445 USD (about 0.48 USD per 1,000), Haiku few-shot 0.10 USD.
- Limits: one fit per model (no seed variance), LLM rows on a 3,000-text subsample, no refit on train + val, no error analysis on test by design, prices from a table cached 2026-11-03.

![macro-F1 with CI](reports/figures/final_macro_f1.png)
![per-class F1](reports/figures/final_per_class.png)

### Service ([D22](docs/decisions.md), [notebook 09](notebooks/09_service_latency.ipynb))

TF-IDF + LinearSVC behind FastAPI (`src/api.py`): `POST /predict` and `GET /health`, input validated with Pydantic (1 to 20,000 characters, blank text rejected with 422). The text of a complaint is never logged or stored.

```
pip install -r requirements-serve.txt
python src/final_models.py                      # creates models/tfidf_linearsvc.pkl (needs the prepared data; the file is not in git)
uvicorn --app-dir src api:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "A collection agency calls me every day about a debt I do not recognize."}'
```

The answer holds the predicted product and the top-3 classes with **raw LinearSVC margins** (signed distances to the decision boundaries): they rank the classes, they are not probabilities and are not calibrated.
`examples/sample_complaints.json` has 18 **synthetic** complaints (two per class) for demos and tests; they are not real data and not an evaluation set.

Docker (CPU inference, non-root user, only scikit-learn and FastAPI in the image): `docker build -t cfpb-classifier .` then `docker run -p 8000:8000 cfpb-classifier`.
Checked on Windows with Docker Desktop (WSL 2): the image is about 700 MB, the container becomes `healthy`, `GET /health` and `POST /predict` answer over HTTP, blank or missing text gives 422, the log holds no complaint text, and the median time per request over localhost is about 2.2 ms (the tail is noisy on a shared desktop, see notebook 09). Not tested on Linux or in CI, not pushed to a registry.

**Trade-offs, measured on one desktop CPU** (300 validation texts, batch size 1, notebook 09; repeated runs differ by a few percent):

| | TF-IDF + LinearSVC | DistilBERT (CPU, fp32) |
|---|---|---|
| test macro-F1 (whole test, D20) | 0.821 [0.815, 0.827] | 0.828 [0.823, 0.833] |
| median / p95 time per request | ≈ 0.5 / 0.9 ms (≈ 1.9 / 2.4 ms through `POST /predict`, in-process) | ≈ 27 / 71 ms |
| files on disk | 36 MB | 256 MB |
| memory growth after loading | ≈ 220 MB | ≈ 320 MB |
| training | ≈ 85 s on a CPU | ≈ 2.7 h on one GPU |
| image dependencies | scikit-learn | torch + transformers |
| Docker image | ≈ 700 MB (built and run) | not built, not measured |

The fine-tuned model is 0.7 pp better in macro-F1 on test but needs about 50× the time per request, so LinearSVC is the model of the service.
Limits of the service: no authentication, rate limiting, monitoring or batching; one model; the length limit is a service setting, not derived from the data; no load test (one machine, one request at a time, no network).

![latency](reports/figures/service_latency.png)

## Repository layout

```
data/raw/          Kaggle CSV (gitignored)
data/processed/    split ID files (DuckDB file gitignored)
sql/               target-preparation SQL (EDA SQL is inline in the notebooks, D11)
src/               load_data.py, prepare_data.py, train_tfidf.py, embedding_pilot.py, train_embeddings.py, stats.py, features.py, classifier_comparison.py, tuning.py, final_models.py, error_analysis.py, finetune.py, llm_eval.py, evaluate.py, api.py, latency.py, common.py
notebooks/         01_eda.ipynb, 02_embedding_model_selection.ipynb, 03_classifier_grid.ipynb, 04_hyperparameter_tuning.ipynb, 04b_reproduce_final_models.ipynb, 05_error_analysis.ipynb, 06_finetuning.ipynb, 07_llm_zero_few_shot.ipynb, 08_final_evaluation.ipynb, 09_service_latency.ipynb (logic lives in src/ and sql/)
docs/              decisions.md (decision log)
models/            best_params.json, metadata JSON of saved models (the .pkl files are local only)
tests/             pytest: test-split guard, metric parity, TF-IDF equivalence
reports/           metrics tables and figures
```

## How to reproduce (phases 1–3 so far)

Python 3.11. Kaggle API token in `.env` (see `.env.example`).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
# download the data (token from .env exported as KAGGLE_API_TOKEN)
kaggle datasets download -d selener/consumer-complaint-database -p data/raw --unzip
python src/load_data.py        # CSV -> DuckDB
python src/prepare_data.py     # mapping + dedup + split, writes data/processed/*_ids.csv
python src/train_tfidf.py      # TF-IDF baseline, logs to MLflow (mlflow ui)
# pilot: run notebooks/02_embedding_model_selection.ipynb
python src/train_embeddings.py    # bge-small embeddings (cached) + LR
# GPU: install torch from https://download.pytorch.org/whl/cu126 before running the embedding scripts
```

`requirements.txt` currently contains a full `pip freeze`; it will be trimmed to direct dependencies.
