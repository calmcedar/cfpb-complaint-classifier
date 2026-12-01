# Routing consumer complaints by financial product (CFPB)

Multi-class text classification of consumer complaints from the CFPB Consumer Complaint Database into **9 financial products**
(credit card, mortgage, debt collection, student loan, ...). Business framing: automatically route an incoming complaint to the right product team from its text alone.

> **In short.** On 363,636 labelled complaints, a tuned TF-IDF + LinearSVC reaches test macro-F1 **0.821**; a fine-tuned DistilBERT adds 0.7 pp at about 50× the time per request.
> The linear model is served with FastAPI + Docker. On hold-outs of companies absent from the training data its macro-F1 was lower, 0.70–0.73, with a different class mix ([notebook 10](notebooks/10_leakage_check.ipynb)).

The repository shows how a model is built end to end: a reproducible pipeline, a fixed split with the test set opened once, model choice driven by evidence with
uncertainty estimates (bootstrap CIs, paired tests), an honest look at what the numbers do **not** tell, and a small service. Every decision, with the evidence and who made it,
is in [`docs/decisions.md`](docs/decisions.md); the detailed results by phase are in [`docs/results.md`](docs/results.md).

## Results at a glance

Test split (36,364 complaints, opened once, [notebook 08](notebooks/08_final_evaluation.ipynb)); macro-F1 is the primary metric, 95 % bootstrap CIs:

| Model | test macro-F1 | accuracy | texts scored |
|---|---|---|---|
| TF-IDF + LinearSVC (the model of the service) | 0.821 [0.815, 0.827] | 0.864 | whole test |
| DistilBERT, fine-tuned | 0.828 [0.823, 0.833] | 0.867 | whole test |
| Claude Sonnet 5.5, zero-shot | 0.8155 [0.794, 0.835] | 0.847 | 3,000-text subsample |
| Claude Haiku 5.5, few-shot | 0.7987 [0.778, 0.819] | 0.834 | 3,000-text subsample |

![Test macro-F1 with 95 % bootstrap confidence intervals](reports/figures/final_macro_f1.png)

Blue: whole test split. Orange: the same 3,000-text subsample. Compare models only within one colour; the horizontal axis does not start at zero.

- **A tuned linear model is the serious baseline.** DistilBERT is better by 0.7 pp macro-F1 (paired CI [+0.25, +1.23]) but not in accuracy (McNemar p = 0.117), at about 50× the time per request, 7× the disk and a GPU for training (≈ 2.7 h against ≈ 85 s for LinearSVC).
- **An LLM without any training example shows no significant macro-F1 difference from the trained models** (Sonnet, 3,000 texts; this does not show they are equal). Its accuracy on the same texts is lower (McNemar p = 0.035 against DistilBERT, 0.082 against LinearSVC; neither holds after correction for multiple comparisons). It costs about 0.48 USD per 1,000 complaints against no per-call cost; with 290k labelled complaints a per-request fee is not justified.
- **The service** ([`src/api.py`](src/api.py), Docker image checked on Windows with Docker Desktop): `POST /predict`, `GET /health`, median ≈ 2 ms per request on a desktop CPU.
- **What the numbers do not say** ([notebook 10](notebooks/10_leakage_check.ipynb), D23). The split is random after removing duplicate texts. For complaints about **companies absent from the training data** the macro-F1 of LinearSVC was clearly lower (0.70–0.73, on hold-outs with a very different class mix, so not a clean estimate), and on the **latest 10 % of the complaints** 0.79 against 0.82. The company name alone predicts the product with macro-F1 0.71. The test numbers are fair for the same companies and the same period, not for new companies or the future.

## How the work is organised

| Stage | Question | Where |
|---|---|---|
| Data → DuckDB, SQL, target mapping, deduplication, split | what is in the data, what leaks | [01](notebooks/01_eda.ipynb), `sql/`, D1–D4 |
| Embedding choice, classifier × feature grid | which representation and classifier | [02](notebooks/02_embedding_model_selection.ipynb), [03](notebooks/03_classifier_grid.ipynb) |
| Tuning (Optuna), saved pipelines | how far tuning goes | [04](notebooks/04_hyperparameter_tuning.ipynb), [04b](notebooks/04b_reproduce_final_models.ipynb) |
| Error analysis | where the best classical model fails | [05](notebooks/05_error_analysis.ipynb) |
| Fine-tuning DistilBERT | does a transformer beat the linear model | [06](notebooks/06_finetuning.ipynb) |
| LLM zero/few-shot (Claude) | does a general LLM match them, at what cost | [07](notebooks/07_llm_zero_few_shot.ipynb) |
| Final evaluation on test (once) | how good on unseen data, paired comparisons | [08](notebooks/08_final_evaluation.ipynb) |
| Service, Docker, trade-offs | what it costs to serve | [09](notebooks/09_service_latency.ipynb), `src/api.py` |
| Leakage check | does the random split flatter the model | [10](notebooks/10_leakage_check.ipynb) |

**How it was built.** The project was written with an AI coding agent (Claude Code). The agent proposed options and settings with data and implemented them; the owner decided or accepted them.
[`docs/decisions.md`](docs/decisions.md) records, for each decision, the options, the evidence, who decided and the caveats, including which details the agent proposed and when the owner accepted them.
Comparisons carry uncertainty; differences inside the noise are called "within noise"; what was not checked is marked as such.

**Experiment tracking.** The baseline runs and the classifier grid log parameters and metrics to a local MLflow store (SQLite, not committed); the later stages save their tables to `reports/`.

## Evaluation methodology

- **Hold-out evaluation, not an online experiment.** Models are compared offline on fixed splits (train / validation / test, seed 42). Choices (features, tuning, model) are made on validation only; the test split is opened once, in [`src/evaluate.py`](src/evaluate.py), with a guard in code and a lock file. No model sees live traffic, so this is **not an A/B test**.
- **Uncertainty on every number.** 95 % percentile bootstrap CIs (1,000 resamples) for macro-F1; for two models on the same texts, a paired bootstrap of the difference and an exact McNemar test on accuracy. A difference whose CI contains 0 is called "within noise".
- **Known limits.** One seed and one fine-tuning run; the LLM comparison uses a 3,000-text subsample, so its CIs are wider; the random split flatters the model for new companies and later periods (see above and D23).

## Run the service

The model file `models/tfidf_linearsvc.pkl` is not in git, so it has to be trained once: do steps 1–2 of [Reproduce the experiments](#reproduce-the-experiments) (full `requirements.txt` and the data), then:

```bash
python src/final_models.py --only tfidf_linearsvc   # fit takes about 85 s plus loading the data
uvicorn --app-dir src api:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "A collection agency calls me every day about a debt I do not recognize."}'
```

The answer holds the predicted product and the top-3 classes with **raw LinearSVC margins** (they rank the classes, they are not probabilities). Docker:
`docker build -t cfpb-classifier .` then `docker run -p 8000:8000 cfpb-classifier` (the model file must exist first; the image installs only `requirements-serve.txt`). The text of a complaint is never logged.
`examples/sample_complaints.json` has 18 synthetic complaints for demos and tests (not real data, not an evaluation set). Limits: no authentication, rate limiting, monitoring or batching; the Docker image is not tested on Linux or in CI.

## Reproduce the experiments

Python 3.11. Install PyTorch first (see the header of `requirements.txt`), then `pip install -r requirements.txt`; `requirements-lock.txt` is the complete freeze.
To download the data, set the Kaggle token in the shell (`KAGGLE_API_TOKEN`; the `kaggle` command does not read `.env`). An Anthropic key in `.env` (see `.env.example`) is needed only for **new** LLM runs: the saved answers are committed, so notebooks 07 and 08 re-run without a key and at no cost.

| Step | Command / notebook | Produces | Cost |
|---|---|---|---|
| 1 | `kaggle datasets download -d selener/consumer-complaint-database -p data/raw --unzip` | raw CSV (not in git) | download |
| 2 | `python src/load_data.py`, `python src/prepare_data.py` | DuckDB file, split ID files `data/processed/*_ids.csv` | not timed |
| 3 | notebooks 01, 02, 03 | EDA, embedding pilot, classifier grid (`reports/`) | not timed; the embeddings are cached |
| 4 | notebook 04 (Optuna), then `python src/final_models.py` or notebook 04b | tuned parameters, saved pipelines in `models/` | not timed; LinearSVC fit ≈ 85 s |
| 5 | notebook 05 | error analysis | quick |
| 6 | notebook 06 (`src/finetune.py`, resumable) | DistilBERT weights (local), `reports/finetune_*` | ≈ 2.7 h on one RTX 3060 |
| 7 | notebook 07 | Claude zero/few-shot on 5,000 val texts | free from the committed cache; the paid runs cost 2.58 USD (Anthropic console) |
| 8 | notebook 08 | final tables from the committed test predictions | free; the Claude runs on the test subsample cost about 1.5 USD |
| 9 | notebooks 09, 10 | latency/size, leakage check | 10 takes ≈ 12 min |

The test-split evaluation (`python src/evaluate.py`, then `--llm --paid`) was run **once** and refuses to run again while `reports/final_lock.json` exists; delete the lock only on purpose.
Tests: `python -m pytest tests` (tests that need local data or models skip themselves).

## Repository layout

```
data/raw/          Kaggle CSV (gitignored)
data/processed/    split ID files, LLM sample ids and saved LLM answers (DuckDB file gitignored)
sql/               target-preparation SQL (EDA SQL is inline in the notebooks, D11)
src/               pipeline, models, evaluation (evaluate.py is the only file that opens test), service (api.py)
notebooks/         01 ... 10 (logic lives in src/ and sql/)
docs/              decisions.md (decision log), results.md (detailed results)
models/            tuned parameters and metadata JSON (the weights and .pkl files are local only)
examples/          synthetic complaints for demos
tests/             pytest: test-split guard, metric parity, pipelines, LLM helpers, evaluation, API
reports/           metrics tables, predictions and figures
```

## Data, license and privacy

- Source: Kaggle [`selener/consumer-complaint-database`](https://www.kaggle.com/datasets/selener/consumer-complaint-database) (CFPB, 2011 – May 2019, 1,282,355 complaints); only the ≈ 30 % with a consumer narrative are used (363,636 after deduplication). The dataset is listed there as U.S. Government Works; check the terms before reuse.
- Raw data, the DuckDB file, model weights and `.env` are not committed. Complaint narratives can contain personal details (masked as `XXXX` by the CFPB); the service does not log or store them.
- Code: MIT, see [`LICENSE`](LICENSE).
