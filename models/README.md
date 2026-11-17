# Saved models

`*.pkl` files (one scikit-learn `Pipeline` per combination: raw text in, product label out) are **not committed** (size, and they depend on library versions).
Create them locally with [`notebooks/04b_reproduce_final_models.ipynb`](../notebooks/04b_reproduce_final_models.ipynb) or `python src/final_models.py`.

- `best_params.json` — parameters of the best Optuna trial of each combination (notebook 04).
- `<name>.json` — parameters, validation / train metrics, fit time, library versions of the saved model.
- The bge-small pipeline stores only the classifier and the encoder id (`BAAI/bge-small-en-v1.5`, max length 512); the encoder is downloaded on first use.
- Load with `joblib.load("models/<name>.pkl")` and call `.predict(list_of_texts)`. Only load pickles you created yourself.
