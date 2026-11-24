"""Final evaluation on the TEST split (phase 6, decision D20). Run once; this is the only file (besides prepare_data.py) that opens test.

Stage 1 (free):  python src/evaluate.py             predictions of TF-IDF + LinearSVC and DistilBERT on the whole test split.
                 It refuses to run twice (reports/final_lock.json) and saves the predictions before anything else happens.
Stage 2 (paid):  python src/evaluate.py --llm [--paid] [--runs claude-sonnet-5-5:zero]
                 Claude on a stratified test subsample (cache "_test", hard budget cap); resumable, a resume is not a new evaluation.
Reports:         both stages end by writing reports/final_*.csv from the saved predictions (notebook 08 only reads them).
"""
import argparse  # CLI
import json  # lock file, class list
import time  # lock timestamp

import joblib  # saved LinearSVC pipeline
import numpy as np  # arrays
import pandas as pd  # tables
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split  # stratified LLM subsample

import llm_eval as L
import stats
from common import PROC, REPORTS, ROOT, SEED, load_split
from error_analysis import per_class_table

PRED = REPORTS / "final_predictions.csv.gz"  # id, label and the predictions of the trained models (whole test)
LLM_PRED = REPORTS / "final_llm_predictions.csv.gz"  # id, run and the answers of the LLM runs (subsample)
LOCK = REPORTS / "final_lock.json"
LLM_SAMPLE_IDS = PROC / "llm_test_sample_ids.csv"
LLM_N = 3000  # owner's decision (D20)
TAG = "_test"  # separate LLM cache for the test sample
LLM_BUDGET = 1.9  # USD per run: about 1.3x the estimate for 3,000 texts, a hard stop
MODELS = {"TF-IDF + LinearSVC": "pred_linearsvc", "DistilBERT": "pred_distilbert"}


# ---------- pure functions (tested on synthetic data, no test split involved) ----------

def paired_row(y, a, b, name_a, name_b, n_boot=1000) -> dict:
    """Paired comparison of two prediction vectors on the same texts: macro-F1 difference with CI and exact McNemar."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    d, lo, hi = stats.bootstrap_macro_f1_diff(y, a, b, n_boot=n_boot)
    mc = stats.mcnemar_exact(a == y, b == y)
    return {"A": name_a, "B": name_b, "n": len(y), "macro-F1 A - B, pp": d * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
            "macro-F1 verdict": "within noise" if lo <= 0 <= hi else ("A better" if lo > 0 else "B better"),
            "A only correct": mc["a_only_correct"], "B only correct": mc["b_only_correct"], "McNemar p": mc["p_value"]}


def metric_row(name, y, pred, n_boot=1000, **extra) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    f, lo, hi = stats.bootstrap_macro_f1(y, pred, n_boot=n_boot)
    return {"model": name, "n": len(y), "macro-F1": f, "ci_lo": lo, "ci_hi": hi, "weighted-F1": float(f1_score(y, pred, average="weighted")),
            "accuracy": float((y == pred).mean()), **extra}


def build_reports(pred: pd.DataFrame, llm: dict, val_macro: dict, n_boot: int = 1000, out=REPORTS) -> dict:
    """Write reports/final_*.csv. pred: complaint_id, label, pred_*; llm: run name -> DataFrame(complaint_id, pred, invalid);
    val_macro: model name -> macro-F1 measured on val earlier (for the val -> test gap; the two numbers are on different texts)."""
    out.mkdir(exist_ok=True)
    y = pred.label.to_numpy()
    rows, comp = [], []
    for name, col in MODELS.items():
        rows.append(metric_row(name, y, pred[col], n_boot, scope="whole test", val_macro_f1=val_macro.get(name)))
    comp.append(paired_row(y, pred.pred_distilbert, pred.pred_linearsvc, "DistilBERT", "TF-IDF + LinearSVC", n_boot))
    pcs = {name: per_class_table(y, pred[col], L.CLASSES, n_boot=n_boot).set_index("class") for name, col in MODELS.items()}
    for run, d in llm.items():
        sub = pred.merge(d[["complaint_id", "pred", "invalid"]].rename(columns={"pred": "pred_llm"}), on="complaint_id")
        ys = sub.label.to_numpy()
        rows.append(metric_row(run, ys, sub.pred_llm, n_boot, scope="LLM subsample", val_macro_f1=val_macro.get(run), invalid_share=float(sub.invalid.mean())))
        for name, col in MODELS.items():
            rows.append(metric_row(f"{name} (same texts as {run})", ys, sub[col], n_boot, scope="LLM subsample"))
            comp.append(paired_row(ys, sub.pred_llm, sub[col], run, name, n_boot))
        pcs[run] = per_class_table(ys, sub.pred_llm, L.CLASSES, n_boot=n_boot).set_index("class")
    res, cmp_ = pd.DataFrame(rows), pd.DataFrame(comp)
    res.to_csv(out / "final_metrics.csv", index=False)
    cmp_.to_csv(out / "final_comparisons.csv", index=False)
    pd.concat(pcs, names=["model"]).reset_index().to_csv(out / "final_per_class.csv", index=False)
    return {"metrics": res, "comparisons": cmp_}


def llm_sample(test: pd.DataFrame, n: int = LLM_N) -> pd.DataFrame:
    """Stratified subsample of test (seed 42); the ids are saved so the same texts are used by every LLM run."""
    if LLM_SAMPLE_IDS.exists():
        return pd.read_csv(LLM_SAMPLE_IDS)[["complaint_id"]].merge(test, on="complaint_id", how="left")
    _, s = train_test_split(test, test_size=n, stratify=test["label"], random_state=SEED)
    s = s.reset_index(drop=True)
    s[["complaint_id"]].to_csv(LLM_SAMPLE_IDS, index=False)
    return s


# ---------- stages that touch the test split ----------

def stage1() -> pd.DataFrame:
    """Predictions of both trained models on the whole test split, saved at once; refuses to run a second time."""
    if LOCK.exists():
        raise SystemExit(f"{LOCK.name} exists: the final evaluation was already run (D20). Nothing was done.")
    import torch  # imported here: tests of the pure functions need no GPU stack
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import finetune
    test = load_split("test", allow_test=True)
    pred = test[["complaint_id", "label"]].copy()
    pred["pred_linearsvc"] = joblib.load(ROOT / "models" / "tfidf_linearsvc.pkl").predict(test.narrative)
    classes = json.loads((finetune.MODEL_DIR / "classes.json").read_text(encoding="utf-8"))
    max_len = json.loads((finetune.OUT / "best.json").read_text(encoding="utf-8"))["max_length"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(finetune.MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(finetune.MODEL_DIR).to(dev)
    ids = finetune.encode_np(test.narrative.tolist(), tok, max_len)
    y_int = np.array([classes.index(c) for c in test.label])
    logits, _ = finetune.evaluate(model, ids, y_int, tok.pad_token_id, dev, len(classes))
    pred["pred_distilbert"] = np.array(classes)[logits.argmax(1)]
    pred.to_csv(PRED, index=False)  # saved before anything else
    LOCK.write_text(json.dumps({"stage1_done": time.strftime("%Y-%m-%d %H:%M:%S"), "n_test": len(test), "models": list(MODELS)}), encoding="utf-8")
    return pred


def stage_llm(runs: list, paid: bool) -> dict:
    """Claude runs on the test subsample (cached, capped); answers of every finished run are saved to reports/."""
    if not LOCK.exists():
        raise SystemExit("run stage 1 first")
    test = load_split("test", allow_test=True)
    sample = llm_sample(test)
    ex = L.fewshot_examples(load_split("train"))
    out = {}
    for spec in runs:
        model, mode = spec.split(":")
        L.run(model, mode, sample, L.system_prompt(mode, ex), budget=LLM_BUDGET, paid=paid, tag=TAG)
        out[f"{model.replace('claude-', '').replace('-5-5', ' 5.5')} {mode}-shot"] = L.answers(model, mode, sample, TAG)
    return out


def val_reference() -> dict:
    """Val macro-F1 of each model, read from the earlier reports (different texts than test: the gap is indicative)."""
    v = pd.read_csv(REPORTS / "finetune_vs_linearsvc.csv").set_index("model")["val macro-F1"]
    ref = {"TF-IDF + LinearSVC": float(v["TF-IDF + LinearSVC"]), "DistilBERT": float(v[[i for i in v.index if i.startswith("DistilBERT")][0]])}
    l = pd.read_csv(REPORTS / "llm_results.csv")
    for _, r in l.iterrows():
        ref[f"{r['model'].replace('claude-', '').replace('-5-5', ' 5.5')} {r['mode']}-shot"] = float(r["macro-F1"])
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="stage 2: Claude runs on the test subsample")
    ap.add_argument("--paid", action="store_true", help="allow API calls (costs money)")
    ap.add_argument("--runs", default="claude-sonnet-5-5:zero", help="comma-separated model:mode list")
    a = ap.parse_args()
    if a.llm:
        llm = stage_llm(a.runs.split(","), a.paid)
        new = pd.concat({k: v[["complaint_id", "pred", "invalid"]] for k, v in llm.items()}, names=["run"]).reset_index(level=0)
        old = pd.read_csv(LLM_PRED) if LLM_PRED.exists() else new.iloc[:0]
        pd.concat([old[~old.run.isin(new.run.unique())], new]).to_csv(LLM_PRED, index=False)  # keep runs from earlier calls
    else:
        stage1()
    pred = pd.read_csv(PRED)
    llm_df = pd.read_csv(LLM_PRED) if LLM_PRED.exists() else pd.DataFrame(columns=["run", "complaint_id", "pred", "invalid"])
    llm = {r: g.drop(columns="run") for r, g in llm_df.groupby("run")}
    res = build_reports(pred, llm, val_reference())
    print(res["metrics"].round(4).to_string(index=False))
    print(res["comparisons"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
