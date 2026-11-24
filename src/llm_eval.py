"""Zero-shot / few-shot classification of CFPB complaints with Claude (phase 5, notebook 07).

Design: one stratified sample of val (seed 42) is sent through the Batch API in chunks; every answer is cached on disk,
so re-running a notebook costs nothing. Cost is computed from the token usage the API reports and a hard budget cap
stops the run between chunks. The test split is never touched. The API key is read from the environment (.env).
Usage: python src/llm_eval.py --count-tokens   (cheap token measurement on 100 sample texts)
"""
import argparse  # CLI
import json  # cache files, structured output
import os  # API key from env
import time  # batch polling

import numpy as np  # random choice
import pandas as pd  # tables
from sklearn.model_selection import train_test_split  # stratified sample

from common import PROC, REPORTS, SEED, load_split

SAMPLE_N = 5000
MAX_CHARS = 2000  # texts are cut for cost control (about 500 tokens); recorded in decision D19
FEWSHOT_CHARS = (300, 700)  # few-shot examples: moderate length, one per class
CHUNK = 500  # requests per batch; the budget is checked between chunks
CACHE = PROC / "llm_cache"
SAMPLE_IDS = PROC / "llm_val_sample_ids.csv"
BUDGET_USD = 4.50  # leaves a margin on the 5 USD balance
# USD per 1M tokens (input, output); source: Claude API pricing table, cached 2026-11-03. Re-check before a paid run.
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
BATCH_DISCOUNT = 0.5
CLASSES = [
    "Checking or savings account", "Credit card or prepaid card",
    "Credit reporting, credit repair services, or other personal consumer reports", "Debt collection",
    "Money transfer, virtual currency, or money service", "Mortgage", "Payday loan, title loan, or personal loan",
    "Student loan", "Vehicle loan or lease",
]
INSTRUCTION = (
    "You classify consumer complaints sent to the US Consumer Financial Protection Bureau. "
    "Choose the single financial product the complaint is about, from this fixed list:\n"
    + "\n".join(f"- {c}" for c in CLASSES)
    + "\nSome words are masked as XXXX. Answer with the product name only, exactly as written in the list."
)
SCHEMA = {"type": "object", "properties": {"product": {"type": "string", "enum": CLASSES}},
          "required": ["product"], "additionalProperties": False}


def clip(text: str, n: int = MAX_CHARS) -> str:
    return text if len(text) <= n else text[:n] + " ..."


def make_sample(n: int = SAMPLE_N) -> pd.DataFrame:
    """Stratified sample of val (same rows for every model and mode); ids are saved so the sample can be rebuilt."""
    val = load_split("val")
    if SAMPLE_IDS.exists():
        ids = pd.read_csv(SAMPLE_IDS)
        return ids[["complaint_id"]].merge(val, on="complaint_id", how="left")
    _, s = train_test_split(val, test_size=n, stratify=val["label"], random_state=SEED)
    s = s.reset_index(drop=True)
    s[["complaint_id"]].to_csv(SAMPLE_IDS, index=False)
    return s


def fewshot_examples(train: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """One train complaint per class (moderate length), chosen at random with a fixed seed; never from val or test."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in CLASSES:
        g = train[(train.label == c) & train.narrative.str.len().between(*FEWSHOT_CHARS)]
        rows.append(g.iloc[int(rng.integers(len(g)))])
    return pd.DataFrame(rows).reset_index(drop=True)


def system_prompt(mode: str, examples: pd.DataFrame | None = None) -> str:
    if mode == "zero":
        return INSTRUCTION
    shots = "\n\n".join(f"Complaint: {r.narrative}\nProduct: {r.label}" for r in examples.itertuples())
    return INSTRUCTION + "\n\nExamples:\n\n" + shots


def request_params(model: str, system: str, text: str) -> dict:
    """Parameters of one Messages request (also used inside a batch). Low effort, JSON answer constrained to the class list."""
    return {"model": model, "max_tokens": 1024, "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": f"Complaint: {clip(text)}"}]}


def cost_usd(model: str, usage: dict, batch: bool = True) -> float:
    """Cost of one response from its usage; cache reads are 0.1x and cache writes 1.25x of the input price."""
    pin, pout = PRICE[model]
    inp = usage.get("input_tokens", 0) + 1.25 * usage.get("cache_creation_input_tokens", 0) + 0.1 * usage.get("cache_read_input_tokens", 0)
    c = (inp * pin + usage.get("output_tokens", 0) * pout) / 1e6
    return c * (BATCH_DISCOUNT if batch else 1.0)


def parse_answer(content: list) -> str | None:
    """Class name from the first text block, or None when the answer is not valid."""
    for b in content:
        if b.get("type") == "text":
            try:
                p = json.loads(b["text"])["product"]
            except (ValueError, KeyError, TypeError):
                return None
            return p if p in CLASSES else None
    return None


def cache_path(model: str, mode: str, tag: str = ""):
    """tag separates caches of different samples (for example "_test" in the final evaluation)."""
    return CACHE / f"{model}_{mode}{tag}.jsonl"


def load_cache(model: str, mode: str, tag: str = "") -> dict:
    p = cache_path(model, mode, tag)
    if not p.exists():
        return {}
    return {r["complaint_id"]: r for r in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x)}


def spent(model: str, mode: str, tag: str = "") -> float:
    return sum(r["cost"] for r in load_cache(model, mode, tag).values())


def client():
    import anthropic  # imported here so tests and notebooks without a key still load the module
    from dotenv import load_dotenv
    load_dotenv(PROC.parents[1] / ".env")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env)")
    return anthropic.Anthropic()


def run(model: str, mode: str, sample: pd.DataFrame, system: str, budget: float = BUDGET_USD, paid: bool = False, tag: str = "") -> pd.DataFrame:
    """Classify the sample, skipping cached rows. Needs paid=True; stops before a chunk when the budget is used up."""
    CACHE.mkdir(parents=True, exist_ok=True)
    done = load_cache(model, mode, tag)
    todo = sample[~sample.complaint_id.isin(done)]
    if len(todo) and not paid:
        raise RuntimeError(f"{len(todo)} rows are not cached; a paid run needs paid=True")
    cl = client() if len(todo) else None
    for i in range(0, len(todo), CHUNK):
        if spent(model, mode, tag) >= budget:
            print(f"budget {budget} USD reached, stopping with {len(todo) - i} rows left")
            break
        chunk = todo.iloc[i:i + CHUNK]
        reqs = [{"custom_id": f"c{r.complaint_id}", "params": request_params(model, system, r.narrative)} for r in chunk.itertuples()]
        b = cl.messages.batches.create(requests=reqs)
        while cl.messages.batches.retrieve(b.id).processing_status != "ended":
            time.sleep(30)
        with cache_path(model, mode, tag).open("a", encoding="utf-8") as f:
            for res in cl.messages.batches.results(b.id):
                cid = int(res.custom_id[1:])
                if res.result.type == "succeeded":
                    m = res.result.message.model_dump()
                    rec = {"complaint_id": cid, "pred": parse_answer(m["content"]), "usage": m["usage"], "cost": cost_usd(model, m["usage"])}
                else:
                    rec = {"complaint_id": cid, "pred": None, "usage": {}, "cost": 0.0, "error": res.result.type}
                f.write(json.dumps(rec) + "\n")
        print(f"{model} {mode}: {min(i + CHUNK, len(todo))}/{len(todo)} done, spent {spent(model, mode, tag):.3f} USD", flush=True)
    c = load_cache(model, mode, tag)
    return pd.DataFrame([c[i] for i in sample.complaint_id if i in c])


def answers(model: str, mode: str, sample: pd.DataFrame, tag: str = "") -> pd.DataFrame:
    """Cached answers joined to the sample (no API call, free). Invalid answers get a guaranteed-wrong class so they count as errors."""
    c = load_cache(model, mode, tag)
    rows = [{"complaint_id": i, "pred_raw": c[i]["pred"], "cost": c[i]["cost"], "out_tokens": c[i]["usage"].get("output_tokens", 0),
             "error": c[i].get("error")} for i in sample.complaint_id if i in c]
    cols = ["complaint_id", "pred_raw", "cost", "out_tokens", "error"]
    d = sample[["complaint_id", "label", "narrative"]].merge(pd.DataFrame(rows, columns=cols), on="complaint_id")
    wrong = {t: next(x for x in CLASSES if x != t) for t in CLASSES}
    d["invalid"] = d.pred_raw.isna()
    d["pred"] = np.where(d.invalid, d.label.map(wrong), d.pred_raw)
    return d


def count_tokens(model: str, system: str, texts: list[str]) -> float:
    """Mean input tokens per request (system + one complaint) measured with the API's token counter."""
    cl = client()
    n = [cl.messages.count_tokens(model=model, system=system, messages=[{"role": "user", "content": f"Complaint: {clip(t)}"}]).input_tokens
         for t in texts]
    return float(np.mean(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-tokens", action="store_true")
    a = ap.parse_args()
    if a.count_tokens:
        sample, train = make_sample(), load_split("train")
        ex = fewshot_examples(train)
        rows = sample.head(100).narrative.tolist()
        out = []
        for model in PRICE:
            for mode in ("zero", "few"):
                t = count_tokens(model, system_prompt(mode, ex), rows)
                pin, pout = PRICE[model]
                est = SAMPLE_N * (t * pin + 15 * pout) / 1e6 * BATCH_DISCOUNT
                out.append({"model": model, "mode": mode, "mean_input_tokens": round(t, 1), "est_cost_usd_batch_no_cache": round(est, 2)})
        df = pd.DataFrame(out)
        df.to_csv(REPORTS / "llm_token_count.csv", index=False)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
