"""LLM evaluation helpers: prompts, answer parsing, cost, few-shot choice, cache guard (no API calls)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import llm_eval  # noqa: E402


CLASSES_FILE = Path(__file__).resolve().parents[1] / "models" / "distilbert_complaints" / "classes.json"


@pytest.mark.skipif(not CLASSES_FILE.exists(), reason="the DistilBERT weights folder is local only (gitignored)")
def test_classes_match_saved_classes():
    assert sorted(json.loads(CLASSES_FILE.read_text())) == sorted(llm_eval.CLASSES)


def test_parse_answer_valid_and_invalid():
    ok = [{"type": "thinking", "thinking": ""}, {"type": "text", "text": json.dumps({"product": "Mortgage"})}]
    assert llm_eval.parse_answer(ok) == "Mortgage"
    assert llm_eval.parse_answer([{"type": "text", "text": "not json"}]) is None
    assert llm_eval.parse_answer([{"type": "text", "text": json.dumps({"product": "Cars"})}]) is None
    assert llm_eval.parse_answer([]) is None


def test_cost_batch_and_cache_rates():
    u = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    assert llm_eval.cost_usd("claude-haiku-5-5", u, batch=False) == pytest.approx(0.60)
    assert llm_eval.cost_usd("claude-haiku-5-5", u) == pytest.approx(0.30)
    r = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 1_000_000}
    assert llm_eval.cost_usd("claude-sonnet-5-5", r, batch=False) == pytest.approx(0.2)


def test_fewshot_one_per_class_fixed_seed():
    rows = [{"label": c, "narrative": "x" * 400 + str(i), "complaint_id": i} for i, c in enumerate(llm_eval.CLASSES * 5)]
    a = llm_eval.fewshot_examples(pd.DataFrame(rows))
    b = llm_eval.fewshot_examples(pd.DataFrame(rows))
    assert list(a.label) == llm_eval.CLASSES and a.narrative.tolist() == b.narrative.tolist()


def test_prompt_and_request_shape():
    p = llm_eval.request_params("claude-haiku-5-5", "sys", "a" * 5000)
    assert p["messages"][0]["content"].endswith("...") and len(p["messages"][0]["content"]) < 2100
    assert p["output_config"]["format"]["schema"]["properties"]["product"]["enum"] == llm_eval.CLASSES
    assert "temperature" not in p
    assert all(c in llm_eval.system_prompt("zero") for c in llm_eval.CLASSES)


def test_uncached_rows_need_paid_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_eval, "CACHE", tmp_path)
    sample = pd.DataFrame({"complaint_id": [1, 2], "narrative": ["a", "b"], "label": ["Mortgage", "Mortgage"]})
    with pytest.raises(RuntimeError):
        llm_eval.run("claude-haiku-5-5", "zero", sample, "sys")
    # cached rows are returned without any API call
    llm_eval.cache_path("claude-haiku-5-5", "zero").write_text(
        "\n".join(json.dumps({"complaint_id": i, "pred": "Mortgage", "usage": {}, "cost": 0.0}) for i in (1, 2)))
    assert len(llm_eval.run("claude-haiku-5-5", "zero", sample, "sys")) == 2
