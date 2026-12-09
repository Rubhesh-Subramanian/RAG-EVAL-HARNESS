from pathlib import Path

import pytest

from rag_eval.bm25 import BM25, tokenize
from rag_eval.cli import check_gate, load_config, load_eval_set, main
from rag_eval.corpus import chunk_text, parse_doc
from rag_eval.llm import REFUSAL, ExtractiveLLM
from rag_eval.metrics import EvalItem, fact_recall, is_refusal, reciprocal_rank, score_item, summarise
from rag_eval.pipeline import PipelineConfig, RAGPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_chunking_overlaps_and_covers_all_words():
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_text(" ".join(words), size=4, overlap=1)
    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_chunking_rejects_bad_settings():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=3, overlap=3)


def test_front_matter_parsed():
    meta, body = parse_doc("---\nsource: /x\ntitle: T\n---\nHello")
    assert meta == {"source": "/x", "title": "T"} and body == "Hello"


def test_tokenize_stems_plurals_but_keeps_numbers():
    assert tokenize("Weeks of holidays: 5.6 weeks, £123.25") == ["week", "holiday", "5.6", "week", "£123.25"]


def test_bm25_ranks_matching_doc_first():
    bm = BM25(["sick pay is paid weekly", "holiday entitlement is 28 days", "maternity leave"])
    assert bm.top("how many days holiday", k=1)[0][0] == 1


def test_metrics():
    assert reciprocal_rank(["/a", "/b"], ["/b"]) == 0.5
    assert fact_recall("It is 28 Days a year", [["28 days"]]) == 1.0
    assert fact_recall("It is 28 days", [["28 days"], ["5.6 weeks"]]) == 0.5
    assert fact_recall("they don’t have to", [["do not have to", "don't have to"]]) == 1.0  # curly quote
    assert is_refusal(REFUSAL)


def test_unanswerable_item_is_correct_only_when_refused():
    item = EvalItem("n", "q", [], [], answerable=False)
    assert score_item(item, REFUSAL, []).correct
    assert not score_item(item, "It is 19%", ["/x"]).correct


def test_summary_separates_answerable_and_negative():
    items = [EvalItem("a", "q", [["28 days"]], ["/h"]), EvalItem("n", "q", [], [], answerable=False)]
    scores = [score_item(items[0], "28 days", ["/h"]), score_item(items[1], REFUSAL, [])]
    s = summarise(scores)
    assert s["fact_recall"] == 1.0 and s["refusal_accuracy"] == 1.0 and s["overall_accuracy"] == 1.0


def test_gate_handles_lower_is_better_metrics():
    summary = {"hit_rate": 0.8, "false_refusal_rate": 0.2}
    failures = check_gate(summary, {"hit_rate": 0.9, "false_refusal_rate": 0.1})
    assert len(failures) == 2
    assert check_gate({"hit_rate": 1.0, "false_refusal_rate": 0.0},
                      {"hit_rate": 0.9, "false_refusal_rate": 0.1}) == []


def test_extractive_baseline_refuses_off_topic():
    llm = ExtractiveLLM()
    prompt = "Sources:\n[1] Sick pay is £123.25 per week.\n\nQuestion: What is corporation tax?"
    assert llm.complete("", prompt) == REFUSAL


def test_pipeline_end_to_end_on_sample_corpus():
    pipe = RAGPipeline(PipelineConfig(), ExtractiveLLM(), root=ROOT)
    result = pipe.run("How long is Statutory Maternity Leave in total?")
    assert result.retrieved_sources[0] == "/maternity-pay-leave/leave"
    assert "52 weeks" in result.answer


def test_eval_set_is_well_formed():
    items = load_eval_set(ROOT / "data/eval_set.jsonl")
    assert len({i.id for i in items}) == len(items)
    assert all(i.facts and i.sources for i in items if i.answerable)
    assert any(not i.answerable for i in items)


def test_baseline_passes_its_own_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert main(["run", "configs/baseline.toml", "--out", str(tmp_path)]) == 0
    name, _, gate = load_config(ROOT / "configs/baseline.toml")
    assert name == "baseline" and gate
    assert (tmp_path / "baseline.json").exists()
