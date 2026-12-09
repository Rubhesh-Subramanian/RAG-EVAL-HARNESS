# RAG Eval Harness

![CI](https://github.com/USERNAME/rag-eval-harness/actions/workflows/ci.yml/badge.svg)

**How do you know your RAG system is any good, and that it stays that way?** This harness answers that question for a question-answering system over UK employment guidance from GOV.UK. It scores retrieval and answers against a hand-checked test set, compares pipeline configurations, and **fails CI when quality regresses**.

**Stack:** Python (standard library only for the core) · BM25 implemented from the formula · Anthropic / OpenAI APIs (optional) · pytest · GitHub Actions

## What it measures
| Metric | Question it answers |
|---|---|
| `hit_rate` | Did retrieval find the right GOV.UK page at all? |
| `mrr` | How high was the right page ranked? |
| `fact_recall` | Does the answer contain the required facts ("28 days", "£123.25")? |
| `refusal_accuracy` | For questions the sources can't answer, does the system say so instead of guessing? |
| `false_refusal_rate` | How often does it refuse when the answer *is* in the sources? |
| `overall_accuracy` | Share of items answered fully correctly |

All metrics are deterministic, with no LLM-as-judge, so scores are reproducible and cheap enough to run on every commit.

## Test set
`data/eval_set.jsonl` holds 18 questions: 15 answerable from GOV.UK pages on holiday entitlement, Statutory Sick Pay, maternity leave and maternity pay, plus 3 **unanswerable** questions (corporation tax, paternity pay, minimum wage) that test whether the system refuses rather than inventing an answer. Each fact lists acceptable phrasings and the date it was checked against GOV.UK. Rates such as SSP and SMP change each April, so the set records when it was last verified.

## Results: offline extractive baseline
```bash
rag-eval compare configs/*.toml
```
| config | hit_rate | mrr | fact_recall | refusal_accuracy | false_refusal_rate | overall_accuracy |
|---|---|---|---|---|---|---|
| baseline (60-word chunks, k=3) | 1.000 | 0.967 | 0.667 | 0.667 | 0.000 | 0.667 |
| large_chunks_k1 (200 words, k=1) | 0.933 | 0.933 | 0.600 | 0.667 | 0.000 | 0.611 |
| small_chunks (25 words, k=3) | 1.000 | 0.967 | 0.533 | 0.667 | 0.000 | 0.556 |

**What the numbers show:**
- **Retrieval isn't the bottleneck.** The right page is found almost every time, so the losses happen in answer selection.
- **Small chunks hurt.** 25-word windows cut sentences in half ("…must get at"), so the key figure ends up in a different chunk. Fact recall drops from 0.67 to 0.53.
- **One chunk is too few.** With k=1, one question loses its source entirely.
- **A genuine hallucination case:** asked *"How much is Statutory Paternity Pay?"*, the baseline answers with the sick-pay figure, because "statutory", "pay" and "week" all overlap. This is exactly the failure that `refusal_accuracy` exists to catch.

To evaluate a real model, run `LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... rag-eval compare configs/*.toml`. The same test set then measures whether the grounding prompt fixes these cases.

## CI quality gate
`configs/baseline.toml` sets minimum scores. `rag-eval run` exits non-zero if any metric falls below them, so a change that makes answers worse fails the pull request. Results are uploaded as a build artifact.

## Run it
```bash
pip install -e ".[dev]"
pytest -q
rag-eval run configs/baseline.toml
```
Use the full GOV.UK pages instead of the sample corpus:
```bash
pip install -e ".[fetch]"
python scripts/fetch_govuk.py data/govuk_corpus /holiday-entitlement-rights /statutory-sick-pay /maternity-pay-leave
# then set corpus_dir = "data/govuk_corpus" in a config
```

## Project layout
```
src/rag_eval/
  corpus.py    load docs, overlapping word-window chunking
  bm25.py      Okapi BM25 + light stemming
  pipeline.py  the RAG system under test
  llm.py       Anthropic / OpenAI / offline extractive baseline
  metrics.py   hit rate, MRR, fact recall, refusal metrics
  cli.py       run, compare, gate
```

## What I'd do next
- Sentence-aware chunking (the comparison above shows why)
- Add an embedding retriever and compare it to BM25 on the same test set
- Grow the set to 100+ questions, and add an LLM-judge faithfulness score as a secondary, non-gating metric
