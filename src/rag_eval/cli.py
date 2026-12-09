"""Run evaluations, compare configurations and gate CI on quality thresholds.

    rag-eval run configs/baseline.toml
    rag-eval compare configs/*.toml
"""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .llm import LLM, get_llm
from .metrics import EvalItem, ItemScore, score_item, summarise
from .pipeline import PipelineConfig, RAGPipeline

LOWER_IS_BETTER = {"false_refusal_rate"}


def load_eval_set(path: Path) -> list[EvalItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(EvalItem(d["id"], d["question"], d.get("facts", []), d.get("sources", []),
                                  d.get("answerable", True)))
    return items


def load_config(path: Path) -> tuple[str, PipelineConfig, dict[str, float]]:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    return cfg.get("name", path.stem), PipelineConfig(**cfg.get("pipeline", {})), cfg.get("gate", {})


def evaluate(config: PipelineConfig, items: list[EvalItem], llm: LLM) -> list[ItemScore]:
    pipeline = RAGPipeline(config, llm)
    scores = []
    for item in items:
        result = pipeline.run(item.question)
        scores.append(score_item(item, result.answer, result.retrieved_sources))
    return scores


def check_gate(summary: dict[str, float], gate: dict[str, float]) -> list[str]:
    failures = []
    for metric, threshold in gate.items():
        value = summary[metric]
        ok = value <= threshold if metric in LOWER_IS_BETTER else value >= threshold
        if not ok:
            failures.append(f"{metric}={value} (threshold {threshold})")
    return failures


def markdown_table(rows: dict[str, dict[str, float]]) -> str:
    metrics = list(next(iter(rows.values())).keys())
    out = ["| config | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
    for name, summary in rows.items():
        out.append(f"| {name} | " + " | ".join(f"{summary[m]:.3f}" for m in metrics) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag-eval")
    p.add_argument("command", choices=["run", "compare"])
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)

    items = load_eval_set(args.eval_set)
    llm = get_llm()
    args.out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, float]] = {}
    exit_code = 0

    for path in args.configs:
        name, config, gate = load_config(path)
        scores = evaluate(config, items, llm)
        summary = summarise(scores)
        rows[name] = summary
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        (args.out / f"{name}.json").write_text(json.dumps({
            "config": name, "llm": llm.name, "pipeline": asdict(config), "run_at": stamp,
            "summary": summary, "items": [asdict(s) for s in scores],
        }, indent=2, default=str), encoding="utf-8")

        failed = [s for s in scores if not s.correct]
        print(f"\n== {name} ({llm.name}) ==")
        for k, v in summary.items():
            print(f"  {k:20s} {v}")
        for s in failed:
            print(f"  FAIL {s.id}: {s.answer[:90]!r}")
        if args.command == "run" and gate:
            failures = check_gate(summary, gate)
            if failures:
                print("  GATE FAILED: " + "; ".join(failures))
                exit_code = 1
            else:
                print("  gate passed")

    table = markdown_table(rows)
    (args.out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    if args.command == "compare":
        print("\n" + table)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
