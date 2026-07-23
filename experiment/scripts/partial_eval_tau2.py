#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        print(f"[tau2-partial-eval] skip unreadable {path}: {exc}", file=sys.stderr)
        return None


def domain_from(data: dict[str, Any], path: Path) -> str:
    info = data.get("info") or {}
    env_info = info.get("environment_info") or {}
    domain = env_info.get("domain_name")
    if isinstance(domain, str) and domain:
        return domain
    run_name = path.parent.name
    for candidate in ("airline", "retail", "telecom"):
        if candidate in run_name:
            return candidate
    return run_name


def model_from(data: dict[str, Any]) -> str:
    info = data.get("info") or {}
    agent_info = info.get("agent_info") or {}
    model = agent_info.get("llm")
    return model if isinstance(model, str) and model else "unknown"


def summarize_file(path: Path) -> dict[str, Any] | None:
    data = read_json(path)
    if data is None:
        return None

    simulations = data.get("simulations") or []
    tasks = data.get("tasks") or []
    total = len(tasks) if isinstance(tasks, list) else len(simulations)
    completed = len(simulations)
    scored = 0
    reward_sum = 0.0
    termination = Counter()

    for sim in simulations:
        termination[str(sim.get("termination_reason") or "unknown")] += 1
        reward_info = sim.get("reward_info")
        if not reward_info:
            continue
        reward = reward_info.get("reward")
        if isinstance(reward, (int, float)):
            scored += 1
            reward_sum += float(reward)

    return {
        "file": str(path),
        "run": path.parent.name,
        "domain": domain_from(data, path),
        "model": model_from(data),
        "total": total,
        "completed": completed,
        "scored": scored,
        "reward_sum": reward_sum,
        "avg_scored": reward_sum / scored if scored else 0.0,
        "avg_total": reward_sum / total if total else 0.0,
        "termination": dict(sorted(termination.items())),
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "model": "",
            "total": 0,
            "completed": 0,
            "scored": 0,
            "reward_sum": 0.0,
            "termination": Counter(),
        }
    )
    for row in rows:
        agg = by_model[row["model"]]
        agg["model"] = row["model"]
        agg["total"] += row["total"]
        agg["completed"] += row["completed"]
        agg["scored"] += row["scored"]
        agg["reward_sum"] += row["reward_sum"]
        agg["termination"].update(row["termination"])

    result = []
    for agg in by_model.values():
        total = agg["total"]
        scored = agg["scored"]
        reward_sum = agg["reward_sum"]
        result.append(
            {
                "model": agg["model"],
                "total": total,
                "completed": agg["completed"],
                "scored": scored,
                "reward_sum": reward_sum,
                "avg_scored": reward_sum / scored if scored else 0.0,
                "avg_total": reward_sum / total if total else 0.0,
                "termination": dict(sorted(agg["termination"].items())),
            }
        )
    return sorted(result, key=lambda item: item["model"])


def fmt(value: float) -> str:
    return f"{value:.4f}"


def termination_text(row: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value}" for key, value in row["termination"].items()) or "-"


def render_markdown(result_dir: Path, summary_json: Path, rows: list[dict[str, Any]], aggregates: list[dict[str, Any]]) -> str:
    lines = [
        "# Tau2 Partial Eval",
        "",
        f"- Results: `{result_dir}`",
        f"- JSON: `{summary_json}`",
        "",
        "## Per Results File",
        "",
        "| Model | Domain | Run | Completed | Scored | Reward sum | Avg scored | Avg total | Termination |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {model} | {domain} | `{run}` | {completed}/{total} | {scored} | {reward_sum:g} | {avg_scored} | {avg_total} | {termination} |".format(
                model=row["model"],
                domain=row["domain"],
                run=row["run"],
                completed=row["completed"],
                total=row["total"],
                scored=row["scored"],
                reward_sum=row["reward_sum"],
                avg_scored=fmt(row["avg_scored"]),
                avg_total=fmt(row["avg_total"]),
                termination=termination_text(row),
            )
        )

    lines.extend(
        [
            "",
            "## Aggregate",
            "",
            "| Model | Completed | Scored | Reward sum | Avg scored | Avg total | Termination |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in aggregates:
        lines.append(
            "| {model} | {completed}/{total} | {scored} | {reward_sum:g} | {avg_scored} | {avg_total} | {termination} |".format(
                model=row["model"],
                completed=row["completed"],
                total=row["total"],
                scored=row["scored"],
                reward_sum=row["reward_sum"],
                avg_scored=fmt(row["avg_scored"]),
                avg_total=fmt(row["avg_total"]),
                termination=termination_text(row),
            )
        )
    return "\n".join(lines) + "\n"


def resolve_result_dir(raw: str) -> Path:
    result_dir = Path(raw)
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    result_dir = result_dir.resolve()
    if not result_dir.is_dir():
        raise RuntimeError(f"missing result dir: {result_dir}")
    return result_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize partial Tau2 results.")
    parser.add_argument("result_dir", nargs="?", help="Directory containing Tau2 results.json files.")
    args = parser.parse_args(argv)

    raw_result_dir = args.result_dir or os.environ.get("RESULT_DIR") or os.environ.get("TAU2_RESULT_DIR")
    if not raw_result_dir:
        raise RuntimeError("RESULT_DIR is required")

    result_dir = resolve_result_dir(raw_result_dir)
    eval_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    score_dir = result_dir / "partial_scores" / eval_ts
    log_path = result_dir / "logs" / f"partial_eval_{eval_ts}.log"
    summary_md = score_dir / "summary.md"
    summary_json = score_dir / "summary.json"
    score_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(result_dir.rglob("results.json"))
    if not files:
        raise RuntimeError(f"no results.json found under {result_dir}")

    rows = [row for path in files if (row := summarize_file(path)) is not None]
    if not rows:
        raise RuntimeError(f"no readable results.json found under {result_dir}")

    aggregates = aggregate(rows)
    payload = {"result_dir": str(result_dir), "files": rows, "aggregate": aggregates}
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    markdown = render_markdown(result_dir, summary_json, rows, aggregates)
    summary_md.write_text(markdown)
    log_path.write_text(markdown)

    print(f"[tau2-partial-eval] results={result_dir}")
    print(f"[tau2-partial-eval] scores={score_dir}")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
