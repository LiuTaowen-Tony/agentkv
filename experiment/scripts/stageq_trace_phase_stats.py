from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


PHASES = (0, 1, 2, 3)


@dataclass
class Aggregate:
    events: int = 0
    current_physical: Counter[int] = field(default_factory=Counter)
    current_by_layer_head: Counter[int] = field(default_factory=Counter)
    kept_by_layer_head: Counter[int] = field(default_factory=Counter)
    dropped_by_layer_head: Counter[int] = field(default_factory=Counter)

    def add(
        self,
        *,
        current_physical: Counter[int],
        current_by_layer_head: Counter[int],
        kept_by_layer_head: Counter[int],
        dropped_by_layer_head: Counter[int],
    ) -> None:
        self.events += 1
        self.current_physical.update(current_physical)
        self.current_by_layer_head.update(current_by_layer_head)
        self.kept_by_layer_head.update(kept_by_layer_head)
        self.dropped_by_layer_head.update(dropped_by_layer_head)


def _counter_from_values(values: np.ndarray) -> Counter[int]:
    values = values.astype(np.int64, copy=False)
    values = values[(values >= 0) & (values <= max(PHASES))]
    if values.size == 0:
        return Counter()
    counts = np.bincount(values, minlength=max(PHASES) + 1)
    return Counter({phase: int(counts[phase]) for phase in PHASES if counts[phase]})


def _phase_counts_from_mask(phases: np.ndarray, mask: np.ndarray) -> Counter[int]:
    selected = np.broadcast_to(phases.reshape(1, 1, -1), mask.shape)[mask]
    return _counter_from_values(selected)


def _sample_id(session_id: str | None) -> str:
    if not session_id:
        return "unknown"
    return session_id.rsplit(":", 1)[-1]


def _read_events(run_dir: Path) -> list[dict]:
    trace_dir = run_dir / "logs" / "eviction_trace"
    event_path = trace_dir / "eviction_trace_events.jsonl"
    if not event_path.is_file():
        raise RuntimeError(f"missing eviction trace events: {event_path}")
    events = []
    with event_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def summarize_run(run_dir: Path) -> dict[str, Aggregate]:
    aggregates: dict[str, Aggregate] = defaultdict(Aggregate)
    for event in _read_events(run_dir):
        artifact = Path(event["artifact_npz"])
        if not artifact.is_file():
            fallback = run_dir / "logs" / "eviction_trace" / artifact.name
            if fallback.is_file():
                artifact = fallback
            else:
                raise RuntimeError(f"missing trace artifact: {artifact}")
        with np.load(artifact) as data:
            old_phase_ids = data["old_phase_ids"]
            kept_phase_ids = data["kept_phase_ids_by_layer_head"]
            dropped_mask = data["dropped_mask_by_layer_head"]

            current_physical = _counter_from_values(old_phase_ids)
            layer_heads = int(kept_phase_ids.shape[0] * kept_phase_ids.shape[1])
            current_by_layer_head = Counter(
                {phase: count * layer_heads for phase, count in current_physical.items()}
            )
            kept_by_layer_head = _counter_from_values(kept_phase_ids.reshape(-1))
            dropped_by_layer_head = _phase_counts_from_mask(old_phase_ids, dropped_mask)

        keys = [
            "all",
            f"trigger:{event.get('trigger', 'unknown')}",
            f"sample:{_sample_id(event.get('session_id'))}",
        ]
        for key in keys:
            aggregates[key].add(
                current_physical=current_physical,
                current_by_layer_head=current_by_layer_head,
                kept_by_layer_head=kept_by_layer_head,
                dropped_by_layer_head=dropped_by_layer_head,
            )
    return dict(aggregates)


def _pct(part: int, total: int) -> str:
    if total <= 0:
        return "0.00%"
    return f"{part / total * 100:.2f}%"


def _format_phase_counter(counter: Counter[int]) -> str:
    total = sum(counter.values())
    return ", ".join(
        f"p{phase}={counter.get(phase, 0)} ({_pct(counter.get(phase, 0), total)})"
        for phase in PHASES
    )


def _format_keep_rates(agg: Aggregate) -> str:
    pieces = []
    for phase in PHASES:
        denom = agg.current_by_layer_head.get(phase, 0)
        kept = agg.kept_by_layer_head.get(phase, 0)
        pieces.append(f"p{phase}={_pct(kept, denom)}")
    return ", ".join(pieces)


def render_markdown(run_dirs: list[Path]) -> str:
    lines = [
        "# Stage-Q Trace Phase Stats",
        "",
        "统计对象：BFCL `multi_turn_base` first10 diagnose 的 Stage-Q + SnapKV local strong trace。",
        "",
        "说明：`current physical` 是 compact 前 cache 中各 phase 的物理 token 数；`kept/dropped layer-head` 按每个 layer/head 的选择展开计数，所以适合看 eviction 实际作用，但不是唯一 token 数。",
        "",
    ]
    for run_dir in run_dirs:
        aggregates = summarize_run(run_dir)
        all_agg = aggregates["all"]
        lines.extend(
            [
                f"## {run_dir.name}",
                "",
                f"- events: {all_agg.events}",
                f"- current physical: {_format_phase_counter(all_agg.current_physical)}",
                f"- kept layer-head: {_format_phase_counter(all_agg.kept_by_layer_head)}",
                f"- dropped layer-head: {_format_phase_counter(all_agg.dropped_by_layer_head)}",
                f"- keep rate by phase: {_format_keep_rates(all_agg)}",
                "",
                "| Split | Events | Current physical | Kept layer-head | Dropped layer-head | Keep rate |",
                "| --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for key in sorted(k for k in aggregates if k != "all"):
            agg = aggregates[key]
            lines.append(
                "| "
                + " | ".join(
                    [
                        key,
                        str(agg.events),
                        _format_phase_counter(agg.current_physical),
                        _format_phase_counter(agg.kept_by_layer_head),
                        _format_phase_counter(agg.dropped_by_layer_head),
                        _format_keep_rates(agg),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Stage-Q eviction trace phase stats.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    markdown = render_markdown(args.run_dirs)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown + "\n", encoding="utf-8")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
