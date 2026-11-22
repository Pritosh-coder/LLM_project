"""Shared record types passed between the team's pipeline stages.

Every stage reads and writes these records as JSON Lines (one ``asdict(record)``
per line). Agree on a change here before changing producers or consumers.

    datasets  ->  Task
    generation  ->  GeneratedSample        (owner: generation / training)
    robustness  ->  TransformedSample      (owner: robustness)
    detection  ->  DetectionResult         (owner: detection)
    evaluation  ->  metrics tables          (owner: metrics)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


@dataclass
class Task:
    """One normalized benchmark problem."""

    task_id: str  # e.g. "HumanEval/0", "MBPP/11"
    dataset: str  # "humaneval" | "mbpp" | "humanevalpack-<lang>"
    language: str  # "python" | "java" | "js"
    prompt: str
    tests: str
    entry_point: str | None = None


@dataclass
class GeneratedSample:
    """One completion for one task under one method and seed.

    ``label`` is 1 for watermarked output and 0 for an unwatermarked or human
    control. Pair samples across methods by ``(task_id, seed)``.
    """

    task_id: str
    method: str  # "unwatermarked" | "green_red" | "sweet" | "code_tracer" | ...
    seed: int
    label: int
    code: str
    model_id: str
    model_revision: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TransformedSample:
    """A GeneratedSample after one robustness transformation.

    ``status`` is "ok" or "failed". A failed transformation keeps ``code`` as
    None and is counted, never silently dropped.
    """

    task_id: str
    method: str
    seed: int
    label: int
    transformation: str  # "identity" | "black" | "ruff" | "variable_renaming" | ...
    status: str
    code: str | None
    syntax_valid: bool | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectionResult:
    """Detector output for one (possibly transformed) sample."""

    task_id: str
    method: str
    seed: int
    label: int
    transformation: str
    z_score: float | None
    green_count: int
    scored_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    """Write dataclass records (or plain dicts) as JSON Lines."""
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            row = record if isinstance(record, dict) else asdict(record)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per non-empty line."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)
