"""Load pinned HumanEval data as shared Task records."""

import re

from code_watermarking.schema import Task


def load_humaneval(
    dataset_id: str,
    split: str,
    *,
    revision: str,
    config: str | None = None,
    expected_count: int = 164,
) -> list[Task]:
    """Load and validate HumanEval rows without running their tests."""
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("HumanEval revision must be a full Hugging Face commit SHA")
    if type(expected_count) is not int or expected_count <= 0:
        raise ValueError("HumanEval expected_count must be a positive integer")

    try:
        from datasets import load_dataset
    except ModuleNotFoundError as error:
        if error.name != "datasets":
            raise
        raise RuntimeError('Install dataset tooling with pip install -e ".[research]"') from error

    rows = load_dataset(dataset_id, name=config, split=split, revision=revision)
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} HumanEval tasks, found {len(rows)}")

    tasks = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        fields = ("task_id", "prompt", "test", "entry_point")
        if any(not isinstance(row.get(field), str) or not row[field].strip() for field in fields):
            raise ValueError(f"HumanEval row {index} has missing or invalid required fields")
        task_id = row["task_id"]
        if task_id in seen:
            raise ValueError(f"Duplicate HumanEval task ID: {task_id}")
        seen.add(task_id)
        tasks.append(
            Task(
                task_id=task_id,
                dataset="humaneval",
                language="python",
                prompt=row["prompt"],
                tests=row["test"],
                entry_point=row["entry_point"],
            )
        )
    return tasks
