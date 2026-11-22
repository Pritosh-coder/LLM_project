import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from code_watermarking.datasets.humaneval import load_humaneval
from code_watermarking.schema import Task, read_jsonl
from scripts.download_datasets import main

REVISION = "a" * 40
DATASET = "openai/openai_humaneval"
ROW = {
    "task_id": "HumanEval/0",
    "prompt": "def example():\n    ",
    "test": "def check(candidate):\n    assert candidate() == 1\n",
    "entry_point": "example",
}


@pytest.fixture
def fetch(monkeypatch):
    hub = ModuleType("datasets")
    hub.load_dataset = Mock(return_value=[ROW])
    monkeypatch.setitem(sys.modules, "datasets", hub)
    return hub.load_dataset


def test_loads_pinned_split_and_preserves_source(fetch):
    tasks = load_humaneval(DATASET, "test", revision=REVISION, config="human", expected_count=1)

    fetch.assert_called_once_with(DATASET, name="human", split="test", revision=REVISION)
    assert tasks == [Task("HumanEval/0", "humaneval", "python", ROW["prompt"], ROW["test"], "example")]


def test_rejects_mutable_revision(fetch):
    with pytest.raises(ValueError, match="full Hugging Face commit SHA"):
        load_humaneval(DATASET, "test", revision="main")
    fetch.assert_not_called()


def test_rejects_count_mismatch(fetch):
    with pytest.raises(ValueError, match="Expected 164 HumanEval tasks, found 1"):
        load_humaneval(DATASET, "test", revision=REVISION)


def test_rejects_duplicate_ids(fetch):
    fetch.return_value = [ROW, ROW]
    with pytest.raises(ValueError, match="Duplicate HumanEval task ID"):
        load_humaneval(DATASET, "test", revision=REVISION, expected_count=2)


def test_rejects_missing_fields(fetch):
    fetch.return_value = [{"task_id": "HumanEval/0"}]
    with pytest.raises(ValueError, match="missing or invalid required fields"):
        load_humaneval(DATASET, "test", revision=REVISION, expected_count=1)


def test_cli_exports_validated_tasks(fetch, monkeypatch, tmp_path: Path):
    config = tmp_path / "evaluation.yaml"
    config.write_text(
        "datasets:\n"
        "  humaneval:\n"
        f"    id: {DATASET}\n"
        "    split: test\n"
        f"    revision: '{REVISION}'\n"
        "    config: openai_humaneval\n"
        "    expected_count: 1\n",
        encoding="utf-8",
    )
    output = tmp_path / "processed" / "humaneval.jsonl"
    monkeypatch.setattr(sys, "argv", ["download_datasets.py", "--config", str(config),
                                      "--output", str(output)])

    main()

    fetch.assert_called_once_with(DATASET, name="openai_humaneval", split="test", revision=REVISION)
    assert list(read_jsonl(output)) == [
        {
            "task_id": ROW["task_id"],
            "dataset": "humaneval",
            "language": "python",
            "prompt": ROW["prompt"],
            "tests": ROW["test"],
            "entry_point": ROW["entry_point"],
        }
    ]
