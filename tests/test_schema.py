from code_watermarking.robustness.base import get_transformations, identity
from code_watermarking.schema import GeneratedSample, read_jsonl, write_jsonl


def test_jsonl_round_trip(tmp_path):
    sample = GeneratedSample("MBPP/11", "green_red", 42, 1, "x = 1\n", "opencoder")
    path = tmp_path / "samples.jsonl"
    write_jsonl(path, [sample])
    assert GeneratedSample(**next(read_jsonl(path))) == sample


def test_registry_matches_config_names():
    names = {"black", "ruff", "variable_renaming", "comment_removal", "llm_refactoring"}
    assert names <= set(get_transformations())
    assert identity("x = 1", {}) == "x = 1"
