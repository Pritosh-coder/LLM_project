from pathlib import Path
from runpy import run_path


def test_batch_renaming_preserves_reassigned_parameter():
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_attack_batch.py"
    transform = run_path(str(script))["_transform_body"]
    prompt = 'def first(numbers):\n    """Return the smallest number."""\n'
    body = "    numbers = sorted(numbers)\n    smallest = numbers[0]\n    return smallest\n"

    result = transform(body, "variable_renaming", 0, prompt=prompt)

    assert result == "    numbers = sorted(numbers)\n    v0 = numbers[0]\n    return v0\n"
