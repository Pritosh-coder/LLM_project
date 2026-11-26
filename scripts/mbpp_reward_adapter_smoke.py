import ast
import json
import sys
import zipfile


def check_for_task(task):
    """Build host assertions from the literal equality subset of pinned MBPP tests."""
    if task["test_setup_code"] or not task["test_list"]:
        raise ValueError("Expected task with standalone literal tests")
    entry = None
    statements = []
    for test in task["test_list"]:
        statements_in_test = ast.parse(test.strip()).body
        if len(statements_in_test) != 1 or not isinstance(statements_in_test[0], ast.Assert):
            raise ValueError("Expected one assertion")
        expr = statements_in_test[0].test
        if (not isinstance(expr, ast.Compare) or len(expr.ops) != 1
                or not isinstance(expr.ops[0], ast.Eq) or not isinstance(expr.left, ast.Call)
                or not isinstance(expr.left.func, ast.Name) or expr.left.keywords):
            raise ValueError("Expected direct function call compared with a literal")
        if entry is None:
            entry = expr.left.func.id
        if entry != expr.left.func.id:
            raise ValueError("Expected one entry point per task")
        args = [ast.literal_eval(value) for value in expr.left.args]
        expected = ast.literal_eval(expr.comparators[0])
        call = ", ".join(repr(value) for value in args)
        statements.append(f"    assert candidate({call}) == {expected!r}")
    return entry, "def check(candidate):\n" + "\n".join(statements) + "\n"


def load_tasks(archive):
    with zipfile.ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
    if (manifest["split"] != "train" or manifest["revision"] !=
            "4bb6404fdc6cacfda99d4ac4205087b89d32030c"):
        raise ValueError("Expected pinned MBPP train manifest")
    tasks = []
    for task in manifest["tasks"]:
        try:
            entry, tests = check_for_task(task)
        except (ValueError, SyntaxError):
            continue
        tasks.append((task["task_id"], entry, tests))
        if len(tasks) == 10:
            break
    if len(tasks) != 10:
        raise ValueError("Expected ten compatible tasks")
    return tasks


def main(archive, image):
    from code_watermarking.evaluation.humaneval_grader import evaluate_humaneval
    from code_watermarking.utils.humaneval_transport import CandidateTransportError

    tasks = load_tasks(archive)
    checks = [("correct", "def f(x): return x + 1", True),
              ("wrong", "def f(x): return x", False),
              ("early_exit", "raise SystemExit(0)", False)]
    for name, source, expected in checks:
        try:
            passed = evaluate_humaneval(source, "def check(f):\n    assert f(1) == 2", "f",
                                        image_path=image)
        except CandidateTransportError:
            if name != "early_exit":
                raise
            passed = False
        if passed != expected:
            raise RuntimeError(f"Unexpected result for {name}")
        print(name, "PASS", flush=True)
    for task, entry, tests in tasks:
        compile(tests, f"<MBPP/{task}>", "exec", optimize=0)
        print(f"MBPP/{task} {entry} host assertions ready", flush=True)
    print("MBPP_REWARD_ADAPTER_SMOKE 3/3; TASKS_READY 10/10", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
