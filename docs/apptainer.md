# Apptainer execution backend

Configure callers explicitly with `execution_backend="apptainer"` and `image_path="/absolute/path/python311.sif"`. Run inside a Linux PBS compute allocation with Apptainer and GNU timeout on PATH. With no backend selected, the previous disabled default still raises NotImplementedError.

```python
from code_watermarking.evaluation.functional_correctness import evaluate_correctness

result = evaluate_correctness(
    "def add(a, b):\n    return a + b",
    "assert add(2, 3) == 5",
    language="python",
    execution_backend="apptainer",
    image_path="/absolute/path/python311.sif",
)
assert result["passed"]
```

The backend returns passed, status and stderr. Status is pass, fail, timeout, killed, cpu_limit or error. Candidate stdout and stderr are discarded by the supervisor to limit output growth. Infrastructure failures return error. Use the vetted Python 3.11 SIF used for the HPC experiments.

## Execution restrictions

The container uses containall, cleanenv, no-home, disabled host filesystem binds, and a separate network namespace with network none. Python runs isolated with bytecode writes disabled. Each candidate has 256 MiB virtual-memory, four-second CPU, zero child-process, zero file-growth and 32-file-descriptor limits. The inner wall limit is 12 seconds, with a 60-second container-launch envelope and a 70-second host wait.

The direct-exit patch intercepts os._exit, posix._exit and sys.exit. Trusted bootstrap completion uses its previously saved exit callable. The candidate and tests still share a Python interpreter. Introspection, native-library access or manipulation of assertions and grading state require further adversarial review. Treat this as an experimental execution backend with demonstrated isolation checks and limited exit regressions. Review trusted test inputs and image contents before use.

## Verified precursor and integration validation

The standalone patched runner produced the expected six regression outcomes on IIT Delhi HPC. The 164 HumanEval canonical tasks all passed. These results validate the standalone precursor. Rerun the checks through the integrated evaluate_correctness entry point before declaring repository backend validation complete.

- Canonical records: functional_results_7c3c17e847a6.jsonl, SHA-256 5c660604fa5fd2ae38452c0948fbc14dba99b583a32bad3479dfacab1817012b.
- Exit regression records: functional_results_be682e3364ce.jsonl, SHA-256 4457ea9c11a320a9f1a97fa4a1e0b110cdc3de09bba99097f1bb2a68dbe74583.
- Both artifacts were downloaded from the HPC run directories and verified locally.
- Local protocol unit tests use mocked launchers. They exercise disabled defaults, empty-test rejection and validated result parsing.
