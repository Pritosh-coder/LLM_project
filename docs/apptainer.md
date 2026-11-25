# Apptainer execution backend

The draft backend accepts only trusted reference programs. Configure callers explicitly with `trusted_source=True`, `execution_backend="apptainer"` and `image_path="/absolute/path/python311.sif"`. Leave `trusted_source` at its default for generated code and GRPO rewards. The backend refuses those requests before launching a container. Run inside a Linux PBS compute allocation with Apptainer and GNU timeout on PATH. With no backend selected, the previous disabled default still raises NotImplementedError.

```python
from code_watermarking.evaluation.functional_correctness import evaluate_correctness

result = evaluate_correctness(
    "def add(a, b):\n    return a + b",
    "assert add(2, 3) == 5",
    language="python",
    execution_backend="apptainer",
    trusted_source=True,
    image_path="/absolute/path/python311.sif",
)
assert result["passed"]
```

The backend returns passed, status and stderr. Status is pass, fail, timeout, killed, cpu_limit or error. Candidate stdout and stderr are discarded by the supervisor to limit output growth. Infrastructure failures return error. Use the vetted Python 3.11 SIF used for the HPC experiments.

## Execution restrictions

The container uses containall, cleanenv, no-home, disabled host filesystem binds, and a separate network namespace with network none. Python runs isolated with bytecode writes disabled. Each candidate has 256 MiB virtual-memory, four-second CPU, zero child-process, zero file-growth and 32-file-descriptor limits. The inner wall limit is 12 seconds, with a 60-second container-launch envelope and a 70-second host wait.

The direct-exit patch intercepts os._exit, posix._exit and sys.exit. Trusted bootstrap completion uses its previously saved exit callable. The candidate and tests still share a Python interpreter. Introspection, native-library access or manipulation of assertions and grading state require further adversarial review. Treat this as an experimental execution backend with demonstrated isolation checks and limited exit regressions. Review trusted test inputs and image contents before use.

## Verified precursor and integration validation

The standalone patched runner produced the expected six regression outcomes on IIT Delhi HPC. The 164 HumanEval canonical tasks all passed. The integrated evaluate_correctness entry point was subsequently validated on the same six regression cases and 164 canonical tasks. All 170 outcomes matched their expectations. This validates direct-exit handling and canonical compatibility for the tested configuration; the adversarial grading limitations above remain applicable.

- Canonical records: functional_results_7c3c17e847a6.jsonl, SHA-256 5c660604fa5fd2ae38452c0948fbc14dba99b583a32bad3479dfacab1817012b.
- Exit regression records: functional_results_be682e3364ce.jsonl, SHA-256 4457ea9c11a320a9f1a97fa4a1e0b110cdc3de09bba99097f1bb2a68dbe74583.
- Both artifacts were downloaded from the HPC run directories and verified locally.
- Local protocol unit tests use mocked launchers. They exercise disabled defaults, empty-test rejection and validated result parsing.


## Verdict integrity blocker

A follow-up HPC check confirmed that a candidate can terminate before the assertions run and still receive a passing verdict. The expected result was `passed: false`. The integrated backend returned `passed: true`. The 170 earlier checks cover canonical compatibility and the listed direct-exit cases.

Keep this PR in draft. Before using this backend for untrusted evaluations or GRPO rewards, move the verdict decision into a trusted grader outside the candidate process. Candidate exit status alone must never authorize a pass. The grader should compare data-only results against trusted expectations and fail closed on missing or malformed results. Revalidate canonical cases and early-termination behavior on HPC after implementing that boundary.

## Integrated HPC artifact

The integrated run used Python 3.10.13 on the PBS compute host and the vetted Python 3.11 SIF. The tested backend code came from commit 026251ea7e4af063513933139c34edf920d6eb9e. Module blob hashes were verified before import.

The result artifact is integrated_validation170.jsonl, SHA-256 ccf7821a2b20786d0e8290bf6f7f6c80ef70e149f87a216a01d3314ea07669d5. Its HPC path is /home/bird/mtech/jrb252025/integrated-backend-sjb9fiz_/integrated_validation170.jsonl. Each record includes the SHA-256 of the submitted program, expected status, actual status and passed flag.

Local verification confirmed 170 records, exactly one per expected case, 164 canonical passes, and the six regression outcomes (one pass, four failures and one timeout). Every passed flag agreed with its expected status.


## Separate HumanEval grader

The experimental HumanEval path uses `evaluate_humaneval(source, tests, entry_point, image_path=...)`. Supply official benchmark test code and, for tasks with prompt helpers, pass the official prompt separately as `trusted_prompt`. Both execute in the host grader. Candidate source goes only to the worker. A test that uses the entry point by name calls the same worker proxy as `candidate(...)`. This preserves the three self-comparisons and the four fixed-answer checks in HumanEval/33. The host runs its `check(candidate)` harness against a proxy. Apptainer runs only the candidate and receives one call at a time. The worker never receives the assertions or the expected answers. The proxy accepts only bounded data frames for the current request. Missing replies, wrong request IDs, invalid data and timeouts cannot produce a pass. The worker is limited to one task and is stopped when grading ends.

The protocol preserves built-in Python data types including tuples, lists and dictionaries. It sends copies of values across the process boundary. Tasks that depend on object identity, mutation of arguments in the grader, or arbitrary objects need separate support. The older `evaluate_correctness` interface remains restricted to explicitly trusted reference programs.

Prepare the reference input on a machine with network access and PyArrow installed:

```bash
PYTHONPATH=src python scripts/validate_humaneval_worker.py prepare --output humaneval164-reference.jsonl
```

Transfer that file and this checkout to HPC. On a Linux PBS compute allocation:

```bash
module load apps/apptainer/1.4.0
PYTHONPATH=src python3 scripts/validate_humaneval_worker.py run \
  --image "$HOME/codetracer-image.YCeAQe/python311.sif" \
  --canonical-jsonl "$HOME/humaneval164-reference.jsonl" \
  --output "$HOME/humaneval164-worker-validation.jsonl"
```

The CLI opens a new results file, runs five smoke cases, and starts canonical validation only when all five match. Review `SMOKE 5/5` and the final `CANONICAL` count. The CLI verifies the pinned reference contents before starting a worker. Repeat `--task HumanEval/N` to select a subset after validation.

The first HPC run with the corrected launcher passed all five smoke checks and 160/164 canonical cases. HumanEval/32, /38 and /50 require prompt helpers in the trusted check namespace. HumanEval/33 references the candidate by its entry-point name. Full HPC validation with these bindings is pending. The earlier 170 results apply to the predecessor backend.
