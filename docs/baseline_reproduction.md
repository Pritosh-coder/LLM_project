# Baseline reproduction

Use the [pinned CodeTracer source](https://github.com/TimeLovercc/CodeTracer/tree/b36003c1bfd4250127561a1f6f94e7240827a7c0) and the OpenCoder, HumanEval, and MBPP revisions in `configs/`. These pins identify the inputs selected for this project. Exact paper-era input revisions still need confirmation.

## First smoke run

Use a fixed set of 20 HumanEval tasks and record the task IDs. Run unwatermarked OpenCoder, Green-Red, and SWEET once generation and detection are wired. Keep execution-backed correctness disabled until the isolated execution backend is available. Use the same model, prompt formatting, sampling settings, and task IDs across methods.

The upstream README gives a local trained policy path and the upstream GitHub releases page lists no releases. A public trained CodeTracer policy checkpoint could not be verified. Defer the CodeTracer arm until a verified release with an immutable revision or a reproducible team-trained checkpoint is available.

## Decoding differences

| Parameter | Pinned upstream HumanEval example | Project baseline template |
| --- | --- | --- |
| Temperature | 0.2 | 0.8 |
| Length setting | `max_length: 2048` | `max_new_tokens: 512` |
| Samples per task | 20 | Unspecified |

A total-length setting and a new-token budget use different counting rules. Record the effective settings and sampling count before making parity claims. Verify prompt formatting, tokenizer behavior, detector parameters, and scoring against the pinned upstream checkout. Treat Qwen2.5-Coder as a separate comparison run.

Sources: [upstream evaluation README](https://github.com/TimeLovercc/CodeTracer/blob/b36003c1bfd4250127561a1f6f94e7240827a7c0/README.md), [evaluation script](https://github.com/TimeLovercc/CodeTracer/blob/b36003c1bfd4250127561a1f6f94e7240827a7c0/scripts/run_eval.py), [upstream releases](https://github.com/TimeLovercc/CodeTracer/releases).
