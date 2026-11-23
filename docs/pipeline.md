# Pipeline flow

This page shows how data moves through the project, which file each stage reads and writes, and who owns it. The record types are defined in [`src/code_watermarking/schema.py`](../src/code_watermarking/schema.py). Metric definitions are in [metrics.md](metrics.md).

## End-to-end flow

```mermaid
flowchart LR
    HF[(Hugging Face<br/>HumanEval / MBPP /<br/>HumanEvalPack)] -->|download_datasets.py| T[tasks.jsonl<br/>Task]
    T -->|generate_code.py<br/>method × seed| G[samples.jsonl<br/>GeneratedSample]
    G -->|evaluate_functionality.py<br/>sandbox| F[functionality.jsonl<br/>pass / syntax]
    G -->|evaluate_robustness.py| X[transformed.jsonl<br/>TransformedSample]
    X -->|detect_watermark.py| D[detections.jsonl<br/>DetectionResult]
    D --> M[metrics tables<br/>results/tables]
    F --> M
    M --> R[report figures<br/>results/figures]

    K{{shared key +<br/>green_tokens}} -.-> G
    K -.-> D
```

| # | Stage | Command | Reads | Writes | Owner |
| --- | --- | --- | --- | --- | --- |
| 1 | Data | `scripts/download_datasets.py` | HF datasets (pinned revisions) | `data/processed/<dataset>.jsonl` (`Task`) | Pritosh |
| 2 | Generation | `scripts/generate_code.py --method <m>` | `Task` | `GeneratedSample` | Uthith |
| 3 | Functionality | `scripts/evaluate_functionality.py` | `GeneratedSample` + task tests | pass/fail, syntax validity | Pritosh |
| 4 | Robustness | `scripts/evaluate_attack_batch.py` | Saved HumanEval generation manifest and completions | `results.jsonl`, `summary.json`, verified ZIP | Uthith |
| 5 | Detection | `scripts/detect_watermark.py` | `TransformedSample` | `DetectionResult` | Pritosh |
| 6 | Metrics | `scripts/run_baseline.py`, `scripts/run_ablations.py` | functionality + detections | `results/tables/*.csv`, `results/figures/*` | Pritosh |
| 7 | Training | `scripts/train_policy.py` | `Task` (MBPP train) + reward signals | checkpoint in `checkpoints/`, then Hugging Face | Uthith |

Run every stage on the **20-task smoke set first**. Run the full benchmark only once the smoke run gives sensible numbers (see the sanity checks below).

## Methods compared

Each method is one value of `GeneratedSample.method`, generated with the same model, prompts, decoding settings, task IDs and seeds.

| Method | `label` | What it is | Status |
| --- | --- | --- | --- |
| `unwatermarked` | 0 | Plain decoding; the negative class for detection and the functionality reference | Needed first |
| `human` | 0 | Canonical/reference solutions from the dataset; a second negative class | Free, from the dataset |
| `green_red` | 1 | Kirchenbauer et al.: bias δ on a keyed green list at every step | Week 2 |
| `sweet` | 1 | Green-Red only where token entropy > threshold; detection skips low-entropy tokens | Week 3 |
| `code_tracer` | 1 | Learned policy (GRPO) chooses where and how to watermark | Deferred: no public checkpoint (see [baseline_reproduction.md](baseline_reproduction.md)); train our own |
| `proposed` | 1 | Our method, e.g. CodeTracer + refactoring-robustness reward | Week 5 |

## Robustness flow

Each watermarked **and** unwatermarked sample goes through every transformation. Negatives must be transformed too; otherwise AUROC after the attack compares transformed positives with untransformed negatives, which is not a fair test.

```mermaid
flowchart LR
    S[GeneratedSample] --> I[identity]
    S --> B[black]
    S --> RF[ruff format]
    S --> C[comment_removal]
    S --> V[variable_renaming]
    S --> L[llm_refactoring]
    I & B & RF & C & V & L --> D[detect] --> P[paired before/after metrics]
```

A failed transformation stays in the file with `status="failed"` and is reported as a failure rate.

## Training flow (CodeTracer-style GRPO)

```mermaid
flowchart TD
    P[MBPP-train prompt] --> R[sample G=8 rollouts<br/>from policy-guided generation]
    R --> C[correctness reward<br/>unit tests in sandbox]
    R --> Z[detectability reward<br/>z-score of rollout]
    R --> RB[robustness reward<br/>z-score after random transform]
    C & Z & RB --> W[weighted_reward<br/>configs/training.yaml]
    W --> A[group-relative advantage] --> U[policy update<br/>clip 0.2, KL 0.01]
    U --> P
```

The robustness reward is the proposed extension. Log every reward component separately so the ablations can switch each one off.

## Shared detection interface

Generation and detection must compute the **same** green list. Both call `watermark/green_red.py::green_tokens(context, vocab_size, key=..., fraction=...)` with:

| Setting | Where | Value |
| --- | --- | --- |
| Tokenizer | `configs/models/*.yaml` | same `model_id` + `revision` as generation |
| `green_fraction` (γ) | `configs/watermark.yaml` | 0.5 |
| `logit_bias` (δ) | `configs/watermark.yaml` | 2.0 |
| `context_width` | `configs/watermark.yaml` | 1 (previous token) |
| Key | env `CODE_WATERMARK_KEY` | never committed; record only a key ID |
| `entropy_threshold` | `configs/watermark.yaml` | SWEET only |

## Sanity checks before trusting any number

1. Detector on `unwatermarked` and `human` code: mean z ≈ 0, with about 5% above 1.64.
2. Detector on `green_red` with δ = 2: median z well above 4 on 100+ token outputs.
3. `identity` transform gives exactly the same z as no transform.
4. Each transform keeps `ast.parse` validity, and keeps pass@1 for renaming and formatting.
5. Same seed ⇒ same generated text, end to end.

If any check fails, fix it before scaling up, and record the failure in the report.

## Where outputs go

```
data/processed/            Task JSONL (not committed)
experiments/0X_<stage>/<run_name>/
    config_snapshot.yaml   resolved configs
    manifest.json          git commit, model/dataset revisions, seed, GPU, pip freeze
    samples.jsonl  transformed.jsonl  detections.jsonl  functionality.jsonl
results/tables/            CSVs that feed the report
results/figures/           plots that feed the report
checkpoints/               local only; push approved ones to Hugging Face
```
