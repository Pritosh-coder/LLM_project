# Reproducibility

Record the Git commit, model and tokenizer revisions, dataset IDs and revisions, split/task IDs, resolved package versions, seeds, hardware, generation settings, and sandbox image digest. Preserve a configuration snapshot and artifact checksums. Record a key identifier rather than the watermark key. Capture model and library seeds when adding training. Keep generated artifacts outside Git and archive approved artifacts with appropriate access controls.

The [MBPP GRPO runbook](experiments/grpo-mbpp-runbook.md) records the pinned runtime inputs, training steps, held-out cohorts and scoring commands. The [experiment report](experiments/codetracer-experiment-report.md) links the recorded metrics and their artifact hashes.
