# Dataset preparation

Use the model-independent dataset settings in `configs/training.yaml` and `configs/evaluation.yaml`. Pin source revisions, validate counts and task IDs, and audit train/test overlap before training. Keep downloads under `raw/` and normalized records under `processed/`. Keep only tiny, synthetic or redistribution-approved examples in `samples/`.

The download command is a placeholder. Check the source documentation and applicable terms before using the benchmark data. Record any exclusions and their rationale.
