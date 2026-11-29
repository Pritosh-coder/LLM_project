# MBPP dataset and cohort provenance

The final experiment used [`google-research-datasets/mbpp`](https://huggingface.co/datasets/google-research-datasets/mbpp), configuration `full`, revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. The official dataset card labels MBPP **CC BY 4.0**. Retain attribution to Google Research and Austin et al., *Program Synthesis with Large Language Models* (2021), when redistributing task text and tests. Original rights remain with their authors.

The saved [eligibility manifest](../results/final/manifests/dataset.json) records task IDs, split, entry point, compatibility, test assertions, and reference-code hashes. Exact training, validation, feasibility, and final test IDs are in the [training cohorts](../results/final/training/cohorts.json) and [final cohort](../results/final/benchmark/cohort.json). The [earlier 100-task exclusion](../results/final/benchmark/exclusion_manifest.json) is explicit. Final IDs are disjoint from all training/development IDs and that earlier benchmark.

Reconstruct original rows without a model download:

```python
from datasets import load_dataset
revision = '4bb6404fdc6cacfda99d4ac4205087b89d32030c'
splits = {name: load_dataset('google-research-datasets/mbpp', 'full',
                            split=name, revision=revision)
          for name in ('train', 'validation', 'calibration', 'test')}
```

`src/code_watermarking/overnight/core.py` and `src/code_watermarking/final_run/data.py` implement eligibility, entry-point extraction, canonical WASI checks, and seeded selection. `configs/final_trained.yaml` sets seed 42 and distinct offsets for pilot, main, selection, and benchmark generation. The saved manifest and IDs are authoritative; newly sampled tasks do not reproduce the final evaluation. No raw cache or model weights are committed.
