# Checkpoints

## Final adaptive SWEET checkpoints

The [research checkpoint repository](https://huggingface.co/uthith/adaptive-sweet-grpo/tree/main) contains `baselines/watermark_checkpoints.zip` (historical CodeTracer SFT/GRPO) and `adaptive/evaluation_final_checkpoints.zip` (initial, pilot, main, and selected adaptive policy states). The final method loads `checkpoints/selected/state.pt` from the adaptive archive. The repository may be private; use standard Hugging Face login or `HF_TOKEN`. `scripts/download_research_checkpoints.py` verifies the recorded archive SHA-256 and internal manifests. The baseline ZIP SHA-256 is `1e5bdc715691e4d27f4037a8303f45d6a568941f3b22ec03b156eeafd75598fb`; the adaptive ZIP SHA-256 is `e2287a379c5e82abf56717f0306cacd069fa575c158ebf301c93d424b90ec19b`. These hashes were measured from the local successful exports; private Hub bytes could not be independently fetched without account access.


Keep local checkpoints in this ignored directory. The released checkpoints are hosted on Hugging Face. Record the repository ID, immutable revision, base model revision, configuration, and access requirements in the run manifest.

## CodeTracer SFT60 checkpoint

This checkpoint supplies the frozen CodeTracer head used by the OpenCoder generation and MBPP GRPO experiments. It was trained on 48 MBPP train tasks and validated on 12 additional tasks from the same split. The training run selected epoch 3 by validation loss. The report records validation loss 3.831759 and a successful reload comparison.

| Field | Value |
| --- | --- |
| Base model | `infly/OpenCoder-1.5B-Instruct` |
| Base model revision | `6d857a7e2ea67aa49af9deb80bad1eb460246b9d` |
| Upstream CodeTracer commit | `b36003c1bfd4250127561a1f6f94e7240827a7c0` |
| Training seed | 42 |
| Context width | 2 |
| Vocabulary size | 96640 |
| Weights file size | 471,958,065 bytes |

### Artifact checksums

| File | SHA-256 |
| --- | --- |
| `codetracer_sft60_checkpoint.zip` | `21af8dddda6230b40cb552e82935599810918aa3eba704d608aef6ea9a1df31b` |
| `pytorch_model.bin` | `398b5c791cac79db554dab4094db720760fc8fdc2e03570c7921042a00959ca9` |
| `sft60_training_report.json` | `36068dd45bc049067d49727705b76c98046c07f241a4438917c6b45750e3efef` |

Download the SFT60 archive and attach it as a Kaggle input. The loader accepts the original ZIP or the extracted weights and report, and verifies the weights hash before loading. The pinned archive is publicly downloadable. Follow the [GRPO runbook](../docs/experiments/grpo-mbpp-runbook.md) for the remaining inputs and commands.

## Public Hugging Face downloads

- Repository ID `Pritosh1/codetracer-checkpoints`
- Immutable revision `ee67f5b17e9bec380501455ef18d01188e384e2d`
- Download access is public. [Files at the recorded revision](https://huggingface.co/Pritosh1/codetracer-checkpoints/tree/ee67f5b17e9bec380501455ef18d01188e384e2d)

| File | Role | SHA-256 |
| --- | --- | --- |
| [`codetracer_sft60_checkpoint.zip`](https://huggingface.co/Pritosh1/codetracer-checkpoints/resolve/ee67f5b17e9bec380501455ef18d01188e384e2d/codetracer_sft60_checkpoint.zip?download=true) | Frozen CodeTracer head and SFT training report | `21af8dddda6230b40cb552e82935599810918aa3eba704d608aef6ea9a1df31b` |
| [`grpo_mbpp_batch2_policy.json`](https://huggingface.co/Pritosh1/codetracer-checkpoints/resolve/ee67f5b17e9bec380501455ef18d01188e384e2d/grpo_mbpp_batch2_policy.json?download=true) | Current GRPO checkpoint | `b9993692a556eefbc2dd5c72b1e034cee6f927ce71d614c6b00d475a9ad4f1b0` |
| [`grpo_mbpp_larger_update_policy.json`](https://huggingface.co/Pritosh1/codetracer-checkpoints/resolve/ee67f5b17e9bec380501455ef18d01188e384e2d/grpo_mbpp_larger_update_policy.json?download=true) | Larger-update GRPO checkpoint | `ab3bed49337b7f92fe7869bc27e3330cc9715b517c20aec96a0b6459bf03e984` |

## Final adaptive SWEET pipeline

The final launcher can restore the historical states from the original Kaggle checkpoint output or `watermark_checkpoints.zip` through `--archive`. Keep that 2.641 GB archive outside Git. It exports new adaptive policy states separately as `final_checkpoints.zip`, with hashes and provenance. Preserve initial, pilot, best, latest, and selected states independently. The frozen OpenCoder weights also remain external, pinned by model and tokenizer revision. See the [final experiment runbook](../FINAL_EXPERIMENTS_README.md).
