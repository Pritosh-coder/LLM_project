# Checkpoints

Keep local checkpoints in this ignored directory. Publish approved model artifacts to a private Hugging Face repository when ready. Record the repository ID, immutable revision, base model revision, configuration, and access requirements in the run manifest.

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

Attach the project's private SFT60 archive as a Kaggle input. The loader accepts the original ZIP or the extracted weights and report, and verifies the weights hash before loading. An immutable Hugging Face repository revision is pending. Follow the [GRPO runbook](../docs/experiments/grpo-mbpp-runbook.md) for the remaining inputs and commands.
