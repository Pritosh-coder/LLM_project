# Reproduce the MBPP GRPO pilot

The [experiment report](codetracer-experiment-report.md) distinguishes the two-batch pilot, the fixed-bias comparison and the learning-rate sensitivity run. The scripts here capture those protocols. GPU- and version-sensitive sampling can affect exact token sequences.

## Inputs and environment

- Use a Kaggle GPU notebook with Internet access and a checkout or private dataset containing the repository source. Run commands from that checkout.
- Install `ruff==0.11.13` in the Python environment used to launch the scripts. The recorded final Kaggle environment used PyTorch 2.11.0+cu130 and Transformers 5.20.2 on Tesla T4. Keep the Kaggle runtime when reproducing those runs.
- Download the [public SFT60 checkpoint ZIP](https://huggingface.co/Pritosh1/codetracer-checkpoints/resolve/ee67f5b17e9bec380501455ef18d01188e384e2d/codetracer_sft60_checkpoint.zip?download=true) and attach it as a Kaggle input. The loader also accepts the extracted pair `sft60_training_report.json` and `pytorch_model.bin`. It verifies checkpoint and upstream model source hashes. See the [SFT60 artifact record](../../checkpoints/README.md#codetracer-sft60-checkpoint) for checksums and provenance. Base model and MBPP revisions are pinned in the rollout script.
- For training grading, supply the project's original `mbpp_reward_generation_20.zip`. The scorer checks the trusted manifest SHA-256 and accepts its literal equality tests for the ten training tasks.
- Use an IIT Delhi PBS compute allocation and the approved Apptainer Python 3.11 SIF. Add the checked-out repository's `src` directory to `PYTHONPATH`. Keep assertions enabled and use the project grader for functional verdicts.

## Training and learning-rate sweep

On Kaggle, generate the initial policy's 40 rollouts.

```sh
python scripts/grpo_mbpp_rollouts.py
```

Transfer the printed rollout ZIP to HPC. Grade the candidates in the isolated worker and transfer the resulting JSONL back for the policy update. The optimizer runs on a CPU with NumPy installed.

```sh
PYTHONPATH=src python scripts/score_grpo_mbpp10.py mbpp_reward_generation_20.zip \
  grpo_mbpp10_rollouts.zip /path/to/python311.sif batch1_grades.jsonl
python scripts/update_grpo_mbpp10.py grpo_mbpp10_rollouts.zip batch1_grades.jsonl batch1_update
```

Attach or upload the resulting `batch1_update/policy.json` privately. Generate the 80 batch-two rollouts using that checkpoint, grade them using the same HPC scorer, then run the default update and learning-rate sweep. Use fresh output directory names.

```sh
python scripts/grpo_mbpp_rollouts.py --policy /path/to/batch1_update/policy.json
PYTHONPATH=src python scripts/score_grpo_mbpp10.py mbpp_reward_generation_20.zip \
  grpo_mbpp_batch2_rollouts.zip /path/to/python311.sif batch2_grades.jsonl
python scripts/update_grpo_mbpp_batch2.py grpo_mbpp_batch2_rollouts.zip batch2_grades.jsonl \
  batch1_update/policy.json batch2_update
python scripts/sweep_grpo_batch2_lr.py grpo_mbpp_batch2_rollouts.zip batch2_grades.jsonl \
  batch1_update/policy.json batch2_sweep
```

## Held-out evaluation

The [cohort configuration](../../configs/grpo_mbpp_cohorts.json) records the exact task IDs, seed offsets and arms from each 40-task MBPP test comparison. The final policy JSON files are available from the [public checkpoint record](../../checkpoints/README.md#public-hugging-face-downloads). Run the following stages on Kaggle.

```sh
python scripts/grpo_mbpp_compare.py policy --config configs/grpo_mbpp_cohorts.json \
  --current /path/to/batch2_update/policy.json
python scripts/grpo_mbpp_compare.py fixed --config configs/grpo_mbpp_cohorts.json
python scripts/grpo_mbpp_compare.py lr --config configs/grpo_mbpp_cohorts.json \
  --current /path/to/batch2_update/policy.json --larger-update /path/to/batch2_sweep/policy.json
```

Copy the printed ZIPs to HPC. Run the scorer on your experiment archives from the pinned dataset. Its test adapter constructs host checks from literal equality assertions and sends candidate code to the isolated worker.

```sh
PYTHONPATH=src python scripts/score_grpo_mbpp_eval.py grpo_mbpp_lr_results.zip \
  /path/to/python311.sif lr_grades.jsonl
python scripts/summarize_grpo_mbpp_eval.py grpo_mbpp_lr_results.zip lr_grades.jsonl
```

Join verdicts to the original and Ruff source hashes before reporting scores. Include unresolved generations in the Pass@1 denominator. Compute functional retention on original passes. Report mean Z-score change using scorable matched pairs and list the number of contributing pairs. The [final comparison](grpo-mbpp-lr-test40.md) gives the recorded results and artifact hashes.
