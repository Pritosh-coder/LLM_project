#!/bin/bash
# LLM-paraphrase attack on the OpenCoder/HumanEval test tasks (Llama-3.1-8B-Instruct, 4-bit MLX),
# then score the paraphrased code as attack "llm_paraphrase"; finally add prompt-free EWD scores. Needs .venv-mlx (pip install mlx-lm==0.32.2).
set -e
cd "$(dirname "$0")/../.."
D=results/main/generations
OUT=results/main/paraphrase
SOURCES="$D/unwatermarked.jsonl $D/green_red_d2.jsonl $D/sweet_d2_t0.6.jsonl $D/sweet_d3_t0.6.jsonl $D/sweet_d3_t0.6_uni.jsonl"
.venv-mlx/bin/python scripts/main_experiment/paraphrase.py --rows results/main/rows.json \
  --tasks results/main/test_tasks.json --files $SOURCES --human --out $OUT
.venv/bin/python scripts/main_experiment/score.py --lite --label-attack llm_paraphrase \
  --files $OUT/*.jsonl --out results/main/scores_paraphrase.jsonl
# Prompt-free EWD scores for the original setting (new settings get them from --lite).
.venv/bin/python scripts/main_experiment/score.py --prompt-free-only --human \
  --files $SOURCES --out results/main/scores_promptfree.jsonl
.venv/bin/python scripts/main_experiment/score.py --prompt-free-only --label-attack llm_paraphrase \
  --files $OUT/*.jsonl --out results/main/scores_promptfree.jsonl
echo PARAPHRASE_DONE
