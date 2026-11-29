#!/bin/bash
# Generate and score the five core arms for one model/benchmark setting.
#   scripts/main_experiment/run_setting.sh qwen-humaneval
# Settings: opencoder-mbpp | qwen-humaneval | qwen-mbpp (opencoder-humaneval is the
# original run, see run_stage1.sh / run_stage2.sh / finish.sh).
# tau = 0.6 is frozen from the OpenCoder/HumanEval validation sweep (not re-tuned).
set -e
cd "$(dirname "$0")/../.."
export CWM_SETTING=$1
PY=.venv/bin/python
G="scripts/main_experiment/generate.py --split all --batch-size 8"
OUT=results/main_${CWM_SETTING//-/_}
D=$OUT/generations
$PY $G --arm unwatermarked
$PY $G --arm green_red --delta 2
$PY $G --arm sweet --delta 2 --threshold 0.6
$PY $G --arm sweet --delta 3 --threshold 0.6
$PY $G --arm sweet --delta 3 --threshold 0.6 --unigram
$PY scripts/main_experiment/score.py --lite --human --out $OUT/scores.jsonl \
  --files $D/unwatermarked.jsonl $D/green_red_d2.jsonl $D/sweet_d2_t0.6.jsonl \
  $D/sweet_d3_t0.6.jsonl $D/sweet_d3_t0.6_uni.jsonl
echo "SETTING_DONE $CWM_SETTING"
