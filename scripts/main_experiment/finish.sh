#!/bin/bash
# Replace the last stage-2 arm with SWEET + unigram at delta 3, then score remaining arms.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=results/main/generations
G=scripts/main_experiment/generate.py
until [ -f $D/sweet_d3_t0.6.jsonl ] && [ "$(grep -c . $D/sweet_d3_t0.6.jsonl)" -ge 164 ]; do sleep 20; done
pkill -f run_stage2.sh; pkill -f "delta 3 --threshold 0.6 --unigram --mask invariant"
pkill -f score_stage2.sh
sleep 5
rm -f $D/sweet_d3_t0.6_uni_minvariant.jsonl
# Wait for any in-flight scorer to finish its file.
while pgrep -f "main_experiment/score.py" >/dev/null; do sleep 20; done
$PY scripts/main_experiment/score.py --files $D/sweet_d2_t0.6_minvariant.jsonl --out results/main/scores.jsonl &
$PY $G --arm sweet --delta 3 --threshold 0.6 --unigram --split all
wait
$PY scripts/main_experiment/score.py --files $D/sweet_d3_t0.6.jsonl --out results/main/scores.jsonl &
wait
$PY scripts/main_experiment/score.py --files $D/sweet_d3_t0.6_uni.jsonl --out results/main/scores.jsonl
echo FINISH_DONE
