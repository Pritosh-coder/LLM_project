#!/bin/bash
# Score each stage-2 arm once its generation file is complete.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=results/main/generations
while pgrep -f "green_red_d2.jsonl --out" >/dev/null; do sleep 30; done
for spec in "sweet_d2_t0.6:164" "sweet_d2_t0.6_uni_minvariant:164" "sweet_d2_t0.6_uni:164" \
            "sweet_d2_t0.6_minvariant:164" "sweet_d3_t0.6:164" "sweet_d3_t0.6_uni_minvariant:164"; do
  name=${spec%%:*}; n=${spec##*:}
  until [ -f "$D/$name.jsonl" ] && [ "$(grep -c . "$D/$name.jsonl")" -ge "$n" ]; do sleep 30; done
  $PY scripts/main_experiment/score.py --files "$D/$name.jsonl" --out results/main/scores.jsonl
  echo "SCORED $name"
done
echo SCORING_DONE
