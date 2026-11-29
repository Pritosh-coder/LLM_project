#!/bin/bash
# Stage 2: SWEET at the validation-chosen threshold, the proposed method and ablations.
# Usage: run_stage2.sh <tau>
set -e
cd "$(dirname "$0")/../.."
TAU=${1:?tau required}
PY=.venv/bin/python
G=scripts/main_experiment/generate.py
$PY $G --arm sweet --delta 2 --threshold "$TAU" --split test
$PY $G --arm sweet --delta 2 --threshold "$TAU" --unigram --mask invariant --split all
$PY $G --arm sweet --delta 2 --threshold "$TAU" --unigram --split all
$PY $G --arm sweet --delta 2 --threshold "$TAU" --mask invariant --split all
$PY $G --arm sweet --delta 3 --threshold "$TAU" --split all
$PY $G --arm sweet --delta 3 --threshold "$TAU" --unigram --mask invariant --split all
echo STAGE2_DONE
