#!/bin/bash
# Stage 1: base arms on all tasks + SWEET threshold sweep on validation.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
G=scripts/main_experiment/generate.py
$PY $G --arm unwatermarked --split all
$PY $G --arm green_red --delta 2 --split all
for t in 0.3 0.6 0.9 1.2; do $PY $G --arm sweet --delta 2 --threshold $t --split validation; done
echo STAGE1_DONE
