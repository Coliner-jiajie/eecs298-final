#!/bin/bash
# C1 (real-only) and C2 (conventional aug): 3 budgets x 2 conditions x 5 seeds. Validation only.
PY=/opt/anaconda3/envs/eecs298-genai/bin/python
cd "$(dirname "$0")"
for b in b100 b500 full; do for c in real conv; do for s in 0 1 2 3 4; do
  $PY train_classifier.py --budget $b --cond $c --seed $s
done; done; done
