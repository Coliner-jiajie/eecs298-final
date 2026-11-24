#!/bin/bash
# Small validation-only hyperparameter search on the REAL-ONLY baseline (C1), seeds 0-1,
# budgets b100 and b500. The chosen config is then used for ALL conditions (fair comparison).
PY=/opt/anaconda3/envs/eecs298-genai/bin/python
cd "$(dirname "$0")"
for lr in 0.001 0.0003; do for wd in 0.0001 0.001; do for do in 0.3 0.5; do
  for b in b100 b500; do for s in 0 1; do
    $PY train_classifier.py --budget $b --cond real --seed $s --lr $lr --wd $wd --dropout $do \
        --tag "_lr${lr}_wd${wd}_do${do}" --runs tuning
done; done; done; done; done
$PY select_hparams.py
