#!/bin/bash
# Frozen-protocol saliency/robustness experiments on the TEST split (same code as validation runs, --split test).
PY=/opt/anaconda3/envs/eecs298-genai/bin/python
cd "$(dirname "$0")"; L=../results/saliency
for step in "exp_sanity_param.py" "exp_errors.py" "exp_stability.py" "exp_faithfulness_v2.py" "exp_sanity_label.py" "exp_robustness.py" "exp_stability_stats.py" "make_figures_cases.py"; do
  echo "=== $step $(date +%T)"; $PY $step --split test > $L/test_${step%.py}.log 2>&1 || echo "FAILED $step"
done
echo "all test saliency steps finished $(date +%T)"
