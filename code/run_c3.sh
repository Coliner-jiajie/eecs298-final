#!/bin/bash
# Generative-augmentation conditions (validation only): b100/b500 x 5 seeds
#  gen_f5   : filtered synthetic, up to 5x real per class      (C3 main)
#  gen_f1   : filtered synthetic, 1x real per class
#  gen_u5   : UNFILTERED synthetic 5x (ablation: value of the label check)
#  convgen_f5 : filtered 5x + conventional aug (C4)
PY=/opt/anaconda3/envs/eecs298-genai/bin/python
cd "$(dirname "$0")"
R=../results/cvae
for b in b100 b500; do
  pc=$([ $b = b100 ] && echo 100 || echo 500)
  for s in 0 1 2 3 4; do
    $PY train_classifier.py --budget $b --cond gen --seed $s --synthetic $R/${b}_seed$s/synthetic_filtered.npz --tag _f5
    $PY train_classifier.py --budget $b --cond gen --seed $s --synthetic $R/${b}_seed$s/synthetic_filtered.npz --synth_per_class $pc --tag _f1
    $PY train_classifier.py --budget $b --cond gen --seed $s --synthetic $R/${b}_seed$s/synthetic_unfiltered.npz --tag _u5
    $PY train_classifier.py --budget $b --cond convgen --seed $s --synthetic $R/${b}_seed$s/synthetic_filtered.npz --tag _f5
  done
done
