#!/bin/bash
# Validation-only cVAE tuning: beta and latent size, budgets b100/b500, seed 0.
# Criterion: judge class-consistency of generated images (judge trained on the same real subset only), then val ELBO.
PY=/opt/anaconda3/envs/eecs298-genai/bin/python
cd "$(dirname "$0")"
for b in b100 b500; do for beta in 1 2 4 8; do for z in 8 16; do
  $PY train_cvae.py --budget $b --seed 0 --beta $beta --zdim $z --tag "_beta${beta}_z${z}"
done; done; done
