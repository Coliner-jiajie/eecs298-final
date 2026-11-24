"""Sanity check A (Adebayo et al. 2018): parameter randomization, cascading (output->input) and independent.
Target class = the ORIGINAL model's predicted class, fixed across randomization stages."""
import argparse, json, time
import numpy as np, pandas as pd, torch
from saliency_lib import *

p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"])
p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
p.add_argument("--split", default="val", choices=["val", "test"])
p.add_argument("--n_per_class", type=int, default=30)
p.add_argument("--out", default="sanity_param")
a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class)
X = torch.tensor(xs).unsqueeze(1).to(dev); rows = []; t0 = time.time()
for b in a.budgets:
    for cond in a.conds:
        for s in a.seeds:
            m0 = load_model(run_path(b, cond, s), dev)
            with torch.no_grad(): pred0 = m0(X).argmax(1)
            base = {mt: batched(m0, X, pred0, mt, gen=torch.Generator(device=dev).manual_seed(1)) for mt in METHODS}
            stages = [("cascade", k, LAYERS_OUT_TO_IN[:k]) for k in range(1, 7)] + [("independent", k, [LAYERS_OUT_TO_IN[k - 1]]) for k in range(1, 7)]
            for mode, k, layers in stages:
                mr = randomize(m0, layers, seed=1000 + 10 * s + k)
                with torch.no_grad(): agree = float((mr(X).argmax(1) == pred0).float().mean())
                for mt in METHODS:
                    ar = batched(mr, X, pred0, mt, gen=torch.Generator(device=dev).manual_seed(1))
                    rows.append({"budget": b, "cond": cond, "seed": s, "method": mt, "mode": mode, "stage": k, "last_layer": layers[-1] if mode == "cascade" else layers[0],
                                 "pred_agree": agree, **compare(base[mt], ar, xs)})
            print(b, cond, s, f"{time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows); (RESULTS / "saliency").mkdir(exist_ok=True)
df.to_csv(RESULTS / "saliency" / f"{a.out}_{a.split}.csv", index=False)
print(df[df["mode"] == "cascade"].groupby(["budget", "cond", "method", "stage"])[["spearman_abs", "spearman_signed", "ssim"]].mean().round(3).unstack("stage").loc[("b100", "real")])
