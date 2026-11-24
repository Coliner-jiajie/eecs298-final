"""Gap 6: model-level cross-seed stability statistics (valid CIs) + per-digit stability.
Each model's score = mean over the 4 OTHER seeds' models of the per-image Spearman between their maps (target = TRUE label, ALL 300 images,
no correctness filtering, same images for every condition). Models with the same seed share the real subset across conditions, so
conditions are compared with PAIRED differences over the 5 per-model scores (n=5), not over the 10 non-independent model pairs."""
import argparse, numpy as np, pandas as pd, torch
from saliency_lib import *
p = argparse.ArgumentParser(); p.add_argument("--split", default="val", choices=["val", "test"]); p.add_argument("--n_per_class", type=int, default=30)
p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"]); a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class); X = torch.tensor(xs).unsqueeze(1).to(dev); Y = torch.tensor(ys).to(dev); rows = []
for b in ["b100", "b500"]:
    for cond in a.conds:
        models = {s: load_model(run_path(b, cond, s), dev) for s in SEEDS}
        for mt in METHODS:
            maps = {s: batched(models[s], X, Y, mt, gen=torch.Generator(device=dev).manual_seed(1)).cpu().numpy() for s in SEEDS}
            for s in SEEDS:
                others = [t for t in SEEDS if t != s]
                a_abs = np.mean([spearman(np.abs(maps[s]), np.abs(maps[t])) for t in others], 0)
                a_sig = np.mean([spearman(maps[s], maps[t]) for t in others], 0)
                a_fg = np.mean([spearman_fg(np.abs(maps[s]), np.abs(maps[t]), xs) for t in others], 0)
                for c in range(10):
                    k = ys == c; rows.append({"budget": b, "cond": cond, "method": mt, "seed": s, "digit": c, "loo_abs": a_abs[k].mean(), "loo_signed": a_sig[k].mean(), "loo_fg": np.nanmean(a_fg[k])})
        print(b, cond, flush=True)
pd.DataFrame(rows).to_csv(RESULTS / "saliency" / f"stability_stats_{a.split}.csv", index=False); print("saved")
