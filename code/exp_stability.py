"""Explanation stability: (a) across training seeds, (b) repeated SmoothGrad noise, (c) small input perturbations (noise, 1-px shift)."""
import argparse, itertools, numpy as np, pandas as pd, torch
from saliency_lib import *
p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"]); p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS); p.add_argument("--split", default="val"); p.add_argument("--n_per_class", type=int, default=30)
a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class); X = torch.tensor(xs).unsqueeze(1).to(dev); Y = torch.tensor(ys).to(dev); rows = []
G = lambda k: torch.Generator(device=dev).manual_seed(k)
for b in a.budgets:
    for cond in a.conds:
        models = {s: load_model(run_path(b, cond, s), dev) for s in a.seeds}
        with torch.no_grad(): ok = torch.stack([models[s](X).argmax(1) == Y for s in a.seeds]).all(0).cpu().numpy()   # right for all seeds
        for mt in METHODS:
            maps = {s: batched(models[s], X, Y, mt, gen=G(1)).cpu().numpy()[ok] for s in a.seeds}     # target = TRUE label
            for s1, s2 in itertools.combinations(a.seeds, 2):
                rows.append({"budget": b, "cond": cond, "method": mt, "test": "cross_seed", "pair": f"{s1}-{s2}", "n_img": int(ok.sum()),
                             "spearman_abs": float(np.nanmean(spearman(np.abs(maps[s1]), np.abs(maps[s2])))),
                             "spearman_abs_fg": float(np.nanmean(spearman_fg(np.abs(maps[s1]), np.abs(maps[s2]), xs[ok])))})
        for s in a.seeds:
            m = models[s]
            with torch.no_grad(): pred = m(X).argmax(1)
            k = {"n_img": len(xs)}
            for mt in METHODS:
                base = batched(m, X, pred, mt, gen=G(1))
                tests = {}
                if mt == "smoothgrad": tests["repeat_noise"] = batched(m, X, pred, mt, gen=G(2))
                xn = (X + 0.05 * torch.randn(X.shape, device=dev, generator=G(3))).clamp(0, 1); tests["gauss_noise_0.05"] = batched(m, xn, pred, mt, gen=G(1))
                xsft = torch.roll(X, 1, dims=3); tests["shift_1px"] = torch.roll(batched(m, xsft, pred, mt, gen=G(1)), -1, dims=2)  # shift map back
                for name, other in tests.items():
                    d = compare(base, other, xs, with_ssim=False)
                    rows.append({"budget": b, "cond": cond, "method": mt, "test": name, "pair": f"seed{s}", "n_img": len(xs), **d})
        print(b, cond, flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"stability_{a.split}.csv", index=False)
print(df.groupby(["budget", "cond", "method", "test"])[["spearman_abs", "spearman_abs_fg"]].mean().round(3).unstack("test").iloc[:, :12])
