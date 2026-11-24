"""Compare saliency of the normally trained model vs the label-randomized model on the same images.
Target class = true-label model's predicted class (fixed). Requires runs_randlabel/ models."""
import argparse, numpy as np, pandas as pd, torch
from saliency_lib import *
p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"]); p.add_argument("--conds", nargs="+", default=["real", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS); p.add_argument("--split", default="val"); p.add_argument("--n_per_class", type=int, default=30)
a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class); X = torch.tensor(xs).unsqueeze(1).to(dev); rows = []
for b in a.budgets:
    for cond in a.conds:
        for s in a.seeds:
            rp = RESULTS / "runs_randlabel" / f"{b}_{cond}_seed{s}" / "model.pt"
            if not rp.exists(): continue
            m_true = load_model(run_path(b, cond, s), dev); m_rand = load_model(rp, dev)
            with torch.no_grad(): pred = m_true(X).argmax(1); agree = float((m_rand(X).argmax(1) == pred).float().mean())
            for mt in METHODS:
                g = lambda: torch.Generator(device=dev).manual_seed(1)
                rows.append({"budget": b, "cond": cond, "seed": s, "method": mt, "pred_agree": agree,
                             **compare(batched(m_true, X, pred, mt, gen=g()), batched(m_rand, X, pred, mt, gen=g()), xs)})
            print(b, cond, s, flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"sanity_label_{a.split}.csv", index=False)
print(df.groupby(["budget", "cond", "method"])[["spearman_abs", "spearman_signed", "spearman_abs_fg", "ssim"]].mean().round(3))
