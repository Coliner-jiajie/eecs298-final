"""Deletion / insertion faithfulness. Pixels ordered by |attribution|; deleted pixels -> 0 (MNIST background), inserted into a blank image.
Controls: random order and reversed (least-important-first) order. Metric: normalized AUC of the predicted-class probability."""
import argparse, numpy as np, pandas as pd, torch
from saliency_lib import *
p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"]); p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS); p.add_argument("--split", default="val"); p.add_argument("--n_per_class", type=int, default=30)
a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class); X = torch.tensor(xs).unsqueeze(1).to(dev); rows = []
STEPS = list(range(0, 785, 28))


def curve(m, X, c, order, mode):
    """order: (N,784) pixel indices, most important first. returns (N, len(STEPS)) prob of class c."""
    N = len(X); flat = X.reshape(N, -1); res = []
    for k in STEPS:
        mask = torch.zeros(N, 784, device=dev)
        if k > 0: mask.scatter_(1, order[:, :k], 1.0)
        inp = flat * (1 - mask) if mode == "deletion" else flat * mask
        with torch.no_grad(): res.append(torch.softmax(m(inp.view(N, 1, 28, 28)), 1).gather(1, c[:, None])[:, 0])
    return torch.stack(res, 1)


auc = lambda cv: float(np.trapezoid(cv.cpu().numpy(), dx=1.0 / (len(STEPS) - 1), axis=1).mean())
for b in a.budgets:
    for cond in a.conds:
        for s in a.seeds:
            m = load_model(run_path(b, cond, s), dev)
            with torch.no_grad(): pred = m(X).argmax(1)
            torch.manual_seed(s); rnd = torch.stack([torch.randperm(784, device=dev) for _ in range(len(X))])
            for mt in METHODS + ["random"]:
                if mt == "random": order = rnd
                else:
                    at = batched(m, X, pred, mt, gen=torch.Generator(device=dev).manual_seed(1)).abs().reshape(len(X), -1); order = at.argsort(1, descending=True)
                for variant, o in ([("top_first", order)] + ([("least_first", order.flip(1))] if mt != "random" else [])):
                    rows.append({"budget": b, "cond": cond, "seed": s, "method": mt, "order": variant,
                                 "deletion_auc": auc(curve(m, X, pred, o, "deletion")), "insertion_auc": auc(curve(m, X, pred, o, "insertion"))})
            print(b, cond, s, flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"faithfulness_{a.split}.csv", index=False)
print(df[df["order"] == "top_first"].groupby(["budget", "cond", "method"])[["deletion_auc", "insertion_auc"]].mean().round(3))
