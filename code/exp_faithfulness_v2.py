"""Deletion / insertion faithfulness, v2 (answers the group-presentation proposal: equal-area high / random / low regions,
several replacement methods to avoid unrealistic edits, repeat across samples).

Why v2: v1 only replaced pixels with 0. MNIST background is already 0, so deleting background pixels is a no-op and methods that are
exactly 0 on the background (Gradient*Input, IG) are artificially favoured. v2 adds
  * several replacement baselines B:  zero | white | blur | noise
        deletion : x_k = x*(1-m) + B*m      insertion: x_k = B*(1-m) + x*m      (m = mask of the k selected pixels)
  * two region modes:
        all_pixels  : rank all 784 pixels (as v1), area = k pixels
        stroke_only : rank ONLY stroke pixels (x>0.1); area = fraction of each image's stroke pixels -> equal area across methods,
                      removes the zero-background advantage
  * orders: top_first (high attribution), random, least_first (low attribution)
  * fixed-area summaries (prob after editing ~10% and ~20% of the area) in addition to AUC.
Smoke-test with tiny args first, e.g. --budgets b100 --conds real --seeds 0 --n_per_class 5 --out smoke.
"""
import argparse
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from saliency_lib import *

p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"]); p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS); p.add_argument("--split", default="val", choices=["val", "test"])
p.add_argument("--n_per_class", type=int, default=30)
p.add_argument("--replace", nargs="+", default=["zero", "white", "blur", "noise"])
p.add_argument("--modes", nargs="+", default=["all_pixels", "stroke_only"])
p.add_argument("--out", default="faithfulness_v2")
a = p.parse_args()
dev = device(); xs, ys, _, _ = eval_images(a.split, a.n_per_class)
X = torch.tensor(xs).unsqueeze(1).to(dev); N = len(X); flat = X.reshape(N, 784)
FR = np.round(np.linspace(0, 1, 11), 2)                   # fractions of the area edited (0, .1, ... 1.0)
stroke = (flat > 0.1)                                      # (N,784) bool
n_stroke = stroke.sum(1)                                   # per-image stroke size


def baseline(kind, seed):
    if kind == "zero": return torch.zeros_like(flat)
    if kind == "white": return torch.ones_like(flat)
    if kind == "blur":                                     # heavily blurred copy of the same image (no new class evidence)
        k = torch.arange(-6, 7, device=dev).float(); g = torch.exp(-k ** 2 / (2 * 3.0 ** 2)); g /= g.sum()
        b = F.conv2d(X, g.view(1, 1, 1, -1), padding=(0, 6)); b = F.conv2d(b, g.view(1, 1, -1, 1), padding=(6, 0)); return b.reshape(N, 784)
    if kind == "noise":
        gen = torch.Generator(device=dev).manual_seed(seed); return torch.rand(N, 784, device=dev, generator=gen)
    raise ValueError(kind)


def ranks_all(score):
    """order (N,784): pixel indices, most important first; ties broken arbitrarily."""
    return score.argsort(1, descending=True)


def masks_for(score, mode, frac_idx_list):
    """Returns list of (N,784) masks, one per fraction in FR, selecting the top-`frac` of the candidate area by `score`."""
    out = []
    if mode == "all_pixels":
        order = ranks_all(score); ranks = torch.empty_like(order); ranks.scatter_(1, order, torch.arange(784, device=dev).expand(N, -1))
        for f in FR: out.append((ranks < int(round(float(f) * 784))).float())
    else:   # stroke_only: non-stroke pixels get -inf so they are never selected before the stroke is exhausted
        s = score.clone(); s[~stroke] = -float("inf"); order = ranks_all(s)
        ranks = torch.empty_like(order); ranks.scatter_(1, order, torch.arange(784, device=dev).expand(N, -1))
        for f in FR: out.append(((ranks < torch.ceil(float(f) * n_stroke.float())[:, None]) & stroke).float())
    return out


def curves(model, pred, masks, B, kind, Bi):
    """deletion: x*(1-m)+B*m.  insertion: starts from Bi (= B for all_pixels; = x with only the stroke replaced for stroke_only,
    so the insertion curve is anchored at the original image when 100% of the area is restored) and restores x on the mask."""
    res = []
    for m in masks:
        inp = (flat * (1 - m) + B * m) if kind == "deletion" else (Bi * (1 - m) + flat * m)
        with torch.no_grad(): res.append(torch.softmax(model(inp.view(N, 1, 28, 28)), 1).gather(1, pred[:, None])[:, 0])
    return torch.stack(res, 1)                              # (N, len(FR))


auc = lambda cv: float(np.trapezoid(cv.cpu().numpy(), x=FR, axis=1).mean())
rows, curve_rows = [], []
for b in a.budgets:
    for cond in a.conds:
        for s in a.seeds:
            m = load_model(run_path(b, cond, s), dev)
            with torch.no_grad(): pred = m(X).argmax(1)
            torch.manual_seed(s); rnd_score = torch.rand(N, 784, device=dev)
            scores = {mt: batched(m, X, pred, mt, gen=torch.Generator(device=dev).manual_seed(1)).abs().reshape(N, 784) for mt in METHODS}
            scores["random"] = rnd_score
            for mode in a.modes:
                mk = {mt: masks_for(sc, mode, None) for mt, sc in scores.items()}
                mk_rev = {mt: masks_for(-sc, mode, None) for mt, sc in scores.items() if mt != "random"}   # least-important-first
                for rep in a.replace:
                    if mode == "stroke_only" and rep == "white": continue   # stroke pixels are already ~1: editing them to white is (almost) a no-op
                    B = baseline(rep, s)
                    Bi = B if mode == "all_pixels" else (flat * (~stroke).float() + B * stroke.float())
                    for mt in METHODS + ["random"]:
                        for order, mm in [("top_first", mk[mt])] + ([("least_first", mk_rev[mt])] if mt != "random" else []):
                            for kind in ["deletion", "insertion"]:
                                cv = curves(m, pred, mm, B, kind, Bi); mean = cv.mean(0).cpu().numpy()
                                rows.append({"budget": b, "cond": cond, "seed": s, "mode": mode, "replace": rep, "method": mt, "order": order, "kind": kind,
                                             "auc": auc(cv), "p_at_10": float(mean[1]), "p_at_20": float(mean[2])})
                                for fi, f in enumerate(FR): curve_rows.append((b, cond, s, mode, rep, mt, order, kind, float(f), float(mean[fi])))
            print(b, cond, s, flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"{a.out}_{a.split}.csv", index=False)
pd.DataFrame(curve_rows, columns=["budget", "cond", "seed", "mode", "replace", "method", "order", "kind", "frac", "prob"]).to_csv(
    RESULTS / "saliency" / f"{a.out}_curves_{a.split}.csv", index=False)
print(df[(df["order"] == "top_first") & (df.kind == "deletion")].groupby(["mode", "replace", "method"]).auc.mean().round(3).unstack("method"))
