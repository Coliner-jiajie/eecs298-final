"""POST-HOC, exploratory (added 2026-11-27, after the frozen test evaluation): why did conventional augmentation beat cVAE augmentation?
Uses ONLY the training subset, the validation split, the saved synthetic sets and the saved real-only (C1) models. The test set is never loaded.

For each budget x seed, compares four image sets:
  V  = real validation images (new real digits: what useful extra data would look like)
  A  = conventional augmentation of the real subset (5 copies, same transform as training)
  Su = unfiltered cVAE samples,  Sf = label-checked cVAE samples (what C3 trains on)
Measures
  1. novelty   : L2 distance to the nearest same-class image of the real training subset (pixel space)
  2. diversity : mean pairwise L2 distance within a class (200 random images per class)
  3. sharpness : mean absolute difference between neighbouring pixels
  4. difficulty: cross-entropy and share of confidence >= 0.9 under the same-subset C1 model
  5. label agreement with an independent strong model (full-data real-only model, seed 0; trained on the 50k train split)
  6. TSTR      : train the CNN on Sf only (same hyper-parameters), report validation accuracy vs C1's validation accuracy
"""
import json, copy, csv
import numpy as np, torch, torch.nn.functional as F
from common import *
from models import CNN
from augment import conventional_aug

dev = device(); OUT = RESULTS / "mechanism"; OUT.mkdir(exist_ok=True)
xtr, ytr, xva, yva = load_trainval()
rng = np.random.default_rng(0)
vsel = rng.choice(len(yva), 2000, replace=False)                  # fixed validation sample for distances
strong = CNN().to(dev); strong.load_state_dict(torch.load(RESULTS / "runs" / "full_real_seed0" / "model.pt", map_location=dev)); strong.eval()


def T(x): return torch.tensor(x).unsqueeze(1).to(dev)


@torch.no_grad()
def probs(model, x):
    model.eval(); return torch.cat([torch.softmax(model(T(x[i:i + 4000])), 1) for i in range(0, len(x), 4000)]).cpu().numpy()


def nn_dist(q, yq, ref, yref, cap=2000, seed=0):
    r = np.random.default_rng(seed); sel = r.choice(len(yq), min(cap, len(yq)), replace=False); q, yq = q[sel], yq[sel]; d = []
    for c in range(10):
        a = torch.tensor(q[yq == c].reshape(-1, 784)); b = torch.tensor(ref[yref == c].reshape(-1, 784))
        if len(a): d.append(torch.cdist(a, b).min(1).values.numpy())
    return float(np.concatenate(d).mean())


def diversity(x, y, k=200, seed=0):
    r = np.random.default_rng(seed); out = []
    for c in range(10):
        idx = np.where(y == c)[0]; idx = r.choice(idx, min(k, len(idx)), replace=False)
        a = torch.tensor(x[idx].reshape(-1, 784)); d = torch.cdist(a, a); n = len(idx)
        out.append((d.sum() / (n * (n - 1))).item())
    return float(np.mean(out))


def sharpness(x): return float((np.abs(np.diff(x, axis=1)).mean() + np.abs(np.diff(x, axis=2)).mean()) / 2)


def difficulty(model, x, y):
    p = probs(model, x); ce = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    return float(ce.mean()), float((p.max(1) >= 0.9).mean() * ((p.argmax(1) == y).mean() > -1))


def tstr(xs, ys, seed, lr=1e-3, wd=1e-3, bs=128, epochs=100, patience=5):
    set_seed(seed); m = CNN(0.5).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd); g = torch.Generator().manual_seed(seed)
    X, Y = T(xs), torch.tensor(ys).to(dev); Xv, Yv = T(xva), torch.tensor(yva).to(dev); best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Y), generator=g).to(dev)
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]; loss = F.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = F.cross_entropy(torch.cat([m(Xv[i:i + 2000]) for i in range(0, len(Yv), 2000)]), Yv).item()
        if vl < best - 1e-5: best, state, bad = vl, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(state); p = probs(m, xva)
    return float((p.argmax(1) == yva).mean())


rows = []
for b in ["b100", "b500"]:
    for s in SEEDS:
        idx = budget_indices(b, s); xr, yr = xtr[idx], ytr[idx]
        d = RESULTS / "cvae" / f"{b}_seed{s}"; su, sf = np.load(d / "synthetic_unfiltered.npz"), np.load(d / "synthetic_filtered.npz")
        set_seed(s)
        with torch.no_grad(): xa = torch.cat([conventional_aug(T(xr)) for _ in range(5)]).squeeze(1).cpu().numpy()
        ya = np.tile(yr, 5)
        c1 = CNN().to(dev); c1.load_state_dict(torch.load(RESULTS / "runs" / f"{b}_real_seed{s}" / "model.pt", map_location=dev))
        sets = {"V": (xva[vsel], yva[vsel]), "A": (xa, ya), "Su": (su["x"], su["y"]), "Sf": (sf["x"], sf["y"])}
        row = {"budget": b, "seed": s, "real_div": diversity(xr, yr, seed=s)}
        for k, (x, y) in sets.items():
            row[f"{k}_novelty"] = nn_dist(x, y, xr, yr, seed=s)
            row[f"{k}_div"] = diversity(x, y, seed=s)
            row[f"{k}_sharp"] = sharpness(x)
            ce, _ = difficulty(c1, x, y); p = probs(c1, x)
            row[f"{k}_c1_ce"] = ce; row[f"{k}_c1_conf90"] = float(((p.argmax(1) == y) & (p.max(1) >= 0.9)).mean())
            ps = probs(strong, x); row[f"{k}_strong_agree"] = float((ps.argmax(1) == y).mean())
        row["real_sharp"] = sharpness(xr)
        row["tstr_val_acc"] = tstr(sf["x"], sf["y"], s)
        row["c1_val_acc"] = json.load(open(RESULTS / "runs" / f"{b}_real_seed{s}" / "result.json"))["val"]["acc"]
        rows.append(row); print(b, s, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)

with open(OUT / "mechanism_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {}
for b in ["b100", "b500"]:
    rs = [r for r in rows if r["budget"] == b]; summ[b] = {}
    for k in rs[0]:
        if k in ("budget", "seed"): continue
        v = np.array([r[k] for r in rs]); summ[b][k] = {"mean": float(v.mean()), "ci95": float(2.776 * v.std(ddof=1) / np.sqrt(len(v)))}
    dt = np.array([r["tstr_val_acc"] - r["c1_val_acc"] for r in rs]); summ[b]["tstr_minus_c1"] = {"mean": float(dt.mean()), "ci95": float(2.776 * dt.std(ddof=1) / np.sqrt(len(dt)))}
json.dump(summ, open(OUT / "mechanism_summary.json", "w"), indent=1)
print(json.dumps({b: {k: round(v["mean"], 4) for k, v in d.items()} for b, d in summ.items()}, indent=1))
