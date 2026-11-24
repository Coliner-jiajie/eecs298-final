"""Train a class-conditional VAE on the SAME real subset as the classifier (no extra real data),
early-stop on validation ELBO, then generate synthetic images with the intended labels.
Never touches the test set."""
import argparse, json, copy
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from cvae import CVAE, elbo_loss

p = argparse.ArgumentParser()
p.add_argument("--budget", required=True, choices=["b100", "b500", "full"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--zdim", type=int, default=16)
p.add_argument("--beta", type=float, default=1.0)
p.add_argument("--mult", type=int, default=5, help="synthetic images per class = mult x real images per class")
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--patience", type=int, default=15)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--tag", default="")
a = p.parse_args()

dev = device(); set_seed(a.seed)
xtr, ytr, xva, yva = load_trainval()
idx = budget_indices(a.budget, a.seed)
X = torch.tensor(xtr[idx]).unsqueeze(1).to(dev); Y = torch.tensor(ytr[idx]).to(dev)
Xv = torch.tensor(xva).unsqueeze(1).to(dev); Yv = torch.tensor(yva).to(dev)
model = CVAE(a.zdim).to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
out = RESULTS / ("cvae_tuning" if a.tag else "cvae") / f"{a.budget}_seed{a.seed}{a.tag}"; out.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def val_elbo():
    model.eval(); tot = 0
    for i in range(0, len(Xv), 2000):
        lg, mu, lv = model(Xv[i:i + 2000], Yv[i:i + 2000]); tot += elbo_loss(lg, Xv[i:i + 2000], mu, lv, a.beta)[0].item() * len(lg)
    return tot / len(Xv)


best, bad, state, hist = 1e9, 0, None, []
for ep in range(1, a.epochs + 1):
    model.train(); perm = torch.randperm(len(Y), device=dev); tl = 0
    for i in range(0, len(Y), a.bs):
        b = perm[i:i + a.bs]; lg, mu, lv = model(X[b], Y[b]); loss = elbo_loss(lg, X[b], mu, lv, a.beta)[0]
        opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(b)
    v = val_elbo(); hist.append({"epoch": ep, "train": tl / len(Y), "val": v})
    if v < best - 1e-3: best, bad, state = v, 0, copy.deepcopy(model.state_dict())
    else:
        bad += 1
        if bad >= a.patience: break
model.load_state_dict(state); model.eval()

per_class = (len(Y) // 10) * a.mult
ys = torch.arange(10, device=dev).repeat_interleave(per_class)
xs = torch.cat([model.sample(ys[i:i + 5000]) for i in range(0, len(ys), 5000)]).squeeze(1).cpu().numpy()
np.savez(out / "synthetic_unfiltered.npz", x=xs.astype(np.float32), y=ys.cpu().numpy())
torch.save(state, out / "cvae.pt")

# Class-consistency check with a judge trained on the SAME real subset only (the C1 model of this budget/seed).
from models import CNN
judge = CNN().to(dev); judge.load_state_dict(torch.load(RESULTS / "runs" / f"{a.budget}_real_seed{a.seed}" / "model.pt", map_location=dev)); judge.eval()
with torch.no_grad():
    pr = torch.softmax(torch.cat([judge(torch.tensor(xs[i:i + 5000]).unsqueeze(1).to(dev)) for i in range(0, len(xs), 5000)]), 1)
conf, pred = pr.max(1); match = (pred == ys)
cons = {"consistency": match.float().mean().item(), "kept_conf0.9": (match & (conf >= 0.9)).float().mean().item(),
        "per_class_consistency": [match[ys == c].float().mean().item() for c in range(10)]}
json.dump({"args": vars(a), "best_val_elbo": best, "epochs_run": len(hist), "n_real": len(Y), "n_synth": len(ys), "judge": cons, "history": hist},
          open(out / "cvae_result.json", "w"), indent=1)

fig, ax = plt.subplots(10, 10, figsize=(8, 8))
for c in range(10):
    for j in range(10):
        ax[c, j].imshow(xs[c * per_class + j], cmap="gray", vmin=0, vmax=1); ax[c, j].axis("off")
plt.suptitle(f"cVAE samples ({a.budget}, seed {a.seed}); row = intended class"); plt.tight_layout()
plt.savefig(out / "samples.png", dpi=120); plt.close()
print(f"{a.budget}_seed{a.seed} beta={a.beta} z={a.zdim}: val_elbo={best:.2f} epochs={len(hist)} consistency={cons['consistency']:.3f} kept={cons['kept_conf0.9']:.3f}")
