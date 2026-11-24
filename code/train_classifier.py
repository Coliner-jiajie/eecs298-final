"""Train a CNN under one condition. Never touches the test set.
conditions: real (C1) | conv (C2) | gen (C3, needs --synthetic npz with x,y)"""
import argparse, json, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from common import *
from models import CNN
from metrics import summarize
from augment import conventional_aug

p = argparse.ArgumentParser()
p.add_argument("--budget", required=True, choices=list(BUDGETS))
p.add_argument("--cond", required=True, choices=["real", "conv", "gen", "convgen"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--synthetic", default=None)
p.add_argument("--tag", default="")
p.add_argument("--synth_per_class", type=int, default=None, help="cap synthetic images per class (first n)")
p.add_argument("--runs", default="runs")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-3)
p.add_argument("--dropout", type=float, default=0.5)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--patience", type=int, default=5)
a = p.parse_args()

name = f"{a.budget}_{a.cond}{a.tag}_seed{a.seed}"
out = RESULTS / a.runs / name; out.mkdir(parents=True, exist_ok=True)
set_seed(a.seed); dev = device()

xtr, ytr, xva, yva = load_trainval()
idx = budget_indices(a.budget, a.seed)
xr, yr = xtr[idx], ytr[idx]
n_real = len(yr)
if a.cond in ("gen", "convgen"):
    s = np.load(a.synthetic); xs, ys = s["x"], s["y"]
    if a.synth_per_class is not None:
        keep = np.concatenate([np.where(ys == c)[0][:a.synth_per_class] for c in range(10)]); xs, ys = xs[keep], ys[keep]
    X, Y = np.concatenate([xr, xs]), np.concatenate([yr, ys])
else:
    X, Y = xr, yr
X = torch.tensor(X).unsqueeze(1).to(dev); Y = torch.tensor(Y).to(dev)
Xv = torch.tensor(xva).unsqueeze(1).to(dev); Yv = torch.tensor(yva).to(dev)
use_aug = a.cond in ("conv", "convgen")

model = CNN(a.dropout).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
g = torch.Generator().manual_seed(a.seed)


@torch.no_grad()
def evaluate(Xe, Ye):
    model.eval(); logits = torch.cat([model(Xe[i:i + 2000]) for i in range(0, len(Xe), 2000)])
    return F.cross_entropy(logits, Ye).item(), logits.argmax(1)


hist, best, best_state, bad = [], 1e9, None, 0
t0 = time.time()
for ep in range(1, a.epochs + 1):
    model.train(); perm = torch.randperm(len(Y), generator=g).to(dev); tl = 0; tc = 0
    for i in range(0, len(Y), a.bs):
        b = perm[i:i + a.bs]; xb, yb = X[b], Y[b]
        if use_aug: xb = conventional_aug(xb)
        logits = model(xb); loss = F.cross_entropy(logits, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        tl += loss.item() * len(b); tc += (logits.argmax(1) == yb).sum().item()
    vl, vp = evaluate(Xv, Yv); va = (vp == Yv).float().mean().item()
    hist.append({"epoch": ep, "train_loss": tl / len(Y), "train_acc": tc / len(Y), "val_loss": vl, "val_acc": va})
    if vl < best - 1e-5: best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= a.patience: break
model.load_state_dict(best_state)
vl, vp = evaluate(Xv, Yv)
res = summarize(yva, vp.cpu().numpy(), vl)
res.update({"name": name, "n_real": n_real, "n_total": len(Y), "best_epoch": min(hist, key=lambda h: h["val_loss"])["epoch"],
            "epochs_run": len(hist), "seconds": time.time() - t0, "args": vars(a)})
json.dump({"val": res, "history": hist}, open(out / "result.json", "w"), indent=1)
torch.save(best_state, out / "model.pt")
print(f"{name}: val_acc={res['acc']:.4f} macroF1={res['macro_f1']:.4f} best_ep={res['best_epoch']} ran={res['epochs_run']} {res['seconds']:.0f}s")
