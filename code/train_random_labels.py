"""Sanity check B (Adebayo et al.): data (label) randomization. Retrain the SAME architecture on the SAME assembled
training set (real subset, optionally + filtered synthetic) with PERMUTED labels until the training set is memorized.
No augmentation, no dropout/weight decay (needed to memorize); validation labels are NOT used for stopping (it is chance level)."""
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from common import *
from models import CNN

p = argparse.ArgumentParser()
p.add_argument("--budget", required=True); p.add_argument("--cond", required=True, choices=["real", "gen_f5"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--target_acc", type=float, default=0.95); p.add_argument("--max_epochs", type=int, default=300)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--collapse_check_epoch", type=int, default=30, help="if train acc < 0.2 here the run collapsed: restart with lr/3")
a = p.parse_args()
dev = device(); set_seed(a.seed)
xtr, ytr, xva, yva = load_trainval(); idx = budget_indices(a.budget, a.seed)
X, Y = xtr[idx], ytr[idx]
if a.cond == "gen_f5":
    z = np.load(RESULTS / "cvae" / f"{a.budget}_seed{a.seed}" / "synthetic_filtered.npz"); X, Y = np.concatenate([X, z["x"]]), np.concatenate([Y, z["y"]])
rng = np.random.RandomState(5000 + a.seed); Yperm = rng.permutation(Y)
print("fraction of labels unchanged by permutation:", float((Yperm == Y).mean()))
X = torch.tensor(X).unsqueeze(1).to(dev); Yp = torch.tensor(Yperm).to(dev)
lr = a.lr; restarts = 0
while True:
    torch.manual_seed(a.seed + 100 * restarts)
    model = CNN(dropout=0.0).to(dev); opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(a.seed + 100 * restarts); t0 = time.time(); hist = []; collapsed = False
    for ep in range(1, a.max_epochs + 1):
        model.train(); perm = torch.randperm(len(Yp), generator=g).to(dev)
        for i in range(0, len(Yp), 128):
            b = perm[i:i + 128]; loss = F.cross_entropy(model(X[b]), Yp[b]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): acc = (torch.cat([model(X[i:i + 2000]).argmax(1) for i in range(0, len(X), 2000)]) == Yp).float().mean().item()
        hist.append(acc)
        if acc >= a.target_acc: break
        if ep == a.collapse_check_epoch and acc < 0.2: collapsed = True; break
    if collapsed and restarts < 2: restarts += 1; lr /= 3; print(f"collapsed at epoch {ep} (train acc {acc:.3f}); restart {restarts} with lr={lr:g}"); continue
    break
out = RESULTS / "runs_randlabel" / f"{a.budget}_{a.cond}_seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model.pt")
Xv = torch.tensor(xva).unsqueeze(1).to(dev)
with torch.no_grad(): vacc = float((torch.cat([model(Xv[i:i + 2000]).argmax(1) for i in range(0, len(Xv), 2000)]).cpu().numpy() == yva).mean())
json.dump({"args": vars(a), "final_lr": lr, "restarts": restarts, "reached_target": bool(acc >= a.target_acc), "epochs": ep, "train_acc_on_permuted": acc, "val_acc_true_labels": vacc, "n_train": len(Yp), "seconds": time.time() - t0, "acc_history": hist}, open(out / "result.json", "w"))
print(f"{a.budget}_{a.cond}_seed{a.seed}: epochs={ep} train_acc(permuted)={acc:.3f} val_acc(true)={vacc:.3f} n={len(Yp)} {time.time() - t0:.0f}s")
