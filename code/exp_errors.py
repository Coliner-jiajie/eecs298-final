"""Correct vs incorrect predictions: attribution concentration + predictive uncertainty (softmax entropy, MC-Dropout).
Explains the model's PREDICTED class. Development split = validation."""
import argparse, numpy as np, pandas as pd, torch
from saliency_lib import *
p = argparse.ArgumentParser()
p.add_argument("--budgets", nargs="+", default=["b100", "b500"]); p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5"])
p.add_argument("--seeds", nargs="+", type=int, default=SEEDS); p.add_argument("--split", default="val"); p.add_argument("--cap", type=int, default=300)
a = p.parse_args()
dev = device(); _, _, x_all, y_all = eval_images(a.split, 1); rows = []
Xall = torch.tensor(x_all).unsqueeze(1).to(dev)


def ent(pr): return -(pr * (pr + 1e-12).log()).sum(1)


for b in a.budgets:
    for cond in a.conds:
        for s in a.seeds:
            m = load_model(run_path(b, cond, s), dev)
            with torch.no_grad(): pr = torch.softmax(torch.cat([m(Xall[i:i + 2000]) for i in range(0, len(Xall), 2000)]), 1)
            pred = pr.argmax(1).cpu().numpy(); wrong = np.where(pred != y_all)[0]; right = np.where(pred == y_all)[0]
            rng = np.random.RandomState(7 + s)
            groups = {"error": rng.permutation(wrong)[:a.cap], "correct": rng.permutation(right)[:a.cap]}
            for gname, ix in groups.items():
                X = Xall[ix]; c = torch.tensor(pred[ix]).to(dev); conf = pr[ix].max(1).values.cpu().numpy(); H = ent(pr[ix]).cpu().numpy()
                m.train(); torch.manual_seed(s)
                with torch.no_grad(): mc = torch.stack([torch.softmax(m(X), 1) for _ in range(30)]).mean(0)
                m.eval(); Hmc = ent(mc).cpu().numpy()
                for mt in METHODS:
                    at = batched(m, X, c, mt, gen=torch.Generator(device=dev).manual_seed(1)).cpu().numpy()
                    inside, e = concentration(at, x_all[ix])
                    rows.append({"budget": b, "cond": cond, "seed": s, "method": mt, "group": gname, "n": len(ix), "n_errors_total": len(wrong),
                                 "inside_digit": inside.mean(), "attr_entropy": e.mean(), "confidence": conf.mean(), "softmax_entropy": H.mean(), "mc_entropy": Hmc.mean()})
            print(b, cond, s, "errors", len(wrong), flush=True)
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"errors_{a.split}.csv", index=False)
print(df.groupby(["budget", "cond", "group"])[["inside_digit", "attr_entropy", "confidence", "softmax_entropy", "mc_entropy"]].mean().round(3))
