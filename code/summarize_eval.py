"""Aggregate a frozen-protocol evaluation (val_eval_check or test_eval): means, 95% CIs, paired bootstrap over images, success-criterion verdict."""
import argparse, glob, json, numpy as np, pandas as pd
from scipy import stats
from common import *
p = argparse.ArgumentParser(); p.add_argument("--dir", required=True); a = p.parse_args()
base = RESULTS / a.dir; ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
rows, correct = [], {}
for f in glob.glob(str(base / "*" / "result.json")):
    r = json.load(open(f)); ar = r["args"]; c = ar["cond"] + ar["tag"]
    rows.append({"budget": ar["budget"], "cond": c, "seed": ar["seed"], "acc": r["acc"], "macro_f1": r["macro_f1"], "loss": r["loss"], "worst_recall": min(r["per_class_recall"]),
                 "train_loss": r["train_loss_best_epoch"], "val_loss": r["val_loss_best_epoch"]})
    correct[(ar["budget"], c, ar["seed"])] = np.load(f.replace("result.json", "correct.npy"))
df = pd.DataFrame(rows).sort_values(["budget", "cond", "seed"]); df.to_csv(base / "runs.csv", index=False)
g = df.groupby(["budget", "cond"]).agg(n=("acc", "size"), acc=("acc", "mean"), acc_ci=("acc", lambda x: ci(x.values)), macro_f1=("macro_f1", "mean"), worst_recall=("worst_recall", "mean"),
                                       train_loss=("train_loss", "mean"), val_loss=("val_loss", "mean"), loss=("loss", "mean")); g.to_csv(base / "summary.csv")
pd.set_option("display.width", 220); print(g.round(4).to_string())
rng = np.random.RandomState(0); lines = []
def boot(b, A, B, nb=2000):
    ca = np.mean([correct[(b, A, s)] for s in SEEDS], 0); cb = np.mean([correct[(b, B, s)] for s in SEEDS], 0); n = len(ca); d = ca - cb
    bs = np.array([d[rng.randint(0, n, n)].mean() for _ in range(nb)]); return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100
verdict = {}
for b in ["b100", "b500"]:
    for A, B in [("gen_f5", "conv"), ("gen_f5", "real"), ("conv", "real")]:
        t = df[df.budget == b]; sa = t[t.cond == A].set_index("seed"); sb = t[t.cond == B].set_index("seed"); d = (sa.acc - sb.acc).values * 100
        m, lo, hi = boot(b, A, B)
        df_f1 = (sa.macro_f1 - sb.macro_f1).values * 100; df_w = (sa.worst_recall - sb.worst_recall).values * 100
        lines.append(f"{b} {A} - {B}: acc diff {d.mean():+.2f} pts (seed-level 95% CI ±{ci(d):.2f}; image-bootstrap [{lo:+.2f}, {hi:+.2f}]); macro-F1 {df_f1.mean():+.2f}; worst-class recall {df_w.mean():+.2f}")
        if (A, B) == ("gen_f5", "conv"): verdict[b] = {"ci_above_0": lo > 0 and (d.mean() - ci(d)) > 0, "f1_ok": df_f1.mean() >= -0.5, "worst_ok": df_w.mean() >= -0.5}
print("\n".join(lines))
better = any(v["ci_above_0"] and v["f1_ok"] and v["worst_ok"] for v in verdict.values())
vt = f"Pre-registered criterion (gen_f5 better than conv: CI of paired accuracy diff entirely > 0 in >=1 budget AND macro-F1 / worst-class recall not degraded >-0.5 pt): {'MET' if better else 'NOT MET'}  {verdict}"
print(vt); (base / "comparisons.txt").write_text("\n".join(lines) + "\n" + vt + "\n")
