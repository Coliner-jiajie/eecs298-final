"""Gap 4: per-class bias analysis from stored per-class recall and confusion matrices.
--source runs (validation, stored by train_classifier.py) or test_eval (written by the final test evaluation, same schema)."""
import argparse, glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from common import RESULTS
p = argparse.ArgumentParser(); p.add_argument("--source", default="runs"); p.add_argument("--tag", default="val"); a = p.parse_args()
ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
rows, conf = [], {}
for f in glob.glob(str(RESULTS / a.source / "*" / "result.json")):
    j = json.load(open(f)); r = j["val"] if "val" in j else j; args = r["args"]
    cond = args["cond"] + args["tag"]; b = args["budget"]
    for c, v in enumerate(r["per_class_recall"]): rows.append({"budget": b, "cond": cond, "seed": args["seed"], "digit": c, "recall": v})
    conf.setdefault((b, cond), []).append(np.array(r["confusion"]))
df = pd.DataFrame(rows); df.to_csv(RESULTS / f"per_class_recall_{a.tag}.csv", index=False)
CN = {"real": "Real only", "conv": "Conv aug", "gen_f5": "Gen aug (cVAE)"}
out = []
for b in ["b100", "b500"]:
    t = df[df.budget == b].pivot_table(index="digit", columns="cond", values="recall")
    for cond in ["real", "conv", "gen_f5"]:
        w = t[cond].idxmin(); out.append(f"{b} {cond}: worst digit {w} (recall {t[cond].min():.3f}), best {t[cond].idxmax()} ({t[cond].max():.3f}), spread {t[cond].max() - t[cond].min():.3f}")
    for cond in ["conv", "gen_f5"]:
        diffs = []
        for c in range(10):
            r = df[(df.budget == b) & (df.digit == c)]; g = r[r.cond == cond].set_index("seed").recall; base = r[r.cond == "real"].set_index("seed").recall; x = (g - base).values
            diffs.append((c, x.mean(), ci(x)))
        sig = [f"{c}:{m:+.3f}±{h:.3f}" for c, m, h in diffs if abs(m) > h]
        out.append(f"{b} {cond}-real per-digit recall change with CI excluding 0: {', '.join(sig) if sig else 'none'}")
    for cond in ["real", "gen_f5"]:
        cm = np.sum(conf[(b, cond)], axis=0).astype(float); np.fill_diagonal(cm, 0); idx = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:4], cm.shape))[0]
        out.append(f"{b} {cond} top confusions (true→pred: count over 5 seeds): " + ", ".join(f"{i}→{j}:{int(cm[i, j])}" for i, j in idx))
print("\n".join(out)); open(RESULTS / f"bias_summary_{a.tag}.txt", "w").write("\n".join(out))
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, b in zip(axs, ["b100", "b500"]):
    t = df[df.budget == b].groupby(["digit", "cond"]).recall.mean().unstack("cond")[["real", "conv", "gen_f5"]]
    im = ax.imshow(t.T.values, cmap="viridis", vmin=.85, vmax=1.0, aspect="auto"); ax.set_xticks(range(10)); ax.set_xticklabels(range(10)); ax.set_xlabel("digit class")
    ax.set_yticks(range(3)); ax.set_yticklabels([CN[c] for c in t.columns]); ax.set_title(f"{b}: per-class recall ({a.tag}, mean of 5 seeds)", loc="left", fontsize=10)
    for i in range(3):
        for j in range(10): ax.text(j, i, f"{t.values[j, i] * 100:.0f}", ha="center", va="center", color="white" if t.values[j, i] < .93 else "black", fontsize=8)
fig.colorbar(im, ax=axs, shrink=.8, label="recall"); fig.savefig(RESULTS / "figures" / f"bias_per_class_recall_{a.tag}.png", dpi=160, bbox_inches="tight")
