"""Classification figures for the report / slides: training curves, test accuracy summary, confusion matrices (test), real vs synthetic samples, synthetic label-check quality."""
import json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from common import *
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
CC = {"real": S[0], "conv": S[1], "gen_f5": S[2], "gen_f1": S[3], "gen_u5": S[4], "convgen_f5": S[5]}
CN = {"real": "Real only (C1)", "conv": "Conventional aug (C2)", "gen_f5": "Generative aug, filtered 5× (C3)", "gen_f1": "Generative, filtered 1×", "gen_u5": "Generative, unfiltered 5× (C5)", "convgen_f5": "Conv + generative (C4)"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
FIG = RESULTS / "figures"; ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))

# 1. training curves (train and validation loss) -- per seed thin lines
fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), sharey="col")
for i, b in enumerate(["b100", "b500"]):
    for cond in ["real", "conv", "gen_f5"]:
        for s in SEEDS:
            h = json.load(open(RESULTS / "runs" / f"{b}_{cond}_seed{s}" / "result.json"))["history"]; ep = [e["epoch"] for e in h]
            axs[i, 0].plot(ep, [e["train_loss"] for e in h], color=CC[cond], lw=1, alpha=.55, label=CN[cond] if s == 0 else None)
            axs[i, 1].plot(ep, [e["val_loss"] for e in h], color=CC[cond], lw=1, alpha=.55)
    axs[i, 0].set_title(f"{b}: training loss", loc="left", fontsize=10); axs[i, 1].set_title(f"{b}: validation loss (early-stopping signal)", loc="left", fontsize=10)
    for ax in axs[i]: ax.set_xlabel("epoch"); ax.grid(color=GRID, lw=.7); ax.set_yscale("log")
axs[0, 0].set_ylabel("cross-entropy (log scale)"); axs[1, 0].set_ylabel("cross-entropy (log scale)"); axs[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Training and validation loss (5 seeds per condition; one line per seed; training loss of C2 includes augmentation, C3 includes synthetic images)", x=.01, ha="left", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIG / "cls_training_curves.png", dpi=160); plt.close(fig)

# 2. test accuracy summary
r = pd.read_csv(RESULTS / "test_eval" / "runs.csv"); order = ["real", "conv", "gen_f5", "gen_f1", "gen_u5", "convgen_f5"]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, b in zip(axs, ["b100", "b500"]):
    for k, cond in enumerate(order):
        v = r[(r.budget == b) & (r.cond == cond)].acc.values * 100
        ax.bar(k, v.mean(), .72, yerr=ci(v), color=CC[cond], error_kw=dict(lw=1, ecolor=INK2, capsize=3))
        ax.text(k, v.mean() + ci(v) + .05, f"{v.mean():.2f}", ha="center", fontsize=8.2)
    lo = 94 if b == "b100" else 97.6; ax.set_ylim(lo, 100 if b == "b500" else 99); ax.set_xticks(range(6)); ax.set_xticklabels(["Real", "Conv aug", "Gen\nfiltered 5×", "Gen\nfiltered 1×", "Gen\nunfiltered 5×", "Conv +\ngen"], fontsize=8)
    ax.set_title(f"{b}: official test accuracy (%)", loc="left", fontsize=10); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
fig.suptitle("Official MNIST test set, mean ± 95% CI over 5 seeds (y-axis truncated; evaluated once with the frozen configuration)", x=.01, ha="left", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(FIG / "cls_test_accuracy.png", dpi=160); plt.close(fig)

# 3. confusion matrices (test), row-normalized error rates (diagonal removed), summed over seeds
fig, axs = plt.subplots(2, 3, figsize=(11.5, 7.4))
for i, b in enumerate(["b100", "b500"]):
    for j, cond in enumerate(["real", "conv", "gen_f5"]):
        cm = sum(np.array(json.load(open(RESULTS / "test_eval" / f"{b}_{cond}_seed{s}" / "result.json"))["confusion"]) for s in SEEDS).astype(float)
        err = cm / cm.sum(1, keepdims=True); np.fill_diagonal(err, 0); ax = axs[i, j]
        im = ax.imshow(err * 100, cmap="magma_r", vmin=0, vmax=3 if b == "b100" else 1.5)
        ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{b}: {CN[cond].split(' (')[0]}", loc="left", fontsize=10)
        for t in range(10):
            for p_ in range(10):
                if err[t, p_] * 100 >= (1.3 if b == "b100" else .65): ax.text(p_, t, f"{err[t, p_] * 100:.1f}", ha="center", va="center", fontsize=6.5, color="white")
    fig.colorbar(im, ax=axs[i], shrink=.8, label="% of true class")
fig.suptitle("Test-set confusion: percent of each true class predicted as another class (diagonal removed; 5 seeds pooled)", x=.01, ha="left", fontsize=9.5, color=INK2)
fig.savefig(FIG / "cls_confusion_test.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# 4. real vs synthetic samples (filtered), b500 and b100, seed 0
xtr, ytr, _, _ = load_trainval()
fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.6))
for ax, b in zip(axs, ["b100", "b500"]):
    idx = budget_indices(b, 0); xr, yr = xtr[idx], ytr[idx]; z = np.load(RESULTS / "cvae" / f"{b}_seed0" / "synthetic_filtered.npz"); xs, ys = z["x"], z["y"]; rng = np.random.RandomState(3)
    rows = []
    for c in range(10):
        a_ = xr[rng.choice(np.where(yr == c)[0], 6, replace=False)]; b_ = xs[rng.choice(np.where(ys == c)[0], 6, replace=False)]
        rows.append(np.concatenate([np.concatenate(list(a_), 1), np.ones((28, 6)) * .5, np.concatenate(list(b_), 1)], 1))
    ax.imshow(np.concatenate(rows, 0), cmap="gray", vmin=0, vmax=1); ax.axis("off")
    ax.set_title(f"{b} (seed 0)\nleft: REAL training images | right: cVAE SYNTHETIC (label-checked)\nrows = digits 0–9", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "cls_real_vs_synthetic.png", dpi=150); plt.close(fig)

# 5. synthetic label-check quality
fs = json.load(open(RESULTS / "synthetic_filter_summary.json")); fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (b, pc) in zip(axs, [("b100", 500), ("b500", 2500)]):
    k = np.array([x["kept_per_class"] for x in fs if x["budget"] == b]) / pc * 100
    ax.bar(range(10), k.mean(0), .7, yerr=[ci(k[:, c]) for c in range(10)], color=S[2], error_kw=dict(lw=1, ecolor=INK2, capsize=2)); ax.set_xticks(range(10)); ax.set_xlabel("intended digit")
    ax.set_ylim(80, 100.5); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); ax.set_title(f"{b}: % of cVAE samples kept by the label check (judge agrees, conf ≥ 0.9)", loc="left", fontsize=9.5)
axs[0].set_ylabel("kept (%)"); fig.tight_layout(); fig.savefig(FIG / "cls_synthetic_label_check.png", dpi=160); plt.close(fig)
print("done")
