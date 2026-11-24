import sys as _sys
SPLIT = _sys.argv[_sys.argv.index("--split") + 1] if "--split" in _sys.argv else "val"
SPLITNAME = {"val": "validation", "test": "TEST"}[SPLIT]
"""Figures for the parameter-randomization sanity check (paper-style: Fig.2 maps, Fig.3/4 curves) + condition comparison."""
import sys, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from saliency_lib import *
FIGDIR = RESULTS / "figures" / ("" if SPLIT == "val" else SPLIT); FIGDIR.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]   # categorical slots 1..7 (fixed order)
MCOL = dict(zip(METHODS, SERIES)); CCOL = {"real": SERIES[0], "conv": SERIES[1], "gen_f5": SERIES[2]}
CNAME = {"real": "Real only", "conv": "Conventional aug", "gen_f5": "Generative aug (cVAE)"}
SHORT = {"gradient": "Gradient", "smoothgrad": "Gradient\n-SG", "gradxinput": "Gradient\n⊙Input", "ig": "Integrated\nGradients", "guided_backprop": "Guided\nBackprop", "gradcam": "GradCAM", "guided_gradcam": "Guided\nGradCAM"}
MARK = {"gradient": "o", "smoothgrad": "s", "gradxinput": "^", "ig": "v", "guided_backprop": "D", "gradcam": "P", "guided_gradcam": "X"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
d = pd.read_csv(RESULTS / "saliency" / f"sanity_param_{SPLIT}.csv"); c = d[d["mode"] == "cascade"]
XL = ["original", "fc2", "fc1", "conv4", "conv3", "conv2", "conv1"]
ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))


def curve_panel(ax, budget, cond, col, title):
    for m in METHODS:
        g = c[(c.budget == budget) & (c.cond == cond) & (c.method == m)].groupby("stage")[col]
        mu = np.r_[1.0, g.mean().values]; hw = np.r_[0.0, g.apply(lambda x: ci(x.values)).values]
        ax.plot(range(7), mu, color=MCOL[m], marker=MARK[m], ms=5, lw=2, label=PAPER_NAMES[m], ls="-" if m != "ig" else (0, (4, 2)))
        ax.fill_between(range(7), mu - hw, mu + hw, color=MCOL[m], alpha=.12, lw=0)
    ax.axhline(0, color=INK2, lw=1, ls=":"); ax.set_xticks(range(7)); ax.set_xticklabels(XL, rotation=30)
    ax.set_ylim(-.15, 1.05); ax.set_title(title, loc="left", fontsize=11, color=INK); ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_xlabel("cascading randomization (output → input layers)")


for budget in ["b500", "b100"]:
    for cond in ["real", "gen_f5"]:
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
        curve_panel(ax[0], budget, cond, "spearman_abs", "Spearman rank correlation, absolute value"); curve_panel(ax[1], budget, cond, "spearman_signed", "Spearman rank correlation, signed (no abs)")
        ax[0].set_ylabel("correlation with original map"); ax[1].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=1)
        fig.suptitle(f"MNIST CNN ({CNAME[cond]}, {budget}): saliency vs. parameter randomization   [{SPLITNAME} images, mean ± 95% CI over 5 seeds]", x=.01, ha="left", fontsize=10.5, color=INK2)
        fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(FIGDIR / f"sanity_cascade_spearman_{budget}_{cond}.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    curve_panel(ax[0], budget, "real", "ssim", "SSIM (signed maps, normalized to [-1,1])"); curve_panel(ax[1], budget, "real", "hog", "HOG similarity (Pearson)")
    ax[0].set_ylabel("similarity to original map"); ax[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle(f"MNIST CNN (Real only, {budget}): structural similarity under cascading randomization [mean ± 95% CI]", x=.01, ha="left", fontsize=10.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(FIGDIR / f"sanity_cascade_ssim_hog_{budget}.png", dpi=170); plt.close(fig)

# --- condition comparison at full randomization (b100, b500) ---
fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.4), sharey="row")
for i, b in enumerate(["b100", "b500"]):
    for j, col in enumerate(["spearman_abs", "spearman_signed"]):
        ax = axs[i, j]; f = c[(c.budget == b) & (c.stage == 6)]; w = .26
        for k, cond in enumerate(["real", "conv", "gen_f5"]):
            vals = [f[(f.cond == cond) & (f.method == m)][col].values for m in METHODS]
            ax.bar(np.arange(len(METHODS)) + (k - 1) * (w + .02), [v.mean() for v in vals], w, yerr=[ci(v) for v in vals], color=CCOL[cond], label=CNAME[cond], error_kw=dict(lw=1, ecolor=INK2, capsize=2))
        ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([SHORT[m] for m in METHODS], fontsize=8)
        ax.set_title(f"{b}: {'absolute' if col == 'spearman_abs' else 'signed'} Spearman after FULL randomization", loc="left", fontsize=10.5); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
axs[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0))
fig.suptitle(f"Sanity-check outcomes after full randomization, by training condition   [{SPLITNAME} images, mean ± 95% CI over 5 seeds]", x=.01, ha="left", fontsize=10.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIGDIR / "sanity_conditions_full_randomization.png", dpi=170); plt.close(fig)

# --- paper Fig.2-style map grid (abs and diverging) ---
dev = device(); xs, ys, _, _ = eval_images(SPLIT, 30); sel = int(np.where(ys == 4)[0][2])
X = torch.tensor(xs[sel:sel + 1]).unsqueeze(1).to(dev); m0 = load_model(run_path("b500", "real", 0), dev)
with torch.no_grad(): pred = m0(X).argmax(1)
print("map-grid digit true", int(ys[sel]), "pred", int(pred))
stages = [[]] + [LAYERS_OUT_TO_IN[:k] for k in range(1, 7)]
for kind in ["abs", "diverging"]:
    fig, axs = plt.subplots(len(METHODS), 8, figsize=(11.6, 10.4)); 
    for r, mt in enumerate(METHODS):
        for k, layers in enumerate(stages):
            mm = m0 if not layers else randomize(m0, layers, seed=1000 + k)
            a = attribute(mm, X, pred, mt, gen=torch.Generator(device=dev).manual_seed(1)).cpu().numpy()[0]; a = a / (np.abs(a).max() + 1e-12)
            ax = axs[r, k + 1]; ax.axis("off")
            ax.imshow(np.abs(a) if kind == "abs" else a, cmap="gray_r" if kind == "abs" else "RdBu_r", vmin=0 if kind == "abs" else -1, vmax=1)
            if r == 0: ax.set_title(XL[k], fontsize=9, color=INK2)
        axs[r, 0].imshow(xs[sel], cmap="gray"); axs[r, 0].axis("off"); axs[r, 0].text(-.15, .5, PAPER_NAMES[mt], transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=9)
    axs[0, 0].set_title("input", fontsize=9, color=INK2)
    fig.suptitle(f"Cascading randomization on the MNIST CNN (digit {int(ys[sel])}; {'absolute-value' if kind=='abs' else 'diverging, red=positive'} visualization, each map normalized)", x=.01, ha="left", fontsize=10.5, color=INK2)
    fig.tight_layout(rect=(.06, 0, 1, .96)); fig.savefig(FIGDIR / f"sanity_cascade_maps_{kind}.png", dpi=150); plt.close(fig)
print("figures done")
