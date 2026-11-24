import sys as _sys
SPLIT = _sys.argv[_sys.argv.index("--split") + 1] if "--split" in _sys.argv else "val"
SPLITNAME = {"val": "validation", "test": "TEST"}[SPLIT]
"""Paper-Fig.5-style figures for the data (label) randomization test."""
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from saliency_lib import *
FIGDIR = RESULTS / "figures" / ("" if SPLIT == "val" else SPLIT); FIGDIR.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]; CCOL = {"real": SERIES[0], "gen_f5": SERIES[2]}; CNAME = {"real": "Real only", "gen_f5": "Generative aug (cVAE)"}
SHORT = {"gradient": "Gradient", "smoothgrad": "Gradient\n-SG", "gradxinput": "Gradient\n⊙Input", "ig": "Integrated\nGradients", "guided_backprop": "Guided\nBackprop", "gradcam": "GradCAM", "guided_gradcam": "Guided\nGradCAM"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
d = pd.read_csv(RESULTS / "saliency" / f"sanity_label_{SPLIT}.csv")
fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.4), sharey="row")
for i, b in enumerate(["b100", "b500"]):
    for j, col in enumerate(["spearman_abs", "spearman_signed"]):
        ax = axs[i, j]; w = .36
        for k, cond in enumerate(["real", "gen_f5"]):
            v = [d[(d.budget == b) & (d.cond == cond) & (d.method == m)][col].values for m in METHODS]
            ax.bar(np.arange(len(METHODS)) + (k - .5) * (w + .02), [x.mean() for x in v], w, yerr=[ci(x) for x in v], color=CCOL[cond], label=CNAME[cond], error_kw=dict(lw=1, ecolor=INK2, capsize=2))
        ax.axhline(0, color=INK2, lw=1); ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([SHORT[m] for m in METHODS], fontsize=8); ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, lw=.8)
        ax.set_title(f"{b}: {'absolute' if col == 'spearman_abs' else 'signed'} Spearman, true-label vs random-label model", loc="left", fontsize=10.5)
axs[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right"); axs[0, 0].set_ylim(-.1, 1.15)
fig.suptitle(f"Data randomization test (paper Fig. 5 analogue)   [same 300 {SPLITNAME} images; mean ± 95% CI over 5 seeds]", x=.01, ha="left", fontsize=10.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIGDIR / "sanity_label_spearman.png", dpi=170); plt.close(fig)

# maps: true-label vs random-label model for one digit "0" (as in the paper), b500, real only and generative aug
dev = device(); xs, ys, _, _ = eval_images(SPLIT, 30); sel = int(np.where(ys == 0)[0][1]); X = torch.tensor(xs[sel:sel + 1]).unsqueeze(1).to(dev)
for cond in ["real", "gen_f5"]:
    mt_ = load_model(run_path("b500", cond, 0), dev); mr_ = load_model(RESULTS / "runs_randlabel" / f"b500_{cond}_seed0" / "model.pt", dev)
    with torch.no_grad(): pred = mt_(X).argmax(1)
    fig, axs = plt.subplots(len(METHODS), 5, figsize=(7.4, 10.2))
    for r, m in enumerate(METHODS):
        g = lambda: torch.Generator(device=dev).manual_seed(1)
        at = attribute(mt_, X, pred, m, gen=g()).cpu().numpy()[0]; ar = attribute(mr_, X, pred, m, gen=g()).cpu().numpy()[0]
        at, ar = at / (np.abs(at).max() + 1e-12), ar / (np.abs(ar).max() + 1e-12)
        for c, (im, cm, lo) in enumerate([(xs[sel], "gray", 0), (np.abs(at), "gray_r", 0), (np.abs(ar), "gray_r", 0), (at, "RdBu_r", -1), (ar, "RdBu_r", -1)]):
            ax = axs[r, c]; ax.axis("off"); ax.imshow(im, cmap=cm, vmin=lo, vmax=1 if c else None)
            if r == 0: ax.set_title(["input", "|map|\ntrue labels", "|map|\nrandom labels", "signed\ntrue labels", "signed\nrandom labels"][c], fontsize=8.5, color=INK2)
        axs[r, 0].text(-.1, .5, SHORT[m].replace("\n", " "), transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=8.5)
    fig.suptitle(f"True vs random-label model, digit 0 ({CNAME[cond]}, b500, seed 0)", x=.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(.1, 0, 1, .97)); fig.savefig(FIGDIR / f"sanity_label_maps_{cond}.png", dpi=150); plt.close(fig)
print("done")
