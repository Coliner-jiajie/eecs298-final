import sys as _sys
SPLIT = _sys.argv[_sys.argv.index("--split") + 1] if "--split" in _sys.argv else "val"
SPLITNAME = {"val": "validation", "test": "TEST"}[SPLIT]
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from common import *
import importlib.util
FIGDIR = RESULTS / "figures" / ("" if SPLIT == "val" else SPLIT); FIGDIR.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; CC = {"real": S[0], "conv": S[1], "gen_f5": S[2], "convgen_f5": S[3]}
CN = {"real": "Real only", "conv": "Conventional aug", "gen_f5": "Generative aug (cVAE)", "convgen_f5": "Conv + generative"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))

# ---- robustness ----
d = pd.read_csv(RESULTS / "saliency" / f"robustness_{SPLIT}.csv")
PN = [("gauss_noise", "Gaussian pixel noise (σ)", [0, .1, .2, .3]), ("rotation_deg", "Rotation (degrees, ±)", [0, 15, 30]), ("shift_px", "Translation (pixels, 4 directions)", [0, 2, 4]), ("thickness", "Stroke thickness (−1 erode, +1 dilate)", [-1, 0, 1])]
fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), sharey="row")
for i, b in enumerate(["b100", "b500"]):
    base = d[(d.budget == b) & (d.perturbation == "none")]
    for j, (kind, title, lv) in enumerate(PN):
        ax = axs[i, j]
        for cond in ["real", "conv", "gen_f5", "convgen_f5"]:
            ys_, hs = [], []
            for l in lv:
                r = d[(d.budget == b) & (d.cond == cond) & (((d.perturbation == kind) & (d.level == l)) | ((l == 0) & (d.perturbation == "none")))]; v = r.acc.values * 100; ys_.append(v.mean()); hs.append(ci(v))
            ax.errorbar(lv, ys_, yerr=hs, color=CC[cond], marker="o", ms=4.5, lw=1.8, capsize=2, label=CN[cond], ls="--" if cond == "convgen_f5" else "-")
        ax.set_title(f"{b}: {title}", loc="left", fontsize=9.5); ax.grid(color=GRID, lw=.7); ax.set_xticks(lv)
axs[0, 0].set_ylabel("accuracy (%)"); axs[1, 0].set_ylabel("accuracy (%)"); axs[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(f"Robustness / distribution shift: accuracy on perturbed {SPLITNAME} images   [mean ± 95% CI over 5 seeds; evaluation only]", x=.01, ha="left", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIGDIR / "robustness_accuracy.png", dpi=160); plt.close(fig)

# ---- perturbation examples (verifies the perturbations visually) ----
spec = importlib.util.spec_from_file_location("rb", "exp_robustness.py")
_, _, xv, yv = load_trainval(); import torch.nn.functional as F
X = torch.tensor(xv[:1]).unsqueeze(1)
def rot(x, deg):
    t = np.deg2rad(deg); th = torch.tensor([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0]], dtype=torch.float32)[None]
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False)
def sh(x, dx, dy):
    p = F.pad(x, (abs(dx),) * 2 + (abs(dy),) * 2); H, W = x.shape[2:]; return p[:, :, abs(dy) - dy: abs(dy) - dy + H, abs(dx) - dx: abs(dx) - dx + W]
torch.manual_seed(0)
ex = [("original", X), ("noise 0.3", (X + .3 * torch.randn_like(X)).clamp(0, 1)), ("rot +30°", rot(X, 30)), ("shift +4 x", sh(X, 4, 0)), ("shift +4 y", sh(X, 0, 4)), ("dilate", F.max_pool2d(X, 3, 1, 1)), ("erode", -F.max_pool2d(-X, 3, 1, 1))]
fig, axs = plt.subplots(1, len(ex), figsize=(1.5 * len(ex), 1.9))
for ax, (n, im) in zip(axs, ex): ax.imshow(im[0, 0], cmap="gray", vmin=0, vmax=1); ax.axis("off"); ax.set_title(n, fontsize=8, color=INK2)
fig.savefig(FIGDIR / "robustness_perturbation_examples.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---- model-level stability ----
st = pd.read_csv(RESULTS / "saliency" / f"stability_stats_{SPLIT}.csv"); M = ["gradient", "smoothgrad", "gradxinput", "ig", "guided_backprop", "gradcam", "guided_gradcam"]
NM = {"gradient": "Gradient", "smoothgrad": "Gradient-SG", "gradxinput": "Grad⊙Input", "ig": "IG", "guided_backprop": "Guided BP", "gradcam": "GradCAM", "guided_gradcam": "Guided GradCAM"}
mm = st.groupby(["budget", "cond", "method", "seed"])[["loo_abs", "loo_fg"]].mean().reset_index()
fig, axs = plt.subplots(2, 2, figsize=(11.5, 6.6), sharey="row")
for j, col in enumerate(["loo_abs", "loo_fg"]):
    for i, b in enumerate(["b100", "b500"]):
        ax = axs[i, j]; w = .26
        for k, cond in enumerate(["real", "conv", "gen_f5"]):
            v = [mm[(mm.budget == b) & (mm.cond == cond) & (mm.method == m)][col].values for m in M]
            ax.bar(np.arange(len(M)) + (k - 1) * (w + .02), [x.mean() for x in v], w, yerr=[ci(x) for x in v], color=CC[cond], label=CN[cond], error_kw=dict(lw=1, ecolor=INK2, capsize=2))
        ax.set_xticks(range(len(M))); ax.set_xticklabels([NM[m].replace(" ", "\n", 1) for m in M], fontsize=7.5); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
        ax.set_title(f"{b}: cross-seed agreement, {'whole image, |map|' if col == 'loo_abs' else 'stroke pixels only, |map|'}", loc="left", fontsize=9.5)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9); axs[0, 0].set_ylim(0, 1.05)
fig.suptitle("Explanation stability across training seeds (model level: each model vs the 4 others; mean ± 95% CI, n = 5 models)", x=.01, ha="left", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, .04, 1, .95)); fig.savefig(FIGDIR / "stability_cross_seed_model_level.png", dpi=160); plt.close(fig)
print("done")
