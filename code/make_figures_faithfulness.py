import sys as _sys
SPLIT = _sys.argv[_sys.argv.index("--split") + 1] if "--split" in _sys.argv else "val"
SPLITNAME = {"val": "validation", "test": "TEST"}[SPLIT]
"""Curves + summary for exp_faithfulness_v2 (written, not yet run)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from saliency_lib import METHODS, PAPER_NAMES
from common import RESULTS
FIGDIR = RESULTS / "figures" / ("" if SPLIT == "val" else SPLIT); FIGDIR.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]; MCOL = dict(zip(METHODS, SERIES))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
cv = pd.read_csv(RESULTS / "saliency" / f"faithfulness_v2_curves_{SPLIT}.csv")
for budget in ["b500", "b100"]:
    for mode in ["stroke_only", "all_pixels"]:
        reps = [r for r in ["zero", "white", "blur", "noise"] if ((cv["mode"] == mode) & (cv["replace"] == r)).any()]; fig, axs = plt.subplots(2, len(reps), figsize=(3.6 * len(reps), 6.4), sharey=True)
        for j, rep in enumerate(reps):
            for i, kind in enumerate(["deletion", "insertion"]):
                ax = axs[i, j]; d = cv[(cv.budget == budget) & (cv["mode"] == mode) & (cv["replace"] == rep) & (cv.kind == kind) & (cv.cond == "real")]
                for mt in METHODS:
                    g = d[(d.method == mt) & (d.order == "top_first")].groupby("frac").prob.mean(); ax.plot(g.index, g.values, color=MCOL[mt], lw=1.8, label=PAPER_NAMES[mt])
                g = d[(d.method == "random")].groupby("frac").prob.mean(); ax.plot(g.index, g.values, color=INK2, lw=1.8, ls="--", label="random order")
                g = d[(d.method == "ig") & (d.order == "least_first")].groupby("frac").prob.mean(); ax.plot(g.index, g.values, color=MCOL["ig"], lw=1.2, ls=":", label="IG, least-important first")
                ax.set_title(f"{kind}, replace={rep}", fontsize=9.5, loc="left"); ax.grid(color=GRID, lw=.7); ax.set_xlabel("fraction of area edited")
        axs[0, 0].set_ylabel("P(predicted class)"); axs[1, 0].set_ylabel("P(predicted class)"); axs[0, -1].legend(fontsize=7, frameon=False)
        fig.suptitle(f"Deletion / insertion ({budget}, Real only, region mode: {mode})   [{SPLITNAME} images, mean over 5 seeds]", x=.01, ha="left", fontsize=10, color=INK2)
        fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIGDIR / f"faithfulness_curves_{budget}_{mode}.png", dpi=150); plt.close(fig)
print("done")
