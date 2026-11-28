"""Figure for the post-hoc mechanism analysis (validation only): results/figures/mechanism_why_conventional.png"""
import json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS, FIG

S = json.load(open(RESULTS / "mechanism" / "mechanism_summary.json"))
BL, OR, TE, GR = "#2A78D6", "#EB6834", "#1BAF7A", "#8A93A6"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
panels = [("Diversity within a class\n(mean pairwise distance, higher = more varied)", [("New real\n(val)", "V_div", BL), ("Conventional\naug.", "A_div", OR), ("cVAE\n(checked)", "Sf_div", TE)], None),
          ("Difficulty for the real-only model\n(cross-entropy, higher = more to learn)", [("New real\n(val)", "V_c1_ce", BL), ("Conventional\naug.", "A_c1_ce", OR), ("cVAE\n(checked)", "Sf_c1_ce", TE)], None),
          ("Sharpness\n(mean neighbour-pixel difference)", [("Real", "real_sharp", BL), ("Conventional\naug.", "A_sharp", OR), ("cVAE\n(checked)", "Sf_sharp", TE)], None),
          ("Validation accuracy (%)\ntrained on real only vs cVAE images only", [("Real\nsubset only", "c1_val_acc", BL), ("cVAE images\nonly (5×)", "tstr_val_acc", TE)], 100)]
w = 0.38
for ax, (title, items, scale) in zip(axs, panels):
    for bi, b in enumerate(["b100", "b500"]):
        for i, (lab, k, c) in enumerate(items):
            m, ci = S[b][k]["mean"] * (scale or 1), S[b][k]["ci95"] * (scale or 1)
            x = i + (bi - 0.5) * w
            ax.bar(x, m, w * 0.92, color=c, alpha=1.0 if bi == 0 else 0.55, yerr=ci, capsize=3, ecolor="#333")
            ax.text(x, m + ci, f"{m:.3f}" if m < 1 else f"{m:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _, _ in items], fontsize=10); ax.set_title(title, fontsize=11)
    if scale: ax.set_ylim(88, 100)
    else: ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
fig.suptitle("Why conventional augmentation helped more: properties of the extra training images   [VALIDATION only, post-hoc; solid = b100, light = b500; mean ± 95% CI over 5 seeds]", fontsize=11, color="#444", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(FIG / "mechanism_why_conventional.png", dpi=200); print("saved")
