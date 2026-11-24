"""Side-by-side: do the exploratory (validation-image) saliency findings replicate on the TEST images? Prints a compact report."""
import numpy as np, pandas as pd
from scipy import stats
from common import RESULTS
S = RESULTS / "saliency"; ci = lambda x: stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
R = lambda n, s: pd.read_csv(S / f"{n}_{s}.csv")
pd.set_option("display.width", 220)
def paired(df, col, b, m, A="gen_f5", B="real", extra=None):
    r = df[(df.budget == b) & (df.method == m)]
    if extra is not None: r = r[extra(r)]
    x = (r[r.cond == A].set_index("seed")[col] - r[r.cond == B].set_index("seed")[col]).values; return x.mean(), ci(x)
out = []
print("=== 1. parameter randomization, FULL cascade (b500, real): abs / signed Spearman, val vs test")
for s in ["val", "test"]:
    d = R("sanity_param", s); c = d[(d["mode"] == "cascade") & (d.stage == 6) & (d.budget == "b500") & (d.cond == "real")].groupby("method")[["spearman_abs", "spearman_signed"]].mean().round(3)
    print(s, {m: (r.spearman_abs, r.spearman_signed) for m, r in c.iterrows()})
print("\n=== 1b. gen_f5 - real after full cascade (paired, mean±CI): val vs test")
for s in ["val", "test"]:
    d = R("sanity_param", s); c = d[(d["mode"] == "cascade") & (d.stage == 6)]
    print(s, {f"{b}/{m[:6]}/{col[9:]}": f"{paired(c, col, b, m)[0]:+.3f}±{paired(c, col, b, m)[1]:.3f}" for b in ["b100", "b500"] for m in ["gradient", "guided_backprop", "gradcam"] for col in ["spearman_abs", "spearman_signed"]})
print("\n=== 2. label randomization, gen_f5 - real (paired): val vs test")
for s in ["val", "test"]:
    d = R("sanity_label", s); print(s, {f"{b}/{m[:6]}/{col[9:]}": f"{paired(d, col, b, m)[0]:+.3f}±{paired(d, col, b, m)[1]:.3f}" for b in ["b100", "b500"] for m in ["gradient", "guided_backprop"] for col in ["spearman_abs", "spearman_signed"]})
    c = d[(d.budget == "b500") & (d.cond == "real")].groupby("method")[["spearman_abs", "spearman_signed"]].mean().round(2); print("   b500 real:", {m: (r.spearman_abs, r.spearman_signed) for m, r in c.iterrows()})
print("\n=== 3. errors vs correct (ig rows): confidence, MC entropy, attribution inside-digit/entropy, b500")
for s in ["val", "test"]:
    e = R("errors", s); u = e[(e.method == "ig") & (e.budget == "b500")].groupby(["cond", "group"])[["confidence", "mc_entropy"]].mean().round(3)
    print(s, u.to_dict("index"))
    g = e[(e.budget == "b500")].groupby(["method", "group"])[["inside_digit", "attr_entropy"]].mean().round(3).unstack("group")
    print("   attr entropy correct vs error:", {m: (g.loc[m, ("attr_entropy", "correct")], g.loc[m, ("attr_entropy", "error")]) for m in g.index})
print("\n=== 4. faithfulness v2, stroke_only, normalized gain AUC_random - AUC_method, gen_f5 - real (zero / blur), paired")
for s in ["val", "test"]:
    d = R("faithfulness_v2", s); base = d[(d.method == "random") & (d.kind == "deletion")].set_index(["budget", "cond", "seed", "mode", "replace"]).auc.rename("rnd")
    x = d[(d.method != "random") & (d.kind == "deletion") & (d.order == "top_first")].join(base, on=["budget", "cond", "seed", "mode", "replace"]); x["gain"] = x.rnd - x.auc
    res = {}
    for b in ["b100", "b500"]:
        for rep in ["zero", "blur"]:
            for m in ["gradient", "ig", "guided_backprop"]:
                r = x[(x.budget == b) & (x["mode"] == "stroke_only") & (x["replace"] == rep) & (x.method == m)]; v = (r[r.cond == "gen_f5"].set_index("seed").gain - r[r.cond == "real"].set_index("seed").gain).values; res[f"{b}/{rep}/{m[:6]}"] = f"{v.mean():+.3f}±{ci(v):.3f}"
    print(s, res)
    rk = d[(d.budget == "b500") & (d.cond == "real") & (d.kind == "deletion") & (d.order == "top_first") & (d["mode"] == "stroke_only") & (d["replace"] == "zero")].groupby("method").auc.mean().sort_values().round(3)
    print("   ranking (stroke_only/zero, b500 real, low=better):", dict(rk))
print("\n=== 5. robustness: conv - real and gen_f5 - real (pts), b100 & b500")
for s in ["val", "test"]:
    d = R("robustness", s); d["pert"] = d.perturbation + "_" + d.level.map(lambda v: f"{v:g}"); res = {}
    for b in ["b100", "b500"]:
        for cond in ["conv", "gen_f5"]:
            for pt in ["rotation_deg_30", "shift_px_4", "gauss_noise_0.3", "thickness_-1"]:
                r = d[(d.budget == b) & (d.pert == pt)]; v = ((r[r.cond == cond].set_index("seed").acc - r[r.cond == "real"].set_index("seed").acc) * 100).values; res[f"{b}/{cond}/{pt}"] = f"{v.mean():+.1f}±{ci(v):.1f}"
    print(s, res)
print("\n=== 6. model-level stability (stroke-pixel loo_fg), gen_f5 - real and conv - real")
for s in ["val", "test"]:
    d = R("stability_stats", s); m = d.groupby(["budget", "cond", "method", "seed"])[["loo_abs", "loo_fg"]].mean().reset_index(); res = {}
    for b in ["b100", "b500"]:
        for A in ["gen_f5", "conv"]:
            for mt in ["gradient", "ig", "gradcam"]:
                r = m[(m.budget == b) & (m.method == mt)]; v = (r[r.cond == A].set_index("seed").loo_fg - r[r.cond == "real"].set_index("seed").loo_fg).values; res[f"{b}/{A}/{mt[:6]}"] = f"{v.mean():+.3f}±{ci(v):.3f}"
    print(s, res)
print("\n=== 7. failure rates after full randomization (b500, mean over conds/seeds): frac SSIM(|map|)>0.5 / abs Spearman>0.9 / signed>0.5")
for s in ["val", "test"]:
    d = R("failure_rate", s); g = d[d.budget == "b500"].groupby("method")[["frac_ssim_abs_gt_0.5", "frac_spearman_abs_gt_0.9", "frac_signed_gt_0.5"]].mean().round(2)
    print(s, {mm: tuple(r) for mm, r in g.iterrows()})
