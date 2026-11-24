"""Gap 1: attribution maps for correctly vs incorrectly classified digits (side by side).
Gap 2: failure cases - maps that stay visually similar after FULL parameter randomization (+ quantified failure rate).
Explains the model's PREDICTED class. Development split = validation (use --split test after freezing)."""
import argparse, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from saliency_lib import *
p = argparse.ArgumentParser(); p.add_argument("--split", default="val", choices=["val", "test"]); a = p.parse_args()
SUF = "" if a.split == "val" else f"_{a.split}"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK})
dev = device(); _, _, xall, yall = eval_images(a.split, 1); Xall = torch.tensor(xall).unsqueeze(1).to(dev)
SHOW = ["gradient", "smoothgrad", "ig", "guided_backprop", "gradcam"]; LAB = {"gradient": "Gradient", "smoothgrad": "Gradient-SG", "ig": "IG", "guided_backprop": "Guided BP", "gradcam": "GradCAM", "gradxinput": "Grad⊙Input", "guided_gradcam": "Guided GradCAM"}
CN = {"real": "Real only", "conv": "Conventional aug", "gen_f5": "Generative aug (cVAE)"}


def norm(m): return m / (np.abs(m).max() + 1e-12)


# ---------- Gap 1: correct vs incorrect ----------
for cond in ["real", "gen_f5"]:
    m = load_model(run_path("b500", cond, 0), dev)
    with torch.no_grad(): pr = torch.softmax(torch.cat([m(Xall[i:i + 2000]) for i in range(0, len(Xall), 2000)]), 1).cpu().numpy()
    pred, conf = pr.argmax(1), pr.max(1); rng = np.random.RandomState(11)
    wrong = rng.permutation(np.where(pred != yall)[0])[:6]
    right = np.array([rng.choice(np.where((pred == yall) & (yall == yall[w]))[0]) for w in wrong])   # correct examples with the same TRUE digit as each error
    rows = [("correct", i) for i in right] + [("error", i) for i in wrong]
    fig, axs = plt.subplots(len(rows), 1 + len(SHOW), figsize=(1.35 * (1 + len(SHOW)), 1.35 * len(rows) + .8))
    for r, (g, i) in enumerate(rows):
        X = Xall[i:i + 1]; c = torch.tensor([int(pred[i])]).to(dev)
        axs[r, 0].imshow(xall[i], cmap="gray"); axs[r, 0].axis("off")
        axs[r, 0].set_title(f"{g}: true {yall[i]}, pred {pred[i]}\nconf {conf[i]:.2f}", fontsize=6.5, color=("#008300" if g == "correct" else "#c0392b"), loc="left")
        for k, mt in enumerate(SHOW):
            at = norm(attribute(m, X, c, mt, gen=torch.Generator(device=dev).manual_seed(1)).cpu().numpy()[0]); ax = axs[r, k + 1]; ax.axis("off")
            ax.imshow(at, cmap="RdBu_r", vmin=-1, vmax=1)
            if r == 0: ax.set_title(LAB[mt], fontsize=8, color=INK2)
    fig.suptitle(f"Attribution (signed) for the PREDICTED class — correct (top 6) vs incorrect (bottom 6) digits   [{CN[cond]}, b500, seed 0, {a.split} images]", x=.01, ha="left", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(RESULTS / "figures" / f"cases_correct_vs_error_{cond}{SUF}.png", dpi=150); plt.close(fig)

# ---------- Gap 2: failure cases after FULL randomization ----------
xs, ys, _, _ = eval_images(a.split, 30); X = torch.tensor(xs).unsqueeze(1).to(dev); rows = []; keep = {}
for b in ["b100", "b500"]:
    for cond in ["real", "conv", "gen_f5"]:
        for s in SEEDS:
            m0 = load_model(run_path(b, cond, s), dev)
            with torch.no_grad(): pred = m0(X).argmax(1)
            mr = randomize(m0, LAYERS_OUT_TO_IN, seed=1000 + 10 * s + 6)    # same seed convention as exp_sanity_param (stage 6)
            for mt in METHODS:
                g = lambda: torch.Generator(device=dev).manual_seed(1)
                a0 = batched(m0, X, pred, mt, gen=g()).cpu().numpy(); ar = batched(mr, X, pred, mt, gen=g()).cpu().numpy()
                s_abs = spearman(np.abs(a0), np.abs(ar)); s_sg = spearman(a0, ar); ss = ssim(a0, ar, signed=False); fg = spearman_fg(np.abs(a0), np.abs(ar), xs)
                rows.append({"budget": b, "cond": cond, "seed": s, "method": mt, "n": len(xs), "mean_ssim_abs": ss.mean(),
                             "frac_ssim_abs_gt_0.5": float((ss > .5).mean()), "frac_spearman_abs_gt_0.9": float((s_abs > .9).mean()),
                             "frac_signed_gt_0.5": float((s_sg > .5).mean()), "frac_fg_gt_0.5": float(np.nanmean(fg > .5))})
                if (b, cond, s) == ("b500", "real", 0): keep[mt] = (a0, ar, ss, pred.cpu().numpy())
df = pd.DataFrame(rows); df.to_csv(RESULTS / "saliency" / f"failure_rate_{a.split}.csv", index=False)
print(df[df.budget == "b500"].groupby(["method", "cond"])[["mean_ssim_abs", "frac_ssim_abs_gt_0.5", "frac_spearman_abs_gt_0.9", "frac_signed_gt_0.5", "frac_fg_gt_0.5"]].mean().round(3).to_string())
pick = ["gradient", "gradxinput", "ig", "guided_backprop"]; n_ex = 5
fig, axs = plt.subplots(1 + 2 * len(pick), n_ex, figsize=(1.6 * n_ex, 1.45 * (1 + 2 * len(pick)) + .6))
idx = np.argsort(-keep["ig"][2])[:n_ex]       # images where IG stays most similar after full randomization
for j, i in enumerate(idx):
    axs[0, j].imshow(xs[i], cmap="gray"); axs[0, j].axis("off"); axs[0, j].set_title(f"digit {ys[i]}", fontsize=8, color=INK2)
    for r, mt in enumerate(pick):
        a0, ar, ss, _ = keep[mt]
        for q, (arr, tag) in enumerate([(a0, "trained"), (ar, "fully randomized")]):
            ax = axs[1 + 2 * r + q, j]; ax.axis("off"); ax.imshow(np.abs(norm(arr[i])), cmap="gray_r", vmin=0, vmax=1)
            if j == 0: ax.text(-.08, .5, f"{LAB[mt]}\n{tag}", transform=ax.transAxes, ha="right", va="center", fontsize=7)
            if q == 1: ax.set_title(f"SSIM(|map|)={ss[i]:.2f}", fontsize=6.5, color=INK2)
fig.suptitle(f"Failure cases: the {n_ex} images whose IG map stays most similar after FULL parameter\nrandomization (b500, real only, seed 0, {a.split} images; |map| shown, each map normalized)", x=.01, ha="left", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(.09, 0, 1, .96)); fig.savefig(RESULTS / "figures" / f"cases_failure_after_randomization{SUF}.png", dpi=150); plt.close(fig)
print("done")
