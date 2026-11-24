"""Stratified 50k/10k split of the official 60k pool, budget subsets, and EDA."""
import json, hashlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from common import *

FIG.mkdir(parents=True, exist_ok=True)
x, y = load_raw(True)
xt, yt = load_raw(False)
idx = np.arange(len(y))
train_idx, val_idx = train_test_split(idx, test_size=10000, stratify=y, random_state=SPLIT_SEED)
train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)
assert len(set(train_idx) & set(val_idx)) == 0 and len(train_idx) == 50000 and len(val_idx) == 10000

arrs = {"train_idx": train_idx, "val_idx": val_idx}
ytr = y[train_idx]
for name, per_class in BUDGETS.items():
    for seed in SEEDS:
        if per_class is None:
            arrs[f"{name}_seed{seed}"] = np.arange(len(ytr)); continue
        rng = np.random.RandomState(1000 + seed)
        sel = np.concatenate([rng.choice(np.where(ytr == c)[0], per_class, replace=False) for c in range(10)])
        arrs[f"{name}_seed{seed}"] = np.sort(sel)
np.savez(SPLIT_FILE, **arrs)

# stats from the training split only (used for normalization)
mean, std = float(x[train_idx].mean()), float(x[train_idx].std())
freq = {k: np.bincount(v, minlength=10).tolist() for k, v in
        {"train": y[train_idx], "val": y[val_idx], "test": yt}.items()}
summary = {"split_seed": SPLIT_SEED, "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(yt),
           "train_mean": mean, "train_std": std, "class_freq": freq,
           "split_sha1": hashlib.sha1(train_idx.tobytes() + val_idx.tobytes()).hexdigest()}
json.dump(summary, open(DATA / "split_summary.json", "w"), indent=2)
print(json.dumps({k: summary[k] for k in ["n_train", "n_val", "n_test", "train_mean", "train_std", "split_sha1"]}, indent=2))
for k, v in freq.items(): print(k, v, "min/max", min(v), max(v))

# --- figures ---
fig, axes = plt.subplots(10, 10, figsize=(8, 8))
rng = np.random.RandomState(0)
for c in range(10):
    pick = rng.choice(np.where(y[train_idx] == c)[0], 10, replace=False)
    for j, p in enumerate(pick):
        ax = axes[c, j]; ax.imshow(x[train_idx][p], cmap="gray"); ax.axis("off")
    axes[c, 0].set_title(f"{c}", fontsize=8, loc="left")
plt.suptitle("Real MNIST training images (10 random per class)"); plt.tight_layout()
plt.savefig(FIG / "mnist_samples.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 3.5)); w = 0.27; cls = np.arange(10)
for i, (k, v) in enumerate(freq.items()):
    ax.bar(cls + (i - 1) * w, np.array(v) / sum(v) * 100, w, label=f"{k} (n={sum(v):,})")
ax.set_xticks(cls); ax.set_xlabel("digit class"); ax.set_ylabel("% of split"); ax.set_ylim(0, 14.5); ax.legend(ncol=3, loc="upper center"); ax.set_title("MNIST class frequencies by split")
plt.tight_layout(); plt.savefig(FIG / "class_frequencies.png", dpi=150); plt.close()
print("figures saved")
