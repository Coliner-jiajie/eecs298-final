"""Shared paths, seeding and data access. Test data is only reachable via load_test()."""
import json, random
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
SPLIT_FILE = DATA / "splits.npz"
SPLIT_SEED = 0
BUDGETS = {"b100": 100, "b500": 500, "full": None}   # real images per class
SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_raw(train: bool):
    ds = datasets.MNIST(str(DATA), train=train, download=False)
    return ds.data.numpy().astype(np.float32) / 255.0, ds.targets.numpy().astype(np.int64)


def load_trainval():
    """Official 60k pool -> (x_train, y_train, x_val, y_val) using the saved split."""
    x, y = load_raw(True)
    s = np.load(SPLIT_FILE)
    return x[s["train_idx"]], y[s["train_idx"]], x[s["val_idx"]], y[s["val_idx"]]


def load_test():
    """Official test set. Call ONLY for final evaluation after configs are frozen."""
    return load_raw(False)


def budget_indices(budget: str, seed: int):
    """Indices INTO the 50k train split for a given real-data budget and seed."""
    s = np.load(SPLIT_FILE)
    return s[f"{budget}_seed{seed}"]
