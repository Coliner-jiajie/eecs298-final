import torch, torch.nn as nn, torch.nn.functional as F
import json
from common import DATA

_s = json.load(open(DATA / "split_summary.json"))
MEAN, STD = _s["train_mean"], _s["train_std"]   # from the 50k training split only


class CNN(nn.Module):
    """Small CNN. Takes pixels in [0,1]; normalization is inside so saliency lives in pixel space.
    No BatchNorm (keeps parameter randomization layer-wise and train/eval behaviour identical)."""
    def __init__(self, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):                       # x: (B,1,28,28) in [0,1]
        x = (x - MEAN) / STD
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x)); x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x)); x = F.relu(self.conv4(x)); x = F.max_pool2d(x, 2)
        x = self.drop(x.flatten(1))
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)
