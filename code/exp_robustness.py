"""Gaps 3 + 5: robustness / generalization under distribution shift. Accuracy of every trained model on perturbed copies of the
evaluation images. Evaluation only - nothing is trained or selected on these numbers.
Shifts: pixel noise, rotation, translation, stroke thickness (dilate/erode = 'different writer / pen'). --split val (dev) or test (final)."""
import argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from common import *
from models import CNN
p = argparse.ArgumentParser()
p.add_argument("--split", default="val", choices=["val", "test"]); p.add_argument("--out", default="robustness")
p.add_argument("--budgets", nargs="+", default=["b100", "b500", "full"])
p.add_argument("--conds", nargs="+", default=["real", "conv", "gen_f5", "gen_f1", "gen_u5", "convgen_f5"])
a = p.parse_args(); dev = device()
if a.split == "val": _, _, x, y = load_trainval()
else: x, y = load_test()
X = torch.tensor(x).unsqueeze(1).to(dev); Y = torch.tensor(y).to(dev)


def rotate(x, deg):
    t = np.deg2rad(deg); th = torch.tensor([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0]], dtype=torch.float32, device=x.device)[None].repeat(len(x), 1, 1)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)


def shift(x, dx, dy):
    p = F.pad(x, (abs(dx),) * 2 + (abs(dy),) * 2); H, W = x.shape[2:]
    return p[:, :, abs(dy) - dy: abs(dy) - dy + H, abs(dx) - dx: abs(dx) - dx + W]


PERTS = [("none", 0, [lambda x, g: x])]
for sg in (0.1, 0.2, 0.3): PERTS.append(("gauss_noise", sg, [lambda x, g, sg=sg: (x + sg * torch.randn(x.shape, device=x.device, generator=g)).clamp(0, 1)]))
for dg in (15, 30): PERTS.append(("rotation_deg", dg, [lambda x, g, d=dg: rotate(x, d), lambda x, g, d=dg: rotate(x, -d)]))
for px in (2, 4): PERTS.append(("shift_px", px, [lambda x, g, d=d: shift(x, *d) for d in [(px, 0), (-px, 0), (0, px), (0, -px)]]))
PERTS.append(("thickness", 1, [lambda x, g: F.max_pool2d(x, 3, 1, 1)]))      # dilate (bolder pen)
PERTS.append(("thickness", -1, [lambda x, g: -F.max_pool2d(-x, 3, 1, 1)]))   # erode (thinner pen)
rows = []
for b in a.budgets:
    for cond in a.conds:
        for s in SEEDS:
            pth = RESULTS / "runs" / f"{b}_{cond}_seed{s}" / "model.pt"
            if not pth.exists(): continue
            m = CNN().to(dev); m.load_state_dict(torch.load(pth, map_location=dev)); m.eval()
            for kind, lvl, fns in PERTS:
                accs = []
                for fi, fn in enumerate(fns):
                    g = torch.Generator(device=dev).manual_seed(1000 + s + fi)
                    with torch.no_grad(): pred = torch.cat([m(fn(X[i:i + 2500], g)).argmax(1) for i in range(0, len(X), 2500)])
                    accs.append(float((pred == Y).float().mean()))
                rows.append({"budget": b, "cond": cond, "seed": s, "perturbation": kind, "level": lvl, "acc": float(np.mean(accs))})
            print(b, cond, s, flush=True)
pd.DataFrame(rows).to_csv(RESULTS / "saliency" / f"{a.out}_{a.split}.csv", index=False)
print("saved", len(rows))
