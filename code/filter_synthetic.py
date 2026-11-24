"""Label check + filtering of cVAE samples. Judge = C1 real-only model trained on the SAME real subset (no extra real data).
Keep a sample iff judge prediction == intended label and judge confidence >= 0.9 (threshold fixed a priori)."""
import sys, json, numpy as np, torch
from common import *
from models import CNN
dev = device(); THR = 0.9
rows = []
for b in ["b100", "b500"]:
    for s in SEEDS:
        d = RESULTS / "cvae" / f"{b}_seed{s}"; z = np.load(d / "synthetic_unfiltered.npz"); x, y = z["x"], z["y"]
        j = CNN().to(dev); j.load_state_dict(torch.load(RESULTS / "runs" / f"{b}_real_seed{s}" / "model.pt", map_location=dev)); j.eval()
        with torch.no_grad(): pr = torch.softmax(torch.cat([j(torch.tensor(x[i:i+5000]).unsqueeze(1).to(dev)) for i in range(0, len(x), 5000)]), 1).cpu().numpy()
        conf, pred = pr.max(1), pr.argmax(1); keep = (pred == y) & (conf >= THR)
        np.savez(d / "synthetic_filtered.npz", x=x[keep], y=y[keep])
        rows.append({"budget": b, "seed": s, "n_unfiltered": len(y), "n_kept": int(keep.sum()), "kept_frac": float(keep.mean()),
                     "consistency": float((pred == y).mean()), "kept_per_class": np.bincount(y[keep], minlength=10).tolist()})
        print(rows[-1]["budget"], s, f"consistency={rows[-1]['consistency']:.3f} kept={rows[-1]['kept_frac']:.3f}", rows[-1]["kept_per_class"])
json.dump(rows, open(RESULTS / "synthetic_filter_summary.json", "w"), indent=1)
