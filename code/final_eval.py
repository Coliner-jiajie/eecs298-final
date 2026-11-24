"""Frozen-protocol evaluation of all trained classifiers on the validation split (dry run / consistency check) or the official TEST split (once).
Writes per-run result.json (same schema as train_classifier val results) + per-image correctness for paired bootstrap.
TEST is guarded: it refuses to run a second time (results/test_eval/DONE)."""
import argparse, glob, json, hashlib, datetime, subprocess
import numpy as np, torch, torch.nn.functional as F
from common import *
from models import CNN
from metrics import summarize

p = argparse.ArgumentParser(); p.add_argument("--split", required=True, choices=["val", "test"]); p.add_argument("--allow_repeat", action="store_true", help="NOT for normal use")
a = p.parse_args()
out_dir = RESULTS / ("test_eval" if a.split == "test" else "val_eval_check"); done = out_dir / "DONE"
if a.split == "test" and done.exists() and not a.allow_repeat:
    raise SystemExit(f"Test set was already evaluated ({done.read_text().strip()}). Refusing to evaluate again. See FROZEN_CONFIG.json.")
frozen = json.load(open(RESULTS / "FROZEN_CONFIG.json")); out_dir.mkdir(parents=True, exist_ok=True); dev = device()
if a.split == "val": _, _, x, y = load_trainval()
else: x, y = load_test()
X = torch.tensor(x).unsqueeze(1).to(dev); Y = torch.tensor(y).to(dev); report = []
for f in sorted(glob.glob(str(RESULTS / "runs" / "*" / "model.pt"))):
    name = f.split("/runs/")[1].split("/")[0]; assert hashlib.sha256(open(f, "rb").read()).hexdigest() == frozen["model_checkpoint_sha256"]["runs/" + name], f"checkpoint changed: {name}"
    stored = json.load(open(f.replace("model.pt", "result.json"))); args = stored["val"]["args"]
    m = CNN().to(dev); m.load_state_dict(torch.load(f, map_location=dev)); m.eval()
    with torch.no_grad(): logits = torch.cat([m(X[i:i + 2000]) for i in range(0, len(X), 2000)])
    loss = F.cross_entropy(logits, Y).item(); pred = logits.argmax(1).cpu().numpy()
    r = summarize(y, pred, loss); h = next(e for e in stored["history"] if e["epoch"] == stored["val"]["best_epoch"])
    r.update({"name": name, "args": args, "train_loss_best_epoch": h["train_loss"], "val_loss_best_epoch": h["val_loss"], "split": a.split})
    d = out_dir / name; d.mkdir(exist_ok=True); json.dump(r, open(d / "result.json", "w"), indent=1); np.save(d / "correct.npy", (pred == y))
    report.append((name, r["acc"], stored["val"]["acc"] if a.split == "val" else None))
if a.split == "val":
    diffs = [abs(acc - st) for _, acc, st in report]; print(f"dry run on VALIDATION: {len(report)} models; max |acc - stored val acc| = {max(diffs):.2e}")
else:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    done.write_text(f"test evaluated {datetime.datetime.now().astimezone().isoformat(timespec='seconds')} at commit {commit}; {len(report)} models")
    print("TEST evaluation done:", len(report), "models; DONE file written")
