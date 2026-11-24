"""Aggregate validation results over seeds (mean, 95% t-interval). Validation only."""
import json, sys, glob, numpy as np, pandas as pd
from scipy import stats
from common import RESULTS
rows = []
for f in glob.glob(str(RESULTS / "runs" / "*" / "result.json")):
    r = json.load(open(f))["val"]; a = r["args"]
    rows.append({"budget": a["budget"], "cond": a["cond"] + a["tag"], "seed": a["seed"], "acc": r["acc"], "macro_f1": r["macro_f1"],
                 "min_recall": min(r["per_class_recall"]), "best_epoch": r["best_epoch"], "sec": r["seconds"]})
df = pd.DataFrame(rows).sort_values(["budget", "cond", "seed"])
def ci(x):
    x = np.asarray(x); return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
g = df.groupby(["budget", "cond"]).agg(n=("acc", "size"), acc=("acc", "mean"), acc_ci=("acc", ci), f1=("macro_f1", "mean"),
                                       min_recall=("min_recall", "mean"), best_ep=("best_epoch", "mean"), sec=("sec", "mean"))
pd.set_option("display.width", 200); print((g * 1).round(4))
df.to_csv(RESULTS / "val_runs.csv", index=False); g.to_csv(RESULTS / "val_summary.csv")
