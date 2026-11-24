"""Pick hyperparameters by mean VALIDATION loss (then acc) over tuning runs. Test set unused."""
import json, glob, pandas as pd
from common import RESULTS
rows = []
for f in glob.glob(str(RESULTS / "tuning" / "*" / "result.json")):
    r = json.load(open(f))["val"]; a = r["args"]
    rows.append({"lr": a["lr"], "wd": a["wd"], "dropout": a["dropout"], "budget": a["budget"], "acc": r["acc"], "loss": r["loss"]})
df = pd.DataFrame(rows)
g = df.groupby(["lr", "wd", "dropout"]).agg(n=("acc", "size"), val_acc=("acc", "mean"), val_loss=("loss", "mean")).reset_index()
g = g.sort_values(["val_loss"]).reset_index(drop=True)
pd.set_option("display.width", 200); print(g.round(4)); g.to_csv(RESULTS / "tuning_summary.csv", index=False)
best = g.iloc[0]; json.dump({"lr": float(best.lr), "wd": float(best.wd), "dropout": float(best.dropout),
                             "criterion": "mean validation loss over b100,b500 x seeds 0-1, real-only"}, open(RESULTS / "chosen_hparams.json", "w"), indent=1)
print("CHOSEN", dict(best))
