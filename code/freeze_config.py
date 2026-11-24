"""Write results/FROZEN_CONFIG.json: every setting that must not change after the test set is evaluated,
plus SHA-256 of every model checkpoint that will be evaluated. Does NOT touch the test set."""
import json, glob, hashlib, subprocess, platform, datetime
import torch, torchvision, numpy, scipy, sklearn, skimage, pandas
from common import *

def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()

hp = json.load(open(RESULTS / "chosen_hparams.json")); cv = json.load(open(RESULTS / "chosen_cvae.json")); sp = json.load(open(DATA / "split_summary.json"))
models = {}
for f in sorted(glob.glob(str(RESULTS / "runs" / "*" / "model.pt"))): models["runs/" + f.split("/runs/")[1].split("/")[0]] = sha(f)
rl = {}
for f in sorted(glob.glob(str(RESULTS / "runs_randlabel" / "*" / "model.pt"))): rl["runs_randlabel/" + f.split("/runs_randlabel/")[1].split("/")[0]] = sha(f)
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
cfg = {
 "frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
 "git_commit_before_freeze": commit, "base_tag": "pre-freeze-v1",
 "statement": "After this file is committed (tag frozen-v1), no model, hyperparameter, filter rule, success criterion or analysis protocol is changed. "
              "The official MNIST test set is evaluated exactly once (guarded by results/test_eval/DONE). Any later change is reported as post-hoc.",
 "data": {"split_seed": SPLIT_SEED, "n_train": sp["n_train"], "n_val": sp["n_val"], "n_test": sp["n_test"], "split_sha1": sp["split_sha1"],
          "normalization_mean_std_from_train_only": [sp["train_mean"], sp["train_std"]], "budgets_per_class": BUDGETS, "seeds": SEEDS},
 "classifier": {"architecture": "4xConv3x3(32,32,64,64)+2xMaxPool+FC128+FC10, ReLU, no BatchNorm, normalization inside model", "loss": "cross-entropy", **{k: hp[k] for k in ["lr", "wd", "dropout"]},
                "optimizer": "Adam", "batch_size": 128, "max_epochs": 100, "early_stopping": "val loss, patience 5, restore best", "hparam_selection": hp["criterion"]},
 "conventional_aug": "translate +-2px, rotate +-10deg, mild elastic (alpha 1, sigma 4); no flips",
 "cvae": {"beta": cv["beta"], "zdim": cv["zdim"], "selection_rule": cv["rule"], "note": cv["note"], "batch_size": 64, "early_stopping": "val ELBO patience 15, max 300 epochs",
          "synthetic_per_class": "5x real per class (b100: 500, b500: 2500)", "label_check": "judge = C1 real-only model of same budget/seed; keep iff pred==intended and conf>=0.9"},
 "conditions": {"real": "C1", "conv": "C2", "gen_f5": "C3 (filtered 5x)", "gen_f1": "C3' (filtered 1x)", "gen_u5": "C5 (unfiltered 5x)", "convgen_f5": "C4"},
 "primary_comparisons": ["gen_f5 vs conv", "gen_f5 vs real", "conv vs real"],
 "metrics": ["accuracy (primary, MNIST)", "macro-F1", "per-class recall", "confusion matrix", "train/val/test loss", "5-seed mean + 95% t-interval", "paired bootstrap over test images (2000 resamples)"],
 "success_criteria": {
   "classification": "Generative aug is judged better than conventional aug iff, in at least one budget, the 95% CI of the paired test-accuracy difference (gen_f5 - conv) lies entirely above 0 AND "
                     "macro-F1 and mean worst-class recall do not degrade (point estimate of the difference >= -0.5 percentage points). Otherwise it is judged not better.",
   "sanity_check": "A method is 'sensitive' under full parameter randomization in a given metric iff its mean Spearman (abs / signed evaluated separately) < 0.3. "
                   "abs high with signed < 0.3 is labelled 'sign-sensitive but structure-preserving (input-dominated)'.",
   "synthetic_effect_on_explanations": "Synthetic augmentation is said to change an explanation property only if the paired (by seed) 95% CI of (gen_f5 - real) excludes 0; "
                                        "uncorrected for multiple comparisons, so single borderline findings are reported as hints only."},
 "saliency": {"methods": ["gradient", "smoothgrad(sigma .15, n 50)", "gradxinput", "ig(zero baseline, 50 steps)", "guided_backprop", "gradcam(conv4)", "guided_gradcam"],
              "eval_images": "30 per class, stratified, seed 123 (300 images)", "target_class": "model's predicted class (true label for stability experiments)",
              "faithfulness_v2": "modes all_pixels/stroke_only; replacements zero/white/blur/noise; orders top/random/least",
              "robustness": "gauss sigma .1/.2/.3, rotation 15/30, shift 2/4 px, dilate/erode"},
 "environment": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
                 "sklearn": sklearn.__version__, "skimage": skimage.__version__, "pandas": pandas.__version__, "device": str(device())},
 "model_checkpoint_sha256": models, "label_randomized_checkpoint_sha256": rl,
}
json.dump(cfg, open(RESULTS / "FROZEN_CONFIG.json", "w"), indent=1, ensure_ascii=False)
print("frozen:", len(models), "classifier checkpoints,", len(rl), "label-randomized checkpoints; commit", commit[:8])
