"""Gradient-based attribution methods (own implementation) and comparison metrics.
All methods take pixels in [0,1] (normalization lives inside the model) and return signed maps (B,28,28)."""
import numpy as np, torch
from scipy.stats import rankdata
from skimage.metrics import structural_similarity
from common import *
from models import CNN

METHODS = ["gradient", "smoothgrad", "gradxinput", "ig", "guided_backprop", "gradcam", "guided_gradcam"]
PAPER_NAMES = {"gradient": "Gradient", "smoothgrad": "Gradient-SG", "gradxinput": "Gradient⊙Input", "ig": "Integrated Gradients",
               "guided_backprop": "Guided Backprop", "gradcam": "GradCAM", "guided_gradcam": "Guided GradCAM"}
LAYERS_OUT_TO_IN = ["fc2", "fc1", "conv4", "conv3", "conv2", "conv1"]


def load_model(path, dev):
    m = CNN().to(dev); m.load_state_dict(torch.load(path, map_location=dev)); return m.eval()


def run_path(budget, cond, seed):
    return RESULTS / "runs" / f"{budget}_{cond}_seed{seed}" / "model.pt"


class _GuidedReLU(torch.autograd.Function):
    """Guided Backprop (Springenberg et al.): backward passes only positive gradients through active ReLUs."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x.clamp(min=0)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors; return g.clamp(min=0) * (x > 0).to(g.dtype)


def _forward_features(model, x, guided=False):
    """Replicates CNN.forward, exposing conv4 activations. Eval-mode (dropout inactive)."""
    from models import MEAN, STD
    relu = _GuidedReLU.apply if guided else torch.relu
    h = (x - MEAN) / STD
    h = relu(model.conv1(h)); h = relu(model.conv2(h)); h = torch.max_pool2d(h, 2)
    h = relu(model.conv3(h)); a4 = relu(model.conv4(h)); h = torch.max_pool2d(a4, 2)
    h = relu(model.fc1(h.flatten(1))); return model.fc2(h), a4


def _guided_backprop(model, x, c):
    x = x.clone().requires_grad_(True)
    out = _forward_features(model, x, guided=True)[0].gather(1, c[:, None]).sum()
    return torch.autograd.grad(out, x)[0]


def _gradcam(model, x, c):
    """GradCAM at the last conv layer (conv4 activations, 14x14), ReLU, bilinearly upsampled to 28x28."""
    x = x.clone().requires_grad_(False)
    logits, a4 = _forward_features(model, x); a4.retain_grad() if a4.requires_grad else None
    a4_ = a4.detach().requires_grad_(True)
    from models import MEAN, STD
    h = torch.max_pool2d(a4_, 2); h = torch.relu(model.fc1(h.flatten(1))); out = model.fc2(h).gather(1, c[:, None]).sum()
    g = torch.autograd.grad(out, a4_)[0]
    cam = torch.relu((g.mean((2, 3), keepdim=True) * a4_).sum(1, keepdim=True))
    return torch.nn.functional.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False)


def _grad(model, x, c):
    x = x.clone().requires_grad_(True)
    out = model(x).gather(1, c[:, None]).sum()
    return torch.autograd.grad(out, x)[0]


def attribute(model, x, c, method, n_samples=50, sigma=0.15, steps=50, gen=None):
    """x: (B,1,28,28) tensor on device, c: (B,) target class indices."""
    if method == "gradient":
        a = _grad(model, x, c)
    elif method == "gradxinput":
        a = _grad(model, x, c) * x
    elif method == "smoothgrad":
        a = torch.zeros_like(x)
        for _ in range(n_samples):
            noise = torch.randn(x.shape, device=x.device, generator=gen) * sigma
            a += _grad(model, x + noise, c)
        a /= n_samples
    elif method == "guided_backprop":
        a = _guided_backprop(model, x, c)
    elif method == "gradcam":
        a = _gradcam(model, x, c)
    elif method == "guided_gradcam":             # element-wise product, as in Selvaraju et al. / the paper
        a = _guided_backprop(model, x, c) * _gradcam(model, x, c)
    elif method == "ig":                         # zero (black) baseline, midpoint Riemann sum
        a = torch.zeros_like(x)
        for k in range(steps):
            a += _grad(model, x * ((k + 0.5) / steps), c)
        a = a / steps * x
    else:
        raise ValueError(method)
    return a.squeeze(1).detach()


def batched(model, x, c, method, bs=150, **kw):
    return torch.cat([attribute(model, x[i:i + bs], c[i:i + bs], method, **kw) for i in range(0, len(x), bs)])


def randomize(model, layer_names, seed):
    torch.manual_seed(seed)
    import copy; m = copy.deepcopy(model)
    for n in layer_names: getattr(m, n).reset_parameters()
    return m.eval()


def spearman(a, b):
    """Per-image Spearman rank correlation between (N,28,28) arrays; returns (N,)."""
    ra = rankdata(a.reshape(len(a), -1), axis=1); rb = rankdata(b.reshape(len(b), -1), axis=1)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / (np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1)) + 1e-12)


def norm_pm1(a):
    """Paper footnote 4: normalize each map to [-1, 1] (divide by max |value|)."""
    return a / (np.abs(a).max(axis=(1, 2), keepdims=True) + 1e-12)


def ssim(a, b, signed=True):
    """SSIM between maps. Paper: computed WITHOUT absolute values (signed maps normalized to [-1,1])."""
    if signed: na, nb, dr = norm_pm1(a), norm_pm1(b), 2.0
    else: na, nb, dr = np.abs(norm_pm1(a)), np.abs(norm_pm1(b)), 1.0
    return np.array([structural_similarity(na[i], nb[i], data_range=dr) for i in range(len(a))])


def hog_sim(a, b):
    """Pearson correlation of HOG descriptors of the two signed maps (paper's HOGs metric); 4x4 cells for 28x28 images."""
    from skimage.feature import hog
    f = lambda m: hog((m + 1) / 2, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2))
    na, nb = norm_pm1(a), norm_pm1(b); out = []
    for i in range(len(a)):
        u, v = f(na[i]), f(nb[i]); out.append(np.corrcoef(u, v)[0, 1] if u.std() > 1e-9 and v.std() > 1e-9 else np.nan)
    return np.array(out)


def spearman_fg(a, b, x):
    """Spearman on digit (foreground, x>0.1) pixels only. Avoids the tie artifact: input-multiplied methods are exactly 0 on the
    black background, so whole-image rank correlation is inflated by thousands of identical zeros."""
    out = []
    for i in range(len(a)):
        m = x[i].reshape(-1) > 0.1
        out.append(spearman(a[i].reshape(1, -1)[:, m], b[i].reshape(1, -1)[:, m])[0] if m.sum() > 3 else np.nan)
    return np.array(out)


def compare(a, b, x=None, with_ssim=True):
    a, b = a.cpu().numpy(), b.cpu().numpy()
    out = {"spearman_abs": float(np.nanmean(spearman(np.abs(a), np.abs(b)))), "spearman_signed": float(np.nanmean(spearman(a, b)))}
    if x is not None: out["spearman_abs_fg"] = float(np.nanmean(spearman_fg(np.abs(a), np.abs(b), x)))
    if with_ssim:
        out["ssim"] = float(ssim(a, b).mean()); out["ssim_abs"] = float(ssim(a, b, signed=False).mean()); out["hog"] = float(np.nanmean(hog_sim(a, b)))
    return out


def concentration(a, x):
    """a: (N,28,28) signed attributions, x: (N,28,28) pixels. Returns mass inside digit pixels and normalized entropy."""
    ab = np.abs(a).reshape(len(a), -1); s = ab.sum(1, keepdims=True) + 1e-12; p = ab / s
    inside = (ab * (x.reshape(len(x), -1) > 0.1)).sum(1) / s[:, 0]
    ent = -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])
    return inside, ent


def eval_images(split, n_per_class=30, seed=123):
    """Fixed stratified evaluation images. split='val' (development) or 'test' (final, after freeze)."""
    if split == "val": _, _, x, y = load_trainval()
    elif split == "test": x, y = load_test()
    else: raise ValueError(split)
    rng = np.random.RandomState(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in range(10)])
    return x[idx], y[idx], x, y
