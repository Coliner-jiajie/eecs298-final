"""Label-preserving augmentation for MNIST, applied on GPU per batch.
Small translation (+-2px), small rotation (+-10 deg), mild elastic distortion. NO flips."""
import math, torch, torch.nn.functional as F


def _gauss_kernel(sigma, device):
    k = int(4 * sigma) | 1
    ax = torch.arange(k, device=device) - k // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return g


def conventional_aug(x, max_shift=2, max_deg=10, elastic_alpha=1.0, elastic_sigma=4.0):
    B, _, H, W = x.shape; d = x.device
    ang = (torch.rand(B, device=d) * 2 - 1) * max_deg * math.pi / 180
    tx = (torch.rand(B, device=d) * 2 - 1) * max_shift * 2 / W
    ty = (torch.rand(B, device=d) * 2 - 1) * max_shift * 2 / H
    theta = torch.stack([torch.stack([ang.cos(), -ang.sin(), tx], 1),
                         torch.stack([ang.sin(), ang.cos(), ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    if elastic_alpha > 0:                      # smooth random displacement field (in pixels)
        g = _gauss_kernel(elastic_sigma, d)
        disp = torch.rand(B, 2, H, W, device=d) * 2 - 1
        disp = F.conv2d(disp, g.view(1, 1, 1, -1).repeat(2, 1, 1, 1), padding=(0, len(g) // 2), groups=2)
        disp = F.conv2d(disp, g.view(1, 1, -1, 1).repeat(2, 1, 1, 1), padding=(len(g) // 2, 0), groups=2)
        disp = disp / (disp.abs().amax(dim=(1, 2, 3), keepdim=True) + 1e-8) * elastic_alpha
        grid = grid + disp.permute(0, 2, 3, 1) * 2 / torch.tensor([W, H], device=d)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False).clamp(0, 1)
