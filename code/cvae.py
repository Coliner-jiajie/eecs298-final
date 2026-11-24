import torch, torch.nn as nn, torch.nn.functional as F


class CVAE(nn.Module):
    """Class-conditional VAE. Label is injected into encoder (as 10 constant channels) and decoder (concat to z)."""
    def __init__(self, zdim=16):
        super().__init__()
        self.zdim = zdim
        self.enc = nn.Sequential(nn.Conv2d(11, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten())
        self.fc_mu = nn.Linear(64 * 7 * 7, zdim); self.fc_lv = nn.Linear(64 * 7 * 7, zdim)
        self.fc_dec = nn.Sequential(nn.Linear(zdim + 10, 128), nn.ReLU(), nn.Linear(128, 64 * 7 * 7), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def encode(self, x, y):
        yo = F.one_hot(y, 10).float()[:, :, None, None].expand(-1, -1, 28, 28)
        h = self.enc(torch.cat([x, yo], 1)); return self.fc_mu(h), self.fc_lv(h)

    def decode_logits(self, z, y):
        h = self.fc_dec(torch.cat([z, F.one_hot(y, 10).float()], 1)).view(-1, 64, 7, 7)
        return self.dec(h)

    def forward(self, x, y):
        mu, lv = self.encode(x, y)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.decode_logits(z, y), mu, lv

    @torch.no_grad()
    def sample(self, y):
        z = torch.randn(len(y), self.zdim, device=y.device)
        return torch.sigmoid(self.decode_logits(z, y))


def elbo_loss(logits, x, mu, lv, beta=1.0):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum()) / len(x)
    return rec + beta * kl, rec, kl
