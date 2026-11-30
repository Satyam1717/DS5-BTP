"""Step 3 of LS-Merge (heterogeneous models): register latent distributions with OT."""
from __future__ import annotations

import torch


def _sqrtm(C, inv: bool = False):
    e, V = torch.linalg.eigh(C)
    e = e.clamp_min(1e-10)
    return (V * (e.rsqrt() if inv else e.sqrt())) @ V.T


def _shrunk_cov(Z, mu, shrink):
    d = Z.shape[1]
    C = (Z - mu).T @ (Z - mu) / max(1, Z.shape[0] - 1)
    return (1 - shrink) * C + shrink * torch.eye(d, dtype=C.dtype) * C.trace() / d


def gaussian_ot(Zs: torch.Tensor, Zt: torch.Tensor, shrink: float = 1e-3, group: int = 0) -> torch.Tensor:
    """Closed-form OT map between Gaussian fits: registers source codes onto the target
    latent distribution. group > 0 treats every `group`-sized latent token as a sample;
    very wide latents without grouping fall back to a diagonal (per-dimension) map."""
    if group and Zs.shape[1] > group:
        assert Zs.shape[1] % group == 0, "latent width must be a multiple of ot_group"
        return gaussian_ot(Zs.reshape(-1, group), Zt.reshape(-1, group), shrink).reshape(Zs.shape)
    if Zs.shape[1] > 4096:
        mu_s, sd_s = Zs.mean(0), Zs.std(0) + 1e-8
        return (Zs - mu_s) / sd_s * (Zt.std(0) + 1e-8) + Zt.mean(0)
    Zs64, Zt64 = Zs.double(), Zt.double()
    mu_s, mu_t = Zs64.mean(0), Zt64.mean(0)
    Cs, Ct = _shrunk_cov(Zs64, mu_s, shrink), _shrunk_cov(Zt64, mu_t, shrink)
    Cs_h, Cs_ih = _sqrtm(Cs), _sqrtm(Cs, inv=True)
    A = Cs_ih @ _sqrtm(Cs_h @ Ct @ Cs_h) @ Cs_ih
    return ((Zs64 - mu_s) @ A.T + mu_t).float()


def gaussian_barycenter(Zs: list, weights=None, shrink: float = 1e-3, iters: int = 30):
    """Wasserstein-2 barycenter of Gaussian fits (fixed-point iteration). Returns (mean, cov)."""
    w = torch.tensor(weights or [1.0] * len(Zs), dtype=torch.float64)
    w = w / w.sum()
    mus, covs = [], []
    for Z in Zs:
        Z = Z.double(); mu = Z.mean(0)
        mus.append(mu); covs.append(_shrunk_cov(Z, mu, shrink))
    mean = sum(wi * m for wi, m in zip(w, mus))
    S = sum(wi * C for wi, C in zip(w, covs))
    for _ in range(iters):
        Sh = _sqrtm(S); Sih = torch.linalg.inv(Sh)
        T = sum(wi * _sqrtm(Sh @ C @ Sh) for wi, C in zip(w, covs))
        S = Sih @ T @ T @ Sih
    return mean.float(), S.float()


def barycenter_merge(Zs: list, weights=None, shrink: float = 1e-3, group: int = 0):
    """Map every model's codes onto the common Gaussian barycenter, then average them.
    All Z must share the same layout (dimension-matched first)."""
    from .operators import soup
    if group and Zs[0].shape[1] > group:
        return barycenter_merge([Z.reshape(-1, group) for Z in Zs], weights, shrink).reshape(Zs[0].shape)
    mean, S = gaussian_barycenter(Zs, weights, shrink)
    ref = torch.distributions.MultivariateNormal(mean.double(), S.double() + 1e-9 * torch.eye(S.shape[0], dtype=torch.float64))
    R = ref.sample((max(Z.shape[0] for Z in Zs) * 2,)).float()
    return soup([gaussian_ot(Z, R, shrink) for Z in Zs], weights)


def depth_map(n_src: int, n_tgt: int) -> dict:
    """Proportional depth correspondence (LS-Merge default when depths differ)."""
    if n_tgt == 1:
        return {0: 0}
    return {t: round(t * (n_src - 1) / (n_tgt - 1)) for t in range(n_tgt)}
