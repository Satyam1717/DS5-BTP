"""Step 3 of LS-Merge: merge operators applied to (aligned) latent codes."""
from __future__ import annotations

import torch


def lerp(za, zb, lam: float):
    """z_lam = (1 - lam) z_a + lam z_b"""
    return (1 - lam) * za + lam * zb


def slerp(za, zb, t: float, eps: float = 1e-7):
    """Row-wise spherical interpolation between latent codes."""
    na, nb = za.norm(dim=-1, keepdim=True), zb.norm(dim=-1, keepdim=True)
    ua, ub = za / (na + eps), zb / (nb + eps)
    omega = torch.acos((ua * ub).sum(-1, keepdim=True).clamp(-1 + eps, 1 - eps))
    so = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) / so) * za + (torch.sin(t * omega) / so) * zb
    return torch.where(so.abs() < 1e-4, lerp(za, zb, t), out)


def soup(zs: list, weights: list = None):
    """Weighted average of latent codes (model soup in latent space)."""
    w = torch.tensor(weights or [1.0] * len(zs), dtype=zs[0].dtype)
    w = w / w.sum()
    return sum(wi * z for wi, z in zip(w, zs))


def task_arithmetic(z_base, z_experts: list, lam: float = 1.0):
    """z = z_base + lam * sum_i (z_i - z_base)"""
    return z_base + lam * sum(z - z_base for z in z_experts)
