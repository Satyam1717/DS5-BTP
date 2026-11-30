"""Step 4: clean the raw task vector before merging.

  tau_FD  = (I + alpha F_T)^-1 Trim_k(tau)    new delta (default, --delta fd)
  tau_old = (I - P_U) tau,  P_U = U U^T        previous delta (--delta proj)
  random                                       control: random direction, same norm as tau_FD
                                               (--delta random). If this also "improves" GSM8K,
                                               the gain is perturbation noise, not transfer.
"""
from __future__ import annotations

import torch

from common.config import ROLE_ID, Config

from .fisher import latent_fisher, latent_gradients, layer_gradients


def trim_topk(tau: torch.Tensor, k: float) -> torch.Tensor:
    """Trim_k: keep the largest k fraction of entries by magnitude (TIES/DARE-style)."""
    flat = tau.abs().flatten()
    keep = max(1, int(round(k * flat.numel())))
    thresh = torch.kthvalue(flat, flat.numel() - keep + 1).values
    return tau * (tau.abs() >= thresh)


def fisher_damped(tau: torch.Tensor, fisher: torch.Tensor, k: float, alpha: float) -> torch.Tensor:
    """tau_FD = (I + alpha * F_T)^-1 Trim_k(tau), with diagonal F_T normalised to mean 1."""
    Fn = fisher / (fisher.mean() + 1e-12)
    return trim_topk(tau, k) / (1.0 + alpha * Fn)


def nullspace_projection(tau: torch.Tensor, G: torch.Tensor, rank: int) -> torch.Tensor:
    """tau_old = (I - U U^T) tau, U = top right-singular vectors of retain gradients."""
    G2 = G.reshape(G.shape[0], -1).float()
    _, _, Vh = torch.linalg.svd(G2, full_matrices=False)
    U = Vh[: min(rank, Vh.shape[0])]
    t = tau.flatten()
    return (t - U.T @ (U @ t)).view_as(tau)


def random_control(reference: torch.Tensor, seed: int) -> torch.Tensor:
    """Random Gaussian direction rescaled to the norm of `reference`."""
    r = torch.randn(reference.shape, generator=torch.Generator().manual_seed(seed))
    return r * (reference.norm() / (r.norm() + 1e-12))


def filter_task_vectors(target, tok_t, vae_t, store: dict, matches: dict, roles, retain_texts,
                        cfg: Config, artifacts: dict = None) -> dict:
    """Replaces store[k]["tau"] by store[k]["tau_f"], one target layer at a time
    (keeps gradient memory bounded)."""
    for t_l in matches:
        keys = [(t_l, r) for r in roles]
        grads = layer_gradients(target, tok_t, retain_texts, keys, cfg) if cfg.delta != "raw" else {}
        for k in keys:
            e = store[k]
            if cfg.delta == "raw":
                e["tau_f"] = e["tau"]
            else:
                gz = latent_gradients(vae_t, e["z_T"], e["meta"], grads[k], k[1], cfg)
                if artifacts is not None:
                    artifacts[f"L{k[0]}_{k[1]}"]["fisher_mean"] = float(gz.pow(2).mean())
                if cfg.delta == "fd":
                    e["tau_f"] = fisher_damped(e["tau"], latent_fisher(gz), cfg.trim_k, cfg.alpha)
                elif cfg.delta == "random":
                    tau_fd = fisher_damped(e["tau"], latent_fisher(gz), cfg.trim_k, cfg.alpha)
                    e["tau_f"] = random_control(tau_fd, cfg.seed * 1000 + k[0] * 10 + list(ROLE_ID).index(k[1]))
                elif cfg.delta == "proj":
                    e["tau_f"] = nullspace_projection(e["tau"], gz, cfg.proj_rank)
                else:
                    raise ValueError(cfg.delta)
            if artifacts is not None:
                artifacts[f"L{k[0]}_{k[1]}"]["tau_f_norm"] = float(e["tau_f"].norm())
            del e["tau"]
        del grads
    return store
