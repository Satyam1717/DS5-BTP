"""Steps 2-3: encode matched layers, align source latents onto the target, form tau."""
from __future__ import annotations

import math

import torch

from common.config import Config
from common.model_utils import get_weight
from lsmerge.alignment import gaussian_ot
from lsmerge.chunking import resize_matrix, to_chunks
from lsmerge.codec import vae_encode


def build_task_vectors(source, target, vae_s, vae_t, matches: dict, roles, cfg: Config,
                       artifacts: dict = None) -> dict:
    """Returns store[(target_layer, role)] = {"z_T", "tau", "meta"} with
    tau = z_{S->T} - z_T (source resized to the target shape, encoded, Gaussian-OT aligned)."""
    store = {}
    rp = None  # fixed random projection used only for plotting wide latents
    if artifacts is not None and vae_t.latent_dim > cfg.art_dim:
        rp = torch.randn(vae_t.latent_dim, cfg.art_dim, generator=torch.Generator().manual_seed(0)) / math.sqrt(cfg.art_dim)
    for t_l, s_l in matches.items():
        for r in roles:
            W_T = get_weight(target, t_l, r)
            x_T, meta = to_chunks(W_T, cfg.chunk_size, fixed_scale=cfg.fixed_scale)
            x_S, _ = to_chunks(resize_matrix(get_weight(source, s_l, r), W_T.shape), cfg.chunk_size,
                               fixed_scale=cfg.fixed_scale)
            z_T = vae_encode(vae_t, x_T, r, cfg)
            z_S = vae_encode(vae_s, x_S, r, cfg)
            z_ST = gaussian_ot(z_S, z_T, cfg.ot_shrink, cfg.ot_group)
            store[(t_l, r)] = {"z_T": z_T, "tau": z_ST - z_T, "meta": meta}
            if artifacts is not None:
                idx = torch.randperm(z_T.shape[0], generator=torch.Generator().manual_seed(t_l))[: cfg.art_rows]
                pj = (lambda Z: Z[idx] @ rp) if rp is not None else (lambda Z: Z[idx])
                artifacts.setdefault(f"L{t_l}_{r}", {}).update(
                    z_T=pj(z_T).numpy(), z_S=pj(z_S).numpy(), z_ST=pj(z_ST).numpy(),
                    tau_norm=float((z_ST - z_T).norm()), z_T_norm=float(z_T.norm()), source_layer=s_l)
    return store
