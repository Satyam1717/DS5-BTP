"""Encode / decode whole matrices and models with any codec (ChunkVAE or OfficialVAECodec)."""
from __future__ import annotations

import torch

from common.config import ROLE_ID, ROLES, ChunkMeta, Config
from common.model_utils import get_layers, get_weight, has_role

from .chunking import dimensionality_match, from_chunks, to_chunks


def role_ids(role: str, n: int, device):
    return torch.full((n,), ROLE_ID[role], device=device)


def model_keys(model, roles=None, layers=None):
    roles = [r for r in (roles or ROLES) if has_role(model, r)]
    layers = range(len(get_layers(model))) if layers is None else layers
    return [(l, r) for l in layers for r in roles]


@torch.no_grad()
def vae_encode(vae, x, role: str, cfg: Config) -> torch.Tensor:
    """Posterior means for a stack of chunks."""
    out = []
    for i in range(0, x.shape[0], cfg.chunk_batch):
        xb = x[i : i + cfg.chunk_batch].to(cfg.device)
        out.append(vae.encode(xb, role_ids(role, xb.shape[0], cfg.device))[0].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_matrix(codec, W, role, cfg: Config, shape=None) -> dict:
    """Encode one weight matrix (optionally dimension-matched to `shape`)."""
    if shape is not None:
        W = dimensionality_match(W, shape)
    x, meta = to_chunks(W, codec.chunk_size, fixed_scale=cfg.fixed_scale)
    mus, lvs = [], []
    for i in range(0, x.shape[0], cfg.chunk_batch):
        xb = x[i : i + cfg.chunk_batch].to(cfg.device)
        mu, lv = codec.encode(xb, role_ids(role, xb.shape[0], cfg.device))
        mus.append(mu.float().cpu()); lvs.append(lv.float().cpu())
    return {"mu": torch.cat(mus), "logvar": torch.cat(lvs), "meta": meta}


def encode_model(codec, model, cfg: Config, roles=None, layers=None) -> dict:
    """(layer, role) -> {"mu", "logvar", "meta"} for every selected matrix."""
    return {(l, r): encode_matrix(codec, get_weight(model, l, r), r, cfg) for l, r in model_keys(model, roles, layers)}


@torch.no_grad()
def decode_latents(codec, z, meta: ChunkMeta, role, cfg: Config) -> torch.Tensor:
    parts = []
    for i in range(0, z.shape[0], cfg.chunk_batch):
        zb = z[i : i + cfg.chunk_batch].to(cfg.device)
        parts.append(codec.decode(zb, role_ids(role, zb.shape[0], cfg.device)).float().cpu())
    return from_chunks(torch.cat(parts), meta)


@torch.no_grad()
def write_latents(codec, model, latents: dict, cfg: Config, base: dict = None):
    """Decode latents into `model` in place. latents: (layer, role) -> {"z", "meta"}.
    base=None -> W = Dec(z)                               (paper default)
    base=dict -> W = W_current + Dec(z) - Dec(base[key])   (residual decoding, exact at z = base)"""
    for (l, r), e in latents.items():
        W = get_weight(model, l, r)
        new = decode_latents(codec, e["z"], e["meta"], r, cfg)
        if base is not None:
            new = W.detach().float().cpu() + new - decode_latents(codec, base[(l, r)], e["meta"], r, cfg)
        W.copy_(new.to(W.dtype).to(W.device))
    return model


@torch.no_grad()
def reconstruct_model(codec, model, cfg: Config, roles=None, layers=None, write: bool = False) -> dict:
    """Encode -> decode every selected matrix. Returns per-matrix relative L2 error and
    correlation; write=True replaces the weights (the paper's '+ VAE recon.' baseline)."""
    report = {}
    for (l, r) in model_keys(model, roles, layers):
        W = get_weight(model, l, r)
        enc = encode_matrix(codec, W, r, cfg)
        Wr = decode_latents(codec, enc["mu"], enc["meta"], r, cfg)
        W0 = W.detach().float().cpu()
        rel = float((Wr - W0).norm() / (W0.norm() + 1e-12))
        corr = float(torch.corrcoef(torch.stack([W0.flatten(), Wr.flatten()]))[0, 1])
        report[f"L{l}_{r}"] = {"rel_error": rel, "corr": corr}
        if write:
            W.copy_(Wr.to(W.dtype).to(W.device))
    return report
