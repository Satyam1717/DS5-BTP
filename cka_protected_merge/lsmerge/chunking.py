"""Step 1 of LS-Merge: flatten, normalise and split weights into fixed-size chunks."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from common.config import ChunkMeta


def to_chunks(W: torch.Tensor, chunk: int, standardise: bool = True, fixed_scale: float = None):
    """Flatten, normalise and split into chunks. `fixed_scale` divides by a constant
    instead of z-scoring (the official LS-Merge VAE is trained on weights / 0.025)."""
    W = W.detach().float()
    if fixed_scale:
        mean, std = 0.0, float(fixed_scale)
    else:
        mean, std = (W.mean().item(), W.std().item() + 1e-8) if standardise else (0.0, 1.0)
    flat = ((W - mean) / std).flatten()
    pad = (-flat.numel()) % chunk
    flat = F.pad(flat, (0, pad))
    return flat.view(-1, chunk), ChunkMeta(tuple(W.shape), W.numel(), mean, std)


def from_chunks(x: torch.Tensor, meta: ChunkMeta) -> torch.Tensor:
    """Inverse of to_chunks: un-pad, un-normalise, reshape."""
    return (x.flatten()[: meta.numel] * meta.std + meta.mean).view(meta.shape)


def chunk_mask(meta: ChunkMeta, chunk: int) -> torch.Tensor:
    """1 for real weights, 0 for padding."""
    n = math.ceil(meta.numel / chunk) * chunk
    m = torch.zeros(n)
    m[: meta.numel] = 1
    return m.view(-1, chunk)


def resize_matrix(W: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Dimensionality-matching projection: rescale a source matrix to the target's shape."""
    if tuple(W.shape) == tuple(shape):
        return W.float()
    return F.interpolate(W.float()[None, None], size=tuple(shape), mode="bilinear",
                         align_corners=False, antialias=True)[0, 0]


dimensionality_match = resize_matrix
