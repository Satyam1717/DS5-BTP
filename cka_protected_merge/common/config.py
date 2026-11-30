"""Configuration and shared constants."""
from __future__ import annotations

from dataclasses import dataclass

import torch

ROLES = {  # role name -> attribute path inside a decoder layer (Llama / Qwen2 / Gemma-3)
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
    "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
ROLE_ID = {r: i for i, r in enumerate(ROLES)}


@dataclass
class ChunkMeta:
    """What is needed to turn chunks back into the original matrix."""
    shape: tuple
    numel: int
    mean: float
    std: float


@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    max_len: int = 256
    eval_batch: int = 8
    # 1. CKA matching
    cka_probes: int = 64              # prompts used for activation CKA
    min_cka: float = 0.3              # below this a target layer stays unmatched
    roles: tuple = tuple(ROLES)
    # 2. LS-Merge chunk VAE
    chunk_size: int = 256
    token_dim: int = 16               # chunk is split into chunk_size/token_dim tokens
    latent_dim: int = 128
    d_model: int = 128
    vae_layers: int = 2
    vae_heads: int = 4
    ae_epochs: int = 3                # stage 1: deterministic AE (KL off)
    vae_epochs: int = 3               # stage 2: KL on, annealed to beta_max
    beta_max: float = 1e-4
    vae_lr: float = 3e-4
    vae_batch: int = 1024
    max_train_chunks: int = 2_000_000
    chunk_batch: int = 8192           # chunks per encode/decode call
    fixed_scale: float = None         # None: z-score each matrix; e.g. 0.025 for the official LS-Merge VAE
    ot_shrink: float = 1e-3           # covariance shrinkage for Gaussian OT
    ot_group: int = 0                 # >0: OT per latent token of this size (official VAE: its latent_dim)
    art_rows: int = 64                # latent rows kept per (layer, role) for visualisation
    art_dim: int = 64                 # latents wider than this are randomly projected for plots
    # 4. delta filtering
    delta: str = "fd"                 # "fd" (new), "proj" (old), "raw", "random" (control)
    trim_k: float = 0.2               # keep top 20% of |tau| entries
    alpha: float = 1.0                # Fisher damping strength (F normalised to mean 1)
    proj_rank: int = 8                # rank of U for the old projection baseline
    fisher_batches: int = 8
    grad_batch: int = 4
    # 5. guarded merge
    lambdas: tuple = (0.05, 0.1, 0.2, 0.3)
    min_gain: float = 0.0             # required drop in transfer NLL/char
    max_retention_drop: float = 0.01  # allowed rise in retain NLL/char
    heldout_frac: float = 0.5
    route_margin: float = 0.0         # source must beat target by this on the fit split
    force_transfer: bool = False      # skip the routing check (demo only)
