"""
LS-Merge (ICLR 2026), split by stage.

  chunking      weights -> standardised fixed-size chunks (and back), dimensionality matching
  vae           role-conditioned Transformer chunk VAE + two-stage (AE -> VAE) training
  official_vae  adapter for the official AutoencoderKL in ../external/ls-merge
  codec         encode / decode whole matrices and models, reconstruction check
  alignment     Gaussian OT, Wasserstein barycenter, depth maps
  operators     latent merge operators: lerp, slerp, soup, task arithmetic
  merges        end-to-end merges: self, homogeneous, heterogeneous, N-model barycenter

The official repository currently ships VAE training only; the merge side is
re-implemented here from the paper.
"""
from .alignment import barycenter_merge, depth_map, gaussian_barycenter, gaussian_ot
from .chunking import chunk_mask, dimensionality_match, from_chunks, resize_matrix, to_chunks
from .codec import decode_latents, encode_matrix, encode_model, reconstruct_model, vae_encode, write_latents
from .merges import heterogeneous_merge, homogeneous_merge, nmodel_heterogeneous_merge, role_set, self_merge
from .official_vae import OfficialVAECodec, load_official_vae
from .operators import lerp, slerp, soup, task_arithmetic
from .vae import ChunkVAE, collect_training_chunks, input_activation_scales, train_vae

__all__ = [
    "barycenter_merge",
    "depth_map",
    "gaussian_barycenter",
    "gaussian_ot",
    "chunk_mask",
    "dimensionality_match",
    "from_chunks",
    "resize_matrix",
    "to_chunks",
    "decode_latents",
    "encode_matrix",
    "encode_model",
    "reconstruct_model",
    "vae_encode",
    "write_latents",
    "heterogeneous_merge",
    "homogeneous_merge",
    "nmodel_heterogeneous_merge",
    "role_set",
    "self_merge",
    "OfficialVAECodec",
    "load_official_vae",
    "lerp",
    "slerp",
    "soup",
    "task_arithmetic",
    "ChunkVAE",
    "collect_training_chunks",
    "input_activation_scales",
    "train_vae",
]
