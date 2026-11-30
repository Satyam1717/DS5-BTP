"""Adapter so the official LS-Merge AutoencoderKL (external/ls-merge in DS5-BTP) can be used as a codec."""
from __future__ import annotations

import math
import os
import sys

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATES = [
    os.environ.get("LSMERGE_OFFICIAL_DIR", ""),
    os.path.join(_HERE, "..", "external", "ls-merge"),   # DS5-BTP repo layout
    os.path.join(_HERE, "third_party", "ls-merge"),       # standalone copy
]


def find_official_dir() -> str:
    """Location of the official LS-Merge code (set LSMERGE_OFFICIAL_DIR to override)."""
    for c in _CANDIDATES:
        if c and os.path.isdir(os.path.join(c, "vit_vae")):
            return os.path.abspath(c)
    raise FileNotFoundError("Official LS-Merge code not found; set LSMERGE_OFFICIAL_DIR or "
                            "place it in ../external/ls-merge")


def default_official_config() -> str:
    try:
        return os.path.join(find_official_dir(), "vit_vae", "configs", "base_vit_vae_config.yaml")
    except FileNotFoundError:
        return ""


class OfficialVAECodec(nn.Module):
    """One 'chunk' = one official training sample (length * n_tok values, default 10240);
    latent = token-wise posterior mean, flattened. Role ids are ignored (not role-conditioned)."""

    def __init__(self, ae: nn.Module, scale: float = 0.025):
        super().__init__()
        self.ae, self.scale = ae.eval(), scale
        self.chunk_size = ae.length
        dev = next(ae.parameters()).device
        with torch.no_grad():
            z, mu, _ = ae.encode(torch.zeros(1, self.chunk_size, device=dev))
        self.latent_shape = tuple((mu if mu is not None else z).shape[1:])
        self.latent_dim = math.prod(self.latent_shape)
        self.token_latent_dim = self.latent_shape[-1]

    def encode(self, x, role_ids=None):
        z, mu, logvar = self.ae.encode(x)
        if mu is None:  # deterministic AE checkpoint
            return z.flatten(1), torch.zeros_like(z.flatten(1))
        return mu.flatten(1), logvar.flatten(1)

    def decode(self, z, role_ids=None):
        return self.ae.decode(z.view(-1, *self.latent_shape)).reshape(-1, self.chunk_size)


def load_official_vae(config_yaml: str, ckpt_path: str = None, device: str = "cpu",
                      scale: float = 0.025) -> OfficialVAECodec:
    """Builds AutoencoderKL from the official YAML and loads a checkpoint written by
    external/ls-merge/train_tf_vae.py ('model_state_dict')."""
    import yaml
    official_dir = find_official_dir()
    if official_dir not in sys.path:
        sys.path.insert(0, official_dir)
    from vit_vae.models.autoencoder import AutoencoderKL

    with open(config_yaml) as f:
        params = dict(yaml.safe_load(f)["model"]["params"])
    params.pop("ckpt_path", None)
    ae = AutoencoderKL(**params, device=device)
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location="cpu")
        for key in ("model_state_dict", "state_dict"):
            if isinstance(sd, dict) and key in sd:
                sd = sd[key]
        missing, unexpected = ae.load_state_dict(sd, strict=False)
        print(f"Loaded official VAE from {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    for p in ae.parameters():
        p.requires_grad_(False)
    return OfficialVAECodec(ae.to(device), scale).to(device)
