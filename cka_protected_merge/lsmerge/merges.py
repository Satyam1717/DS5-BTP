"""End-to-end LS-Merge procedures (Step 4: decode back into a model)."""
from __future__ import annotations

import torch

from common.config import ROLES, Config
from common.model_utils import get_layers, get_weight, has_role

from .alignment import barycenter_merge, depth_map, gaussian_ot
from .codec import decode_latents, encode_matrix, model_keys
from .operators import lerp, slerp, soup, task_arithmetic


def role_set(name: str = "both") -> tuple:
    """Paper ablation: merge MLP only, attention only, or both."""
    return {"mlp": ("gate", "up", "down"), "attn": ("q", "k", "v", "o"), "both": tuple(ROLES)}[name]


def _write(W, new):
    W.copy_(new.to(W.dtype).to(W.device))


@torch.no_grad()
def self_merge(codec, model, cfg: Config, n_samples: int = 4, lam: float = 0.5,
               roles=None, layers=None, seed: int = 0):
    """Self-merging: draw posterior samples z_i ~ q(z | W) of ONE model, average them and
    interpolate with the posterior mean, then decode. No second model needed."""
    g = torch.Generator().manual_seed(seed)
    for k in model_keys(model, roles, layers):
        enc = encode_matrix(codec, get_weight(model, *k), k[1], cfg)
        std = torch.exp(0.5 * enc["logvar"])
        samples = [enc["mu"] + std * torch.randn(enc["mu"].shape, generator=g) for _ in range(n_samples)]
        _write(get_weight(model, *k), decode_latents(codec, lerp(enc["mu"], soup(samples), lam), enc["meta"], k[1], cfg))
    return model


@torch.no_grad()
def homogeneous_merge(codec, models: list, cfg: Config, weights=None, method: str = "soup",
                      lam: float = 0.5, roles=None, layers=None):
    """Merge same-architecture models (fine-tunes, LoRA-merged experts) in latent space.
    method: 'soup', 'lerp' (2 models), 'slerp' (2 models), 'task_arithmetic'
    (models[0] is the base). Writes into models[0]."""
    base = models[0]
    for k in model_keys(base, roles, layers):
        encs = [encode_matrix(codec, get_weight(m, *k), k[1], cfg) for m in models]
        zs = [e["mu"] for e in encs]
        z = {"soup": lambda: soup(zs, weights), "lerp": lambda: lerp(zs[0], zs[1], lam),
             "slerp": lambda: slerp(zs[0], zs[1], lam),
             "task_arithmetic": lambda: task_arithmetic(zs[0], zs[1:], lam)}[method]()
        _write(get_weight(base, *k), decode_latents(codec, z, encs[0]["meta"], k[1], cfg))
    return base


@torch.no_grad()
def heterogeneous_merge(codec_s, codec_t, source, target, cfg: Config, lam: float = 0.1,
                        layer_map: dict = None, roles=None, residual: bool = True):
    """Cross-architecture LS-Merge: dimensionality matching -> encode -> Gaussian OT onto the
    target latents -> z = (1 - lam) z_T + lam z_{S->T} -> decode with the target decoder.
    residual=True adds only Dec(z) - Dec(z_T), so VAE reconstruction error cancels."""
    layer_map = layer_map or depth_map(len(get_layers(source)), len(get_layers(target)))
    roles = [r for r in (roles or ROLES) if has_role(source, r) and has_role(target, r)]
    for t_l, s_l in layer_map.items():
        for r in roles:
            W_T = get_weight(target, t_l, r)
            et = encode_matrix(codec_t, W_T, r, cfg)
            es = encode_matrix(codec_s, get_weight(source, s_l, r), r, cfg, shape=W_T.shape)
            z = lerp(et["mu"], gaussian_ot(es["mu"], et["mu"], cfg.ot_shrink, cfg.ot_group), lam)
            new = decode_latents(codec_t, z, et["meta"], r, cfg)
            if residual:
                new = W_T.detach().float().cpu() + new - decode_latents(codec_t, et["mu"], et["meta"], r, cfg)
            _write(W_T, new)
    return target


@torch.no_grad()
def nmodel_heterogeneous_merge(codecs: list, models: list, target_index: int, cfg: Config,
                               weights=None, roles=None, residual: bool = True):
    """N-model barycenter merge into models[target_index] (each model encoded with its own
    codec, dimension-matched to the target, merged at the Gaussian barycenter)."""
    tgt, codec_t = models[target_index], codecs[target_index]
    n_t = len(get_layers(tgt))
    roles = [r for r in (roles or ROLES) if all(has_role(m, r) for m in models)]
    maps = [depth_map(len(get_layers(m)), n_t) for m in models]
    for t_l in range(n_t):
        for r in roles:
            W_T = get_weight(tgt, t_l, r)
            et = encode_matrix(codec_t, W_T, r, cfg)
            zs = [encode_matrix(c, get_weight(m, mp[t_l], r), r, cfg, shape=W_T.shape)["mu"]
                  for c, m, mp in zip(codecs, models, maps)]
            new = decode_latents(codec_t, barycenter_merge(zs, weights, cfg.ot_shrink, cfg.ot_group), et["meta"], r, cfg)
            if residual:
                new = W_T.detach().float().cpu() + new - decode_latents(codec_t, et["mu"], et["meta"], r, cfg)
            _write(W_T, new)
    return tgt
