"""Step 5: residual decoding, lambda search on the fit split and the held-out guard."""
from __future__ import annotations

import torch

from common.config import ChunkMeta, Config
from common.evaluation import nll_per_char
from common.model_utils import get_weight
from lsmerge.codec import role_ids


@torch.no_grad()
def decoded_update(vae, z_T, tau_f, lam: float, meta: ChunkMeta, role: str, cfg: Config) -> torch.Tensor:
    """Residual decoding: dW = Dec(z_T + lam*tau') - Dec(z_T). Cancels VAE reconstruction
    error, so lam = 0 reproduces the target exactly."""
    parts = []
    for s in range(0, z_T.shape[0], cfg.chunk_batch):
        z = z_T[s : s + cfg.chunk_batch].to(cfg.device)
        t = tau_f[s : s + cfg.chunk_batch].to(cfg.device)
        r = role_ids(role, z.shape[0], cfg.device)
        parts.append((vae.decode(z + lam * t, r) - vae.decode(z, r)).float().cpu())
    return torch.cat(parts).flatten()[: meta.numel].view(meta.shape) * meta.std


class WeightPatcher:
    """Applies W = W_T + dW(lam) to every merged matrix; apply(0) restores the target."""

    def __init__(self, target, vae_t, store: dict, cfg: Config):
        self.target, self.vae, self.store, self.cfg = target, vae_t, store, cfg
        self.backup = {k: get_weight(target, *k).detach().clone().cpu() for k in store}

    @torch.no_grad()
    def apply(self, lam: float):
        for k, e in self.store.items():
            W = get_weight(self.target, *k)
            dW = decoded_update(self.vae, e["z_T"], e["tau_f"], lam, e["meta"], k[1], self.cfg) if lam else 0
            W.copy_((self.backup[k].float() + dW).to(W.dtype))


def _scores(model, tok, tr, re, cfg):
    return nll_per_char(model, tok, tr, cfg), nll_per_char(model, tok, re, cfg)


def _passes(gain, drop, cfg):
    return gain > cfg.min_gain and drop <= cfg.max_retention_drop


def guarded_lambda_search(target, tok_t, patcher: WeightPatcher, splits: dict, cfg: Config, log=print) -> dict:
    """splits: {"tr_fit", "re_fit", "tr_held", "re_held"}. Leaves the target at the chosen
    lambda (or unchanged) and returns {"lambda_search", "heldout"?, "decision"}."""
    base_tr, base_re = _scores(target, tok_t, splits["tr_fit"], splits["re_fit"], cfg)
    rows, best = [], None
    for lam in cfg.lambdas:
        patcher.apply(lam)
        tr, re_ = _scores(target, tok_t, splits["tr_fit"], splits["re_fit"], cfg)
        gain, drop = base_tr - tr, re_ - base_re
        ok = _passes(gain, drop, cfg)
        rows.append({"lambda": lam, "transfer_gain": gain, "retention_drop": drop, "accepted": ok})
        log(f"  lam={lam:<5} transfer gain={gain:+.4f}  retention drop={drop:+.4f}  {'OK' if ok else 'reject'}")
        if ok and (best is None or gain > best["transfer_gain"]):
            best = rows[-1]
    out = {"lambda_search": rows}
    if best is None:
        patcher.apply(0)
        log("No lambda passed the fit guard -> target unchanged.")
        out["decision"] = "fallback_to_target (no lambda passed the fit guard)"
        return out

    patcher.apply(0)
    h_tr0, h_re0 = _scores(target, tok_t, splits["tr_held"], splits["re_held"], cfg)
    patcher.apply(best["lambda"])
    h_tr, h_re = _scores(target, tok_t, splits["tr_held"], splits["re_held"], cfg)
    held = {"lambda": best["lambda"], "transfer_gain": h_tr0 - h_tr, "retention_drop": h_re - h_re0}
    out["heldout"] = held
    if _passes(held["transfer_gain"], held["retention_drop"], cfg):
        out["decision"] = f"merged (lambda={best['lambda']})"
        log(f"Held-out guard passed: {held}")
    else:
        patcher.apply(0)
        out["decision"] = "fallback_to_target (held-out guard failed)"
        log(f"Held-out guard failed: {held} -> target unchanged.")
    return out
