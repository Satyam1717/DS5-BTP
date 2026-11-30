"""Target sensitivity: retain-set gradients and their pull-back into latent space."""
from __future__ import annotations

import torch

from common.config import Config
from common.model_utils import encode_text, get_weight, pad_batch, pad_id
from lsmerge.chunking import to_chunks
from lsmerge.codec import role_ids


def layer_gradients(model, tok, texts, keys, cfg: Config) -> dict:
    """Per-batch LM-loss gradients for the selected target weights: key -> (n_b, *shape)."""
    params = {k: get_weight(model, *k) for k in keys}
    saved = [(p, p.requires_grad) for p in model.parameters()]  # restored at the end
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params.values():
        p.requires_grad_(True)
    model.eval()
    grads = {k: [] for k in keys}
    batches = [texts[i : i + cfg.grad_batch] for i in range(0, len(texts), cfg.grad_batch)][: cfg.fisher_batches]
    for b in batches:
        seqs = [encode_text(tok, t)[: cfg.max_len] for t in b]
        ids, mask = pad_batch(seqs, pad_id(tok), cfg.device)
        loss = model(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask == 0, -100)).loss
        loss.backward()
        for k, p in params.items():
            grads[k].append(p.grad.detach().float().cpu())
            p.grad = None
    for p, flag in saved:
        p.requires_grad_(flag)
    return {k: torch.stack(v) for k, v in grads.items()}


def latent_gradients(vae, z_T, meta, gW: torch.Tensor, role: str, cfg: Config) -> torch.Tensor:
    """g_z = J_dec^T (std * g_W) for every retain batch: (n_b, n_chunks, latent_dim).
    The decoder is chunk-local, so this runs chunk-batch by chunk-batch."""
    n_b = gW.shape[0]
    gx = torch.stack([to_chunks(g, cfg.chunk_size, standardise=False)[0] for g in gW]) * meta.std
    out = torch.empty(n_b, *z_T.shape)
    for s in range(0, z_T.shape[0], cfg.chunk_batch):
        z = z_T[s : s + cfg.chunk_batch].to(cfg.device)
        r = role_ids(role, z.shape[0], cfg.device)
        _, vjp_fn = torch.func.vjp(lambda zz: vae.decode(zz, r), z)
        for b in range(n_b):
            out[b, s : s + z.shape[0]] = vjp_fn(gx[b, s : s + z.shape[0]].to(cfg.device))[0].cpu()
    return out


def latent_fisher(g_z: torch.Tensor) -> torch.Tensor:
    """Diagonal empirical Fisher: mean over batches of g_z^2."""
    return g_z.pow(2).mean(0)
