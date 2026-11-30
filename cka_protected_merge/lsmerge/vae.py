"""Step 2 of LS-Merge: the Transformer chunk VAE and its two-stage training curriculum."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from common.config import ROLE_ID, ROLES, Config
from common.model_utils import encode_text, get_layers, get_module, get_weight, pad_batch, pad_id

from .chunking import chunk_mask, to_chunks


class ChunkVAE(nn.Module):
    """Role-conditioned Transformer VAE: one chunk -> tokens -> pooled latent code."""

    def __init__(self, chunk_size=256, token_dim=16, d_model=128, n_layers=2, n_heads=4,
                 latent_dim=128, n_roles=len(ROLES)):
        super().__init__()
        assert chunk_size % token_dim == 0
        self.chunk_size, self.token_dim, self.latent_dim = chunk_size, token_dim, latent_dim
        self.n_tok = chunk_size // token_dim
        self.hparams = dict(chunk_size=chunk_size, token_dim=token_dim, d_model=d_model,
                            n_layers=n_layers, n_heads=n_heads, latent_dim=latent_dim, n_roles=n_roles)

        def block():
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                               batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

        self.inp = nn.Linear(token_dim, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, self.n_tok, d_model) * 0.02)
        self.pos_dec = nn.Parameter(torch.randn(1, self.n_tok, d_model) * 0.02)
        self.role = nn.Embedding(n_roles, d_model)
        self.encoder, self.decoder = block(), block()
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)
        self.from_z = nn.Linear(latent_dim, self.n_tok * d_model)
        self.out = nn.Linear(d_model, token_dim)

    def encode(self, x, role_ids):
        h = self.inp(x.view(-1, self.n_tok, self.token_dim)) + self.pos_enc + self.role(role_ids)[:, None]
        h = self.encoder(h).mean(1)
        return self.to_mu(h), self.to_logvar(h).clamp(-12, 8)

    def decode(self, z, role_ids):
        h = self.from_z(z).view(-1, self.n_tok, self.pos_dec.shape[-1]) + self.pos_dec + self.role(role_ids)[:, None]
        return self.out(self.decoder(h)).reshape(-1, self.chunk_size)

    def save(self, path):
        torch.save({"hparams": self.hparams, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        vae = cls(**ck["hparams"])
        vae.load_state_dict(ck["state"])
        return vae.to(device).eval()

    @classmethod
    def from_config(cls, cfg: Config):
        return cls(cfg.chunk_size, cfg.token_dim, cfg.d_model, cfg.vae_layers, cfg.vae_heads, cfg.latent_dim)


@torch.no_grad()
def input_activation_scales(model, tok, texts, layers, roles, cfg: Config) -> dict:
    """Mean |input activation| per input feature of every (layer, role) linear.
    Used as activation-sensitivity weights for the VAE reconstruction loss."""
    stats, hooks = {}, []
    for l in layers:
        for r in roles:
            def hook(_m, inp, _o, key=(l, r)):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1]).mean(0).cpu()
                s, n = stats.get(key, (0, 0))
                stats[key] = (s + x, n + 1)
            hooks.append(get_module(model, l, r).register_forward_hook(hook))
    model.eval()
    for i in range(0, len(texts), cfg.eval_batch):
        seqs = [encode_text(tok, t)[: cfg.max_len] for t in texts[i : i + cfg.eval_batch]]
        ids, mask = pad_batch(seqs, pad_id(tok), cfg.device)
        model(input_ids=ids, attention_mask=mask)
    for h in hooks:
        h.remove()
    return {k: s / n for k, (s, n) in stats.items()}


def collect_training_chunks(model, roles, cfg: Config, act_scales=None):
    """Chunks, per-element loss weights and role ids from every (layer, role) matrix,
    subsampled to at most cfg.max_train_chunks."""
    xs, ws, rs = [], [], []
    keys = [(l, r) for l in range(len(get_layers(model))) for r in roles]
    total = sum(get_weight(model, l, r).numel() for l, r in keys) / cfg.chunk_size
    frac = min(1.0, cfg.max_train_chunks / max(total, 1))
    for l, r in keys:
        W = get_weight(model, l, r)
        x, meta = to_chunks(W, cfg.chunk_size, fixed_scale=cfg.fixed_scale)
        if act_scales is not None and (l, r) in act_scales:
            s = act_scales[(l, r)]
            S = (s / (s.mean() + 1e-8))[None, :].expand(W.shape[0], -1)
            w, _ = to_chunks(S, cfg.chunk_size, standardise=False)
        else:
            w = chunk_mask(meta, cfg.chunk_size)
        w = w * chunk_mask(meta, cfg.chunk_size)  # padding never counts
        idx = torch.randperm(x.shape[0])[: max(1, int(round(frac * x.shape[0])))]
        xs.append(x[idx]); ws.append(w[idx]); rs.append(torch.full((len(idx),), ROLE_ID[r]))
    return torch.cat(xs), torch.cat(ws), torch.cat(rs)


def train_vae(vae: ChunkVAE, X, Wt, R, cfg: Config, log=print) -> ChunkVAE:
    """Two-stage LS-Merge curriculum: AE warm-up (KL off), then VAE with annealed beta."""
    vae = vae.to(cfg.device).train()
    opt = torch.optim.AdamW(vae.parameters(), lr=cfg.vae_lr)
    n = X.shape[0]
    steps_vae = cfg.vae_epochs * math.ceil(n / cfg.vae_batch)
    step = 0
    for stage, epochs in (("ae", cfg.ae_epochs), ("vae", cfg.vae_epochs)):
        for ep in range(epochs):
            perm = torch.randperm(n)
            tot_rec = tot_kl = 0.0
            for i in range(0, n, cfg.vae_batch):
                b = perm[i : i + cfg.vae_batch]
                x, w, r = X[b].to(cfg.device), Wt[b].to(cfg.device), R[b].to(cfg.device)
                mu, logvar = vae.encode(x, r)
                if stage == "ae":
                    z, kl, beta = mu, torch.zeros((), device=x.device), 0.0
                else:
                    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
                    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
                    beta = cfg.beta_max * min(1.0, step / max(1, steps_vae // 2))
                    step += 1
                rec = ((vae.decode(z, r) - x).pow(2) * w).sum(-1).mean() / cfg.chunk_size
                loss = rec + beta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                opt.step()
                tot_rec += rec.item() * len(b); tot_kl += kl.item() * len(b)
            log(f"  [{stage}] epoch {ep + 1}/{epochs}  rec={tot_rec / n:.4f}  kl={tot_kl / n:.4f}")
    return vae.eval()


def freeze(vae):
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae
