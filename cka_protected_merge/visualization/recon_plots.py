"""VAE reconstruction fidelity: distribution incl. tails, element-wise scatter, per-matrix error."""
from __future__ import annotations

import numpy as np
import torch

from common.config import ROLES
from common.model_utils import get_layers, get_weight

from .style import RUST, TEAL, plt, save_fig


@torch.no_grad()
def render_recon(model, codec, cfg, out, layer=None, role="q", made=None, label="model"):
    from lsmerge.codec import decode_latents, encode_matrix, reconstruct_model
    made = [] if made is None else made
    layer = len(get_layers(model)) // 2 if layer is None else layer
    W = get_weight(model, layer, role).float().cpu()
    enc = encode_matrix(codec, W, role, cfg)
    Wr = decode_latents(codec, enc["mu"], enc["meta"], role, cfg)
    a, b = W.flatten().numpy(), Wr.flatten().numpy()

    fig, ax = plt.subplots(figsize=(6, 3.8))
    lim = np.percentile(np.abs(a), 99.99)
    bins = np.linspace(-lim, lim, 150)
    ax.hist(a, bins=bins, density=True, alpha=0.6, color=TEAL, label="original", log=True)
    ax.hist(b, bins=bins, density=True, alpha=0.6, color=RUST, label="VAE reconstruction", log=True)
    ax.set_title(f"{label}: layer {layer} {role}_proj — distribution incl. tails", fontsize=10); ax.legend(fontsize=8)
    save_fig(fig, out, "recon_hist.png", made)

    idx = np.random.default_rng(0).choice(a.size, size=min(20000, a.size), replace=False)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(a[idx], b[idx], s=2, alpha=0.3, color=TEAL)
    ax.plot([-lim, lim], [-lim, lim], color=RUST, lw=1)
    r = np.corrcoef(a, b)[0, 1]
    ax.set_xlabel("original"); ax.set_ylabel("reconstruction"); ax.set_title(f"Element-wise fidelity (r = {r:.3f})")
    save_fig(fig, out, "recon_scatter.png", made)

    rep = reconstruct_model(codec, model, cfg)
    layers = sorted({int(k.split("_")[0][1:]) for k in rep})
    M = np.array([[rep.get(f"L{l}_{r}", {}).get("rel_error", np.nan) for r in ROLES] for l in layers])
    fig, ax = plt.subplots(figsize=(5.4, max(3, len(layers) * 0.28 + 1.4)))
    im = ax.imshow(M, aspect="auto", cmap="magma_r", origin="lower")
    ax.set_xticks(range(len(ROLES)), ROLES); ax.set_yticks(range(len(layers)), [f"L{l}" for l in layers])
    ax.set_title("Relative reconstruction error ‖W−Ŵ‖/‖W‖"); fig.colorbar(im, ax=ax, fraction=0.05)
    save_fig(fig, out, "recon_error.png", made)
    return made
