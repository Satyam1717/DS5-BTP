"""Weight statistics per layer and role: std, excess kurtosis, heavy tails, PCA spectrum."""
from __future__ import annotations

import numpy as np
import torch

from common.config import ROLES
from common.model_utils import get_layers, get_weight, has_role

from .style import MUTED, ROLE_COLORS, RUST, TEAL, plt, save_fig


def _excess_kurtosis(x):
    x = x.double().flatten(); x = (x - x.mean()) / (x.std() + 1e-12)
    return float((x ** 4).mean() - 3)


@torch.no_grad()
def render_weights(models: list, out, made=None):
    """models: list of (label, model)."""
    made = [] if made is None else made
    styles = ["-", "--", ":", "-."]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mi, (name, model) in enumerate(models):
        n = len(get_layers(model))
        for r in ROLES:
            if not has_role(model, r):
                continue
            W = [get_weight(model, l, r).float() for l in range(n)]
            axes[0].plot(range(n), [w.std().item() for w in W], styles[mi % 4], color=ROLE_COLORS[r],
                         label=f"{r}" if mi == 0 else None)
            axes[1].plot(range(n), [_excess_kurtosis(w) for w in W], styles[mi % 4], color=ROLE_COLORS[r])
    axes[0].set_title("Weight std per layer"); axes[1].set_title("Excess kurtosis per layer (heavy tails)")
    for ax in axes:
        ax.set_xlabel("layer")
    axes[0].legend(ncol=4, fontsize=8, title="role")
    if len(models) > 1:
        names = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dash-dot"}
        fig.text(0.5, -0.04, "   ".join(f"{names[styles[i % 4]]}: {n}" for i, (n, _) in enumerate(models)),
                 ha="center", fontsize=9, color=MUTED)
    save_fig(fig, out, "weight_stats.png", made)

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), squeeze=False)
    grid = np.linspace(-8, 8, 400)
    for ax, (name, model) in zip(axes[0], models):
        mid = len(get_layers(model)) // 2
        x = torch.cat([((w := get_weight(model, mid, r).float().flatten()) - w.mean()) / (w.std() + 1e-12)
                       for r in ROLES if has_role(model, r)]).numpy()
        ax.hist(np.clip(x, -8, 8), bins=200, density=True, color=TEAL, alpha=0.75, log=True)
        ax.plot(grid, np.exp(-grid ** 2 / 2) / np.sqrt(2 * np.pi), color=RUST, lw=1.4, label="standard normal")
        ax.set_ylim(1e-6, 1); ax.set_title(f"{name}: layer {mid} (standardised)", fontsize=10)
        ax.set_xlabel("z-score"); ax.legend(fontsize=8)
    save_fig(fig, out, "weight_hist.png", made)

    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), squeeze=False)
    for ax, (name, model) in zip(axes[0], models):
        n = len(get_layers(model))
        for l, c in zip(sorted({0, n // 2, n - 1}), [TEAL, MUTED, RUST]):
            W = get_weight(model, l, "k").float()
            s = torch.linalg.svdvals(W - W.mean(0)).pow(2)
            ax.plot(np.arange(1, len(s) + 1), (s.cumsum(0) / s.sum()).numpy(), color=c, label=f"layer {l}")
        ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("components")
        ax.set_ylabel("cumulative explained variance"); ax.set_title(f"{name}: k_proj PCA spectrum", fontsize=10)
        ax.legend(fontsize=8)
    save_fig(fig, out, "pca_spectrum.png", made)
    return made
