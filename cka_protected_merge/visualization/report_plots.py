"""Figures from a merge run: CKA, layer matching, task vectors, Fisher, latent alignment, lambda search."""
from __future__ import annotations

import json
import os

import numpy as np

from common.config import ROLES

from .style import HAIR, INK, MUTED, RUST, TEAL, plt, save_fig


def load_run(run_dir):
    with open(os.path.join(run_dir, "merge_report.json")) as f:
        report = json.load(f)
    arts = {}
    p = os.path.join(run_dir, "artifacts.npz")
    if os.path.exists(p):
        with np.load(p) as z:
            for k in z.files:
                key, field = k.split("/", 1)
                arts.setdefault(key, {})[field] = z[k]
    return report, arts


def _grid(arts, field):
    """layers x roles matrix of a scalar artifact field (NaN where missing)."""
    layers = sorted({int(k.split("_")[0][1:]) for k in arts})
    M = np.full((len(layers), len(ROLES)), np.nan)
    for i, l in enumerate(layers):
        for j, r in enumerate(ROLES):
            v = arts.get(f"L{l}_{r}", {}).get(field)
            if v is not None:
                M[i, j] = float(v)
    return layers, M


def plot_cka(report, out, made):
    C = np.array(report["cka_matrix"])
    fig, ax = plt.subplots(figsize=(max(5, C.shape[1] * 0.35 + 2), max(4, C.shape[0] * 0.3 + 1.5)))
    im = ax.imshow(C, cmap="viridis", aspect="auto", origin="lower", vmin=0, vmax=1)
    m = {int(t): v["source_layer"] for t, v in report.get("matches", {}).items()}
    if m:
        ts = sorted(m)
        ax.plot(ts, [m[t] for t in ts], "-o", color=RUST, lw=1.6, ms=5, label="matched path")
        ax.legend(loc="upper left")
    ax.set_xlabel("target layer"); ax.set_ylabel("source layer")
    ax.set_title("Layer similarity (linear CKA)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="CKA")
    save_fig(fig, out, "cka_heatmap.png", made)


def plot_layer_matching(report, out, made):
    C = np.array(report["cka_matrix"]); nS, nT = C.shape
    m = {int(t): v for t, v in report.get("matches", {}).items()}
    fig, ax = plt.subplots(figsize=(5.5, max(4, max(nS, nT) * 0.28)))
    ys = lambda n: np.linspace(0, 1, n)
    S, T = ys(nS), ys(nT)
    for t, v in m.items():
        ax.plot([0, 1], [S[v["source_layer"]], T[t]], color=TEAL, alpha=0.25 + 0.75 * max(0, v["cka"]),
                lw=0.8 + 2.5 * max(0, v["cka"]))
    ax.scatter(np.zeros(nS), S, s=36, color=MUTED, zorder=3)
    ax.scatter(np.ones(nT), T, s=36, color=[TEAL if t in m else HAIR for t in range(nT)], zorder=3)
    for i, y in enumerate(S):
        ax.text(-0.04, y, f"S{i}", ha="right", va="center", fontsize=7, color=MUTED)
    for i, y in enumerate(T):
        ax.text(1.04, y, f"T{i}", ha="left", va="center", fontsize=7, color=TEAL if i in m else MUTED)
    ax.set_xlim(-0.25, 1.25); ax.axis("off")
    ax.set_title(f"Layer correspondence ({len(m)}/{nT} target layers matched)")
    ax.set_ylim(-0.12, 1.04)
    ax.text(0, -0.1, "source", ha="center", color=INK, fontweight="bold")
    ax.text(1, -0.1, "target", ha="center", color=INK, fontweight="bold")
    save_fig(fig, out, "layer_matching.png", made)


def plot_task_vectors(arts, out, made):
    layers, tau = _grid(arts, "tau_norm")
    _, zt = _grid(arts, "z_T_norm")
    _, tf = _grid(arts, "tau_f_norm")
    panels = [("|τ| / |z_T|\nsize of the source proposal", tau / zt, "magma")]
    if not np.all(np.isnan(tf)):
        panels.append(("|τ′| / |τ|\nshare kept after filtering", tf / tau, "viridis"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), max(3, len(layers) * 0.28 + 1.4)))
    axes = np.atleast_1d(axes)
    for ax, (title, M, cmap) in zip(axes, panels):
        im = ax.imshow(M, aspect="auto", cmap=cmap, origin="lower")
        ax.set_xticks(range(len(ROLES)), ROLES); ax.set_yticks(range(len(layers)), [f"T{l}" for l in layers])
        ax.set_title(title, fontsize=10); fig.colorbar(im, ax=ax, fraction=0.05)
    fig.suptitle("Task vectors per layer and projection role", fontweight="bold", y=1.08)
    save_fig(fig, out, "task_vector_heatmap.png", made)


def plot_fisher(arts, out, made):
    layers, Fm = _grid(arts, "fisher_mean")
    if np.all(np.isnan(Fm)):
        return
    fig, ax = plt.subplots(figsize=(5.4, max(3, len(layers) * 0.28 + 1.4)))
    im = ax.imshow(np.log10(Fm + 1e-30), aspect="auto", cmap="cividis", origin="lower")
    ax.set_xticks(range(len(ROLES)), ROLES); ax.set_yticks(range(len(layers)), [f"T{l}" for l in layers])
    ax.set_title("Target sensitivity: log10 mean latent Fisher")
    fig.colorbar(im, ax=ax, fraction=0.05)
    save_fig(fig, out, "fisher_heatmap.png", made)


def _pca2(*mats):
    X = np.concatenate(mats); mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return [(M - mu) @ Vt[:2].T for M in mats]


def plot_latent_alignment(arts, out, made, role=None):
    roles = [role] if role else [r for r in ROLES if any(k.endswith("_" + r) and "z_T" in v for k, v in arts.items())][:1]
    if not roles:
        return
    r = roles[0]
    ks = [k for k in arts if k.endswith("_" + r) and "z_T" in arts[k]]
    zt = np.concatenate([arts[k]["z_T"] for k in ks]); zs = np.concatenate([arts[k]["z_S"] for k in ks])
    zst = np.concatenate([arts[k]["z_ST"] for k in ks])
    a, b, c = _pca2(zt, zs, zst)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for ax, other, title in ((axes[0], b, "Before alignment"), (axes[1], c, "After Gaussian OT")):
        ax.scatter(*a.T, s=8, alpha=0.5, color=TEAL, label="target z_T")
        ax.scatter(*other.T, s=8, alpha=0.5, color=RUST, label="source z_S" if other is b else "aligned z_S→T")
        ax.set_title(title); ax.set_xlabel("PC 1"); ax.legend(loc="best", markerscale=2)
    axes[0].set_ylabel("PC 2")
    fig.suptitle(f"Latent codes for role '{r}' across matched layers (PCA)", fontweight="bold")
    save_fig(fig, out, f"latent_alignment_{r}.png", made)


def plot_lambda(report, out, made):
    rows = report.get("lambda_search")
    if not rows:
        return
    lam = [r["lambda"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.plot(lam, [r["transfer_gain"] for r in rows], "-o", color=TEAL, label="transfer gain (↑ better)")
    ax.plot(lam, [r["retention_drop"] for r in rows], "-o", color=RUST, label="retention drop (↓ better)")
    tol = report.get("config", {}).get("max_retention_drop")
    span = max(1e-9, max(abs(v) for r in rows for v in (r["transfer_gain"], r["retention_drop"])))
    if tol is not None and tol <= 3 * span:
        ax.axhline(tol, ls="--", color=RUST, lw=0.8, alpha=0.6, label=f"retention tolerance ({tol})")
    elif tol is not None:
        ax.text(0.01, 0.02, f"retention tolerance {tol} (off-scale)", transform=ax.transAxes, fontsize=8, color=RUST)
    ax.axhline(0, color=HAIR, lw=1)
    for r in rows:
        if r["accepted"]:
            ax.axvspan(r["lambda"] - 0.004, r["lambda"] + 0.004, color=TEAL, alpha=0.12)
    if "heldout" in report:
        h = report["heldout"]
        ax.scatter([h["lambda"]], [h["transfer_gain"]], marker="*", s=180, color=INK, zorder=5,
                   label="held-out check")
    ax.set_xlabel("λ (merge strength)"); ax.set_ylabel("Δ NLL per character")
    ax.set_title(f"Guarded λ search — {report.get('decision', '')}", fontsize=10)
    ax.legend(fontsize=8)
    save_fig(fig, out, "lambda_search.png", made)


def render_report(run_dir, out, role=None):
    report, arts = load_run(run_dir)
    made = []
    if "cka_matrix" in report:
        plot_cka(report, out, made); plot_layer_matching(report, out, made)
    if arts:
        plot_task_vectors(arts, out, made); plot_fisher(arts, out, made)
        plot_latent_alignment(arts, out, made, role)
    plot_lambda(report, out, made)
    return made
