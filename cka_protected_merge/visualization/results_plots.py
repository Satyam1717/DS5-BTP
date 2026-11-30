"""Benchmark CSV -> grouped bars and per-benchmark change vs the target."""
from __future__ import annotations

import numpy as np

from .style import INK, MUTED, RUST, TEAL, plt, save_fig


def render_results(csv_path, out, made=None):
    """CSV: first column benchmark name, then one column per model. The first model column
    is treated as the target and the last as the merged model for the delta chart."""
    import csv
    made = [] if made is None else made
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r and r[0].strip()]
    names = [r[0] for r in body]
    vals = np.array([[float(v.strip().rstrip("%")) for v in r[1:]] for r in body])
    cols = header[1:]
    colors = [TEAL, MUTED, RUST, "#7FB3B0", "#E08A5F"][: len(cols)]
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.3), 4.2))
    w = 0.8 / len(cols); x = np.arange(len(names))
    for i, (c, col) in enumerate(zip(cols, colors)):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, vals[:, i], w, label=c, color=col)
    ax.set_xticks(x, names, rotation=15, ha="right"); ax.set_ylabel("score (%)")
    ax.set_title("Benchmark comparison"); ax.legend(ncol=len(cols), fontsize=8, loc="upper right")
    save_fig(fig, out, "results_bars.png", made)

    d = vals[:, -1] - vals[:, 0]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.1), 3.6))
    ax.bar(names, d, color=[TEAL if v >= 0 else RUST for v in d])
    for i, v in enumerate(d):
        ax.text(i, v + (0.08 if v >= 0 else -0.08), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=9, color=TEAL if v >= 0 else RUST, fontweight="bold")
    ax.axhline(0, color=INK, lw=0.8)
    pad = 0.3 * max(1e-9, np.abs(d).max())
    ax.set_ylim(min(0, d.min()) - pad, max(0, d.max()) + pad)
    ax.set_ylabel("pp vs target"); ax.set_title(f"{cols[-1]} minus {cols[0]}")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    save_fig(fig, out, "results_delta.png", made)
    return made
