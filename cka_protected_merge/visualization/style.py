"""Shared look for every figure: palette, matplotlib defaults, saving and the HTML gallery."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROLES  # noqa: E402

TEAL, RUST, INK, MUTED, HAIR = "#145C66", "#C4522B", "#1A1A1A", "#5A5A5A", "#D9E0DF"
ROLE_COLORS = dict(zip(ROLES, ["#145C66", "#2E8B8B", "#7FB3B0", "#0B3B42", "#C4522B", "#E08A5F", "#8C3A1C"]))
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def save_fig(fig, out, name, made):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    made.append(name)
    print("  wrote", path)


def write_index(out, made, title="Merge visualisations"):
    cards = "\n".join(f'<figure><img src="{m}" alt="{m}"><figcaption>{m}</figcaption></figure>' for m in made)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:Calibri,Arial,sans-serif;background:#F8F6F1;color:#1A1A1A;margin:2rem}}
h1{{font-family:Georgia,serif}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:1.2rem}}
figure{{background:#fff;border:1px solid #E2E2E2;border-radius:10px;margin:0;padding:.8rem}}
img{{width:100%}}figcaption{{font-family:Consolas,monospace;font-size:.8rem;color:#5A5A5A}}</style></head>
<body><h1>{title}</h1><div class="g">{cards}</div></body></html>"""
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(html)
    print("  wrote", os.path.join(out, "index.html"))
