"""
Visualisations, split by what they show.

  style          palette, matplotlib defaults, save_fig, write_index (HTML gallery)
  report_plots   from a merge run: CKA heatmap, layer matching, task vectors, Fisher,
                 latent alignment (before/after OT), lambda search
  weight_plots   weight std / kurtosis per layer and role, heavy tails, k_proj PCA spectrum
  results_plots  benchmark table -> bars and change vs target
  recon_plots    VAE reconstruction fidelity
"""
from .recon_plots import render_recon
from .report_plots import load_run, render_report
from .results_plots import render_results
from .style import save_fig, write_index
from .weight_plots import render_weights

__all__ = [
    "render_recon",
    "load_run",
    "render_report",
    "render_results",
    "save_fig",
    "write_index",
    "render_weights",
]
