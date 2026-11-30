"""
CKA + Protected Latent Interpolation (Satyam Jha), built on LS-Merge.

  routing         measured routing: transfer only if the source is better on the fit split
  cka             step 1  layer matching (linear CKA, monotonic partial matching)
  task_vector     steps 2-3  latent codes, Gaussian-OT alignment, tau = z_{S->T} - z_T
  fisher          target gradients pulled back to latent space (latent Fisher)
  delta_filters   step 4  tau_FD (trim + Fisher damping, default) and tau_old (null-space projection)
  guarded_merge   step 5  residual decoding, lambda search, held-out guard
  pipeline        merge(): runs every step in order and builds the report
  demo            tiny CPU demo
"""
from .cka import cka_matrix, layer_representations, linear_cka, match_layers, monotonic_match
from .delta_filters import filter_task_vectors, fisher_damped, nullspace_projection, random_control, trim_topk
from .fisher import latent_gradients, layer_gradients
from .guarded_merge import WeightPatcher, decoded_update, guarded_lambda_search
from .pipeline import merge, prepare_vaes, save_run
from .routing import routing_check
from .task_vector import build_task_vectors

__all__ = [
    "cka_matrix",
    "layer_representations",
    "linear_cka",
    "match_layers",
    "monotonic_match",
    "filter_task_vectors",
    "fisher_damped",
    "nullspace_projection",
    "random_control",
    "trim_topk",
    "latent_gradients",
    "layer_gradients",
    "WeightPatcher",
    "decoded_update",
    "guarded_lambda_search",
    "merge",
    "prepare_vaes",
    "save_run",
    "routing_check",
    "build_task_vectors",
]
