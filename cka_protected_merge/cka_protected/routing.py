"""Measured routing (as in FSALM): only transfer if the source is actually better."""
from __future__ import annotations

from common.config import Config
from common.evaluation import nll_per_char


def routing_check(source, tok_s, target, tok_t, fit_pairs, cfg: Config, log=print):
    """Returns (should_transfer, info). Compares answer NLL per character on the fit split."""
    s_nll = nll_per_char(source, tok_s, fit_pairs, cfg)
    t_nll = nll_per_char(target, tok_t, fit_pairs, cfg)
    log(f"Routing: source NLL/char={s_nll:.4f}  target={t_nll:.4f}")
    ok = cfg.force_transfer or (s_nll + cfg.route_margin < t_nll)
    return ok, {"source_nll": s_nll, "target_nll": t_nll}
