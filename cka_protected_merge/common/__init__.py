"""Shared building blocks: configuration, model access, data helpers and evaluation."""
from .config import ROLES, ROLE_ID, ChunkMeta, Config
from .data import ByteTokenizer, load_pairs, split_pairs
from .evaluation import nll_per_char
from .model_utils import encode_text, get_layers, get_weight, has_role, pad_batch, pad_id

__all__ = [
    "ROLES",
    "ROLE_ID",
    "ChunkMeta",
    "Config",
    "ByteTokenizer",
    "load_pairs",
    "split_pairs",
    "nll_per_char",
    "encode_text",
    "get_layers",
    "get_weight",
    "has_role",
    "pad_batch",
    "pad_id",
]
