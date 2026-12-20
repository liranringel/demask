"""Shared utilities for Dream and LLaDA2 models."""

from .dependency_predictor import DependencyPredictor
from .explicit_tv import compute_tv_matrix, create_explicit_tv_hook, visualize_tv_matrix
from .select_subset import select_subset
from .model_utils import (
    align_logits,
    build_block_attention_mask,
    build_block_causal_mask,
    forward_model,
    get_attention_mask_for_tv,
    get_model_type,
)

__all__ = [
    "DependencyPredictor",
    "compute_tv_matrix",
    "create_explicit_tv_hook",
    "visualize_tv_matrix",
    "select_subset",
    "align_logits",
    "build_block_attention_mask",
    "build_block_causal_mask",
    "forward_model",
    "get_attention_mask_for_tv",
    "get_model_type",
]
