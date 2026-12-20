"""
Dependency Predictor for conditional independence-aware sampling.

Predicts pairwise token dependencies (TV) from Dream's hidden states,
replacing the expensive explicit TV computation (N+1 forward passes) with 1.

Design choices:
- Asymmetric output: TV[i,j] != TV[j,i]
- Hidden size from model config (no hardcoded defaults)
- Frozen backbone by default, but easy to switch to end-to-end training
- Float32 inference for stability
- Q/K factorization for training, merged single matrix for inference
"""

import math
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .select_subset import select_subset
from .explicit_tv import _top_p_logits, _top_k_logits


class DependencyPredictor(nn.Module):
    """
    Predicts pairwise token dependencies from hidden states.

    Uses Q/K factorization during training for better optimization dynamics.
    Can be merged to single matrix for inference (50% parameter reduction).

    Training: scores[i,j] = (h_i @ W_Q.T) @ (h_j @ W_K.T) = h_i @ W_Q.T @ W_K @ h_j
    Inference (merged): scores[i,j] = h_i @ W @ h_j where W = W_Q.T @ W_K

    Args:
        config: Dream model config (must have hidden_size)
    """

    def __init__(self, config):
        super().__init__()
        hidden_size = config.hidden_size

        self.hidden_size = hidden_size

        # Q/K factorization for training
        self.query_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Merged projection for inference (created by merge())
        self.proj = None
        self._merged = False

        # Scale factor for dot product
        self.scale = 1.0 / math.sqrt(hidden_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights to produce near-zero logits at start.

        This gives sigmoid outputs near 0.5 and BCE loss near 0.693.
        Standard attention init (std=0.02) produces large logits for large hidden_size.
        """
        # Scale by 1/sqrt(hidden_size) so dot products start small
        std = 1.0 / self.hidden_size
        nn.init.normal_(self.query_proj.weight, std=std)
        nn.init.normal_(self.key_proj.weight, std=std)

    def merge(self):
        """Merge Q/K into single projection for inference.

        Computes W = W_K.T @ W_Q in float32 for precision, then converts back.
        After merging, Q/K weights are deleted to save memory.

        Returns:
            self for method chaining
        """
        if self._merged:
            return self

        W_Q = self.query_proj.weight  # [H, H]
        W_K = self.key_proj.weight    # [H, H]
        original_dtype = W_Q.dtype
        device = W_Q.device

        # Compute merged weight in float32: W.T = W_Q.T @ W_K => W = W_K.T @ W_Q
        W_merged = (W_K.T.float() @ W_Q.float()).to(original_dtype)

        # Create merged projection
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(W_merged)
        self.proj = self.proj.to(device=device, dtype=original_dtype)

        # Remove Q/K to save memory
        del self.query_proj
        del self.key_proj
        self.query_proj = None
        self.key_proj = None

        self._merged = True
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask_positions: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """
        Compute dependency matrix from hidden states.

        Args:
            hidden_states: [B, L, H] from Dream's last layer
            mask_positions: Optional [N] indices of masked tokens.
                           If provided, only compute dependencies for these positions.
            return_logits: If True, return raw scores before sigmoid (for BCE with logits loss).

        Returns:
            If mask_positions is None: [B, L, L] full dependency matrix
            If mask_positions provided: [B, N, N] dependency matrix for masked positions only
        """
        B, L, H = hidden_states.shape

        if self._merged:
            # Inference path: use merged projection
            h = hidden_states
            if mask_positions is not None:
                h = h[:, mask_positions, :]  # [B, N, H]

            Y = self.proj(h)  # [B, N, H]
            scores = torch.bmm(Y, h.transpose(1, 2)) * self.scale
        else:
            # Training path: use Q/K factorization
            Q = self.query_proj(hidden_states)  # [B, L, H]
            K = self.key_proj(hidden_states)    # [B, L, H]

            if mask_positions is not None:
                Q = Q[:, mask_positions, :]  # [B, N, H]
                K = K[:, mask_positions, :]  # [B, N, H]

            # scores[i,j] = how much token j affects token i
            scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale

        if return_logits:
            # Return raw scores for BCE with logits loss (more numerically stable)
            return scores

        # Sigmoid to get [0, 1] range (TV is bounded)
        dep_matrix = torch.sigmoid(scores)

        # Zero out diagonal (self-dependency not meaningful)
        N = dep_matrix.shape[1]
        diag_mask = torch.eye(N, device=dep_matrix.device, dtype=torch.bool)
        dep_matrix = dep_matrix.masked_fill(diag_mask.unsqueeze(0), 0.0)

        return dep_matrix

    @classmethod
    def from_pretrained(cls, path: str, config):
        """Load a pretrained predictor.

        Args:
            path: Path to saved weights
            config: Dream model config
        """
        predictor = cls(config)
        state_dict = torch.load(path, map_location="cpu")
        predictor.load_state_dict(state_dict)
        return predictor

    def save_pretrained(self, path: str):
        """Save predictor weights."""
        torch.save(self.state_dict(), path)
