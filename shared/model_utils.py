"""
Model-specific utility functions for Dream and LLaDA support.

Centralizes differences between model types to avoid scattered conditionals.
"""

import torch


def get_model_type(model):
    """
    Return 'dream', 'llada1', or 'llada2'. Raises if unknown.
    """
    model_type = getattr(model.config, "model_type", None)
    if model_type:
        model_type = str(model_type).lower()
        if "llada2" in model_type:
            return "llada2"
        if model_type in ("llada", "llada1"):
            return "llada1"
        if "dream" in model_type:
            return "dream"

    name = getattr(model.config, "_name_or_path", None)
    if name is None:
        raise ValueError("Model config missing _name_or_path - cannot determine model type")
    name = name.lower()
    if "llada2" in name:
        return "llada2"
    if "llada" in name:
        return "llada1"
    if "dream" in name:
        return "dream"
    raise ValueError(f"Unknown model type: {name}. Expected 'llada1', 'llada2', or 'dream'.")


def build_block_causal_mask(num_blocks, block_length, device, dtype=torch.bfloat16):
    """
    Build LLaDA's block-diagonal causal mask.

    Structure: Lower triangular at block level, expanded to token level.
    - Within current block: full attention (can see all tokens in block)
    - Across blocks: causal (can only see previous blocks)

    Returns: (1, 1, L, L) log-space mask (0.0 = attend, -inf = don't attend)
    """
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    mask = block_mask.repeat_interleave(block_length, dim=0).repeat_interleave(block_length, dim=1)
    mask = mask.unsqueeze(0).unsqueeze(0).log().to(dtype)  # log-space for additive attention
    return mask


def build_block_attention_mask(
    attention_mask: torch.Tensor,
    seq_len: int,
    block_length: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Build block-causal attention mask and merge optional padding mask.

    attention_mask:
      - None/"full": no padding, just block-causal mask
      - [B, L]: padding mask (1 = keep, 0 = pad)
      - [B, 1, L, L]: precomputed mask (returned as-is)
    """
    num_blocks = (seq_len + block_length - 1) // block_length
    block_mask = build_block_causal_mask(num_blocks, block_length, device=device, dtype=dtype)
    block_mask = block_mask[:, :, :seq_len, :seq_len]

    if attention_mask is None or attention_mask == "full":
        return block_mask
    if attention_mask.dim() == 4:
        return attention_mask
    if attention_mask.dim() != 2:
        raise ValueError("attention_mask must be None, 'full', [B, L], or [B, 1, L, L].")

    if attention_mask.shape[1] < seq_len:
        # New (generated) positions are valid tokens, not padding.
        attention_mask = torch.nn.functional.pad(
            attention_mask, (0, seq_len - attention_mask.shape[1]), value=1
        )

    pad_mask = attention_mask[:, None, None, :].to(dtype)
    pad_mask = torch.where(
        pad_mask > 0,
        torch.zeros_like(pad_mask),
        torch.full_like(pad_mask, float("-inf")),
    )
    return block_mask + pad_mask


def get_attention_mask_for_tv(model, x, block_length=32):
    """
    Get appropriate attention mask for TV matrix computation.

    - Dream: Uses "full" string (model handles it internally)
    - LLaDA: Uses block-diagonal causal mask matching inference
    """
    model_type = get_model_type(model)
    if model_type == "llada2":
        B, L = x.shape
        num_blocks = (L + block_length - 1) // block_length
        return build_block_causal_mask(num_blocks, block_length, x.device)[:, :, :L, :L]
    if model_type == "llada1":
        return None
    return "full"


def align_logits(model, logits):
    """
    Align logits to match input token positions.

    - Dream (AR-style): Shift right - logits[i-1] predicts token[i]
    - LLaDA (MDLM): No shift - logits[i] predicts token[i]
    """
    if get_model_type(model) in ("llada1", "llada2"):
        return logits  # same-position prediction
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)  # shift for next-token


def forward_model(model, x, attention_mask, output_hidden_states=False):
    """
    Unified forward call handling model-specific signatures.

    - Dream: Requires tok_idx=None parameter
    - LLaDA: Standard HuggingFace signature
    """
    model_type = get_model_type(model)
    if attention_mask == "full":
        attention_mask = None
    if model_type in ("llada1", "llada2"):
        return model(x, attention_mask=attention_mask, output_hidden_states=output_hidden_states)
    return model(x, attention_mask=attention_mask, tok_idx=None, output_hidden_states=output_hidden_states)
