"""
Explicit TV (Total Variation) computation for conditional independence-aware sampling.

This module provides functions to compute pairwise token dependencies and select
approximately independent token subsets for Dream's diffusion generation.
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional, Callable

from .select_subset import select_subset
from .model_utils import forward_model, align_logits, get_attention_mask_for_tv


def compute_tv_matrix(
    model,
    x: torch.Tensor,
    mask_positions: torch.Tensor,
    temperature: float = 1.0,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Compute N×N TV matrix between masked positions.
    
    TV[i,j] = 0.5 * sum(|P(token_i | j masked) - P(token_i | j revealed)|)
    
    This measures how much revealing token j changes the distribution over token i.
    High TV means tokens i and j are dependent.
    
    Note: Diagonal is set to 0 since self-dependency is not meaningful for selection.
    
    Uses batched forward passes for efficiency.
    
    Args:
        model: Dream model
        x: Current token sequence [B, L] (B should be 1 for now)
        mask_positions: Tensor of indices that are currently masked [N]
        temperature: Temperature for computing probabilities
        batch_size: Max batch size for forward passes (controls memory usage)
        
    Returns:
        tv_matrix: N×N matrix of TV distances (diagonal is 0)
    """
    device = x.device
    B, L = x.shape
    N = len(mask_positions)
    assert B == 1, f"Expected batch size 1, got {B}"
    assert mask_positions.dim() == 1, f"Expected 1D mask_positions, got {mask_positions.dim()}D"

    if N == 0:
        return torch.zeros((0, 0), device=device)

    # 1. Base forward pass: get P(token_i | all masked) for all masked positions
    attention_mask = get_attention_mask_for_tv(model, x)
    with torch.no_grad():
        raw_logits = forward_model(model, x, attention_mask).logits
        assert raw_logits.shape[:2] == (B, L), f"Expected logits shape ({B}, {L}, V), got {raw_logits.shape}"
        V = raw_logits.shape[2]
        base_logits = align_logits(model, raw_logits)
    assert base_logits.shape == (B, L, V), f"Expected base_logits shape ({B}, {L}, {V}), got {base_logits.shape}"

    # Extract logits only for masked positions [N, vocab_size]
    base_logits_masked = base_logits[0, mask_positions]
    if temperature > 0:
        base_logits_masked = base_logits_masked / temperature
    assert base_logits_masked.shape == (N, V), f"Expected base_logits_masked shape ({N}, {V}), got {base_logits_masked.shape}"
    base_probs = F.softmax(base_logits_masked, dim=-1)  # [N, vocab_size]
    assert base_probs.shape == (N, V), f"Expected base_probs shape ({N}, {V}), got {base_probs.shape}"

    # Sample token for each masked position (for revealing)
    # Sampling (vs argmax) lets MSE-trained predictor learn E_{x_j}[TV(...)]
    sampled_tokens = torch.multinomial(base_probs, num_samples=1).squeeze(-1)  # [N]
    assert sampled_tokens.shape == (N,), f"Expected sampled_tokens shape ({N},), got {sampled_tokens.shape}"

    # 2. Create batched inputs: one copy per position to reveal
    # Each copy has one different mask position revealed
    # Shape: [N, seq_len]
    x_batch = x.expand(N, -1).clone()  # [N, seq_len]
    assert x_batch.shape == (N, L), f"Expected x_batch shape ({N}, {L}), got {x_batch.shape}"
    
    # Reveal position j in batch element j
    batch_indices = torch.arange(N, device=device)
    x_batch[batch_indices, mask_positions] = sampled_tokens
    
    # 3. Forward pass in batches for memory efficiency
    tv_matrix = torch.zeros((N, N), device=device)
    
    for batch_start in range(0, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        B_sub = batch_end - batch_start
        x_subbatch = x_batch[batch_start:batch_end]  # [B_sub, seq_len]
        assert x_subbatch.shape == (B_sub, L), f"Expected x_subbatch shape ({B_sub}, {L}), got {x_subbatch.shape}"

        with torch.no_grad():
            revealed_logits = forward_model(model, x_subbatch, attention_mask).logits
            assert revealed_logits.shape == (B_sub, L, V), f"Expected revealed_logits shape ({B_sub}, {L}, {V}), got {revealed_logits.shape}"
            revealed_logits = align_logits(model, revealed_logits)

        # Extract logits at mask positions for each batch element
        # revealed_logits: [B_sub, seq_len, vocab_size]
        # We want [B_sub, N, vocab_size] - logits at mask positions for each batch element
        revealed_logits_masked = revealed_logits[:, mask_positions, :]  # [B_sub, N, vocab_size]

        if temperature > 0:
            revealed_logits_masked = revealed_logits_masked / temperature

        assert revealed_logits_masked.shape == (B_sub, N, V), f"Expected revealed_logits_masked shape ({B_sub}, {N}, {V}), got {revealed_logits_masked.shape}"
        revealed_probs = F.softmax(revealed_logits_masked, dim=-1)  # [B_sub, N, vocab_size]
        assert revealed_probs.shape == (B_sub, N, V), f"Expected revealed_probs shape ({B_sub}, {N}, {V}), got {revealed_probs.shape}"

        # Compute TV for each (i, j) pair in this batch
        # base_probs: [N, vocab_size]
        # revealed_probs: [B_sub, N, vocab_size] where B_sub is batch, N is mask positions
        # TV[i, j] = 0.5 * sum_v |base_probs[i, v] - revealed_probs[j, i, v]|
        # For batch element j, we have revealed position j, so compare with base

        for local_j, global_j in enumerate(range(batch_start, batch_end)):
            # revealed_probs[local_j] is [N, vocab_size] - probs when position j is revealed
            tv_values = 0.5 * torch.abs(base_probs - revealed_probs[local_j]).sum(dim=-1)  # [N]
            assert tv_values.shape == (N,), f"Expected tv_values shape ({N},), got {tv_values.shape}"
            tv_values[global_j] = 0.0  # Diagonal is 0
            tv_matrix[:, global_j] = tv_values
    
    # Make symmetric (average of TV[i,j] and TV[j,i])
    # tv_matrix = (tv_matrix + tv_matrix.T) / 2

    assert tv_matrix.shape == (N, N), f"Expected tv_matrix shape ({N}, {N}), got {tv_matrix.shape}"
    return tv_matrix


def create_explicit_tv_hook(
    model,
    tokenizer,
    tokens_per_step: int,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    verbose: bool = False,
    show_progress: bool = False,
    print_steps: bool = False,
    tv_batch_size: int = 32,
    subset_alg: str = "greedy",
    stop_threshold: float = -1.0,
) -> Tuple[Callable, dict]:
    """
    Create a hook function that implements explicit TV-based token selection.
    
    The hook completely overrides Dream's selection, choosing tokens based on
    pairwise TV (conditional independence).
    
    Args:
        model: Dream model
        tokenizer: Tokenizer (for mask_token_id)
        tokens_per_step: Number of tokens to unmask per step
        temperature: Sampling temperature
        top_p: Top-p filtering
        top_k: Top-k filtering
        verbose: Print debug info
        show_progress: Show tqdm progress bar
        print_steps: Print intermediate generation at each step
        
    Returns:
        Tuple of (hook_function, state_dict) where state_dict contains debug info
    """
    mask_token_id = tokenizer.mask_token_id
    
    # State maintained across steps
    state = {
        "prev_mask": None,  # Mask from previous step
        "step": 0,
        "tv_matrices": [],  # Store for analysis
        "selected_per_step": [],
        "pbar": None,  # Progress bar
        "total_masks": None,  # For progress tracking
        "prompt_len": None,  # For print_steps
    }
    
    def hook(step: int, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """
        Hook called at each generation step.
        
        Args:
            step: Current step (None for initial call)
            x: Current tokens [B, L] - after Dream's selection
            logits: Logits from forward pass [B, L, V]
            
        Returns:
            Modified x with our selection applied
        """
        if step is None:
            # Initial call before generation starts
            state["prev_mask"] = (x == mask_token_id).clone()
            state["total_masks"] = state["prev_mask"].sum().item()
            # Find where generation starts (first mask position)
            mask_positions = torch.where(state["prev_mask"][0])[0]
            state["prompt_len"] = mask_positions[0].item() if len(mask_positions) > 0 else len(x[0])
            if show_progress:
                from tqdm import tqdm
                state["pbar"] = tqdm(total=state["total_masks"], desc="Unmasking tokens")
            return x
        
        # Get current mask positions
        current_mask = (x == mask_token_id)
        prev_mask = state["prev_mask"]
        
        # Positions that are still masked (we'll work with these)
        mask_positions = torch.where(prev_mask[0])[0]
        
        if len(mask_positions) == 0:
            # No more tokens to unmask
            if state["pbar"] is not None:
                state["pbar"].close()
            return x
        
        # Reset x to previous state (ignore Dream's selection)
        x = x.clone()
        x[prev_mask] = mask_token_id
        
        # Compute TV matrix for masked positions
        tv_matrix = compute_tv_matrix(
            model=model,
            x=x,
            mask_positions=mask_positions,
            temperature=temperature,
            batch_size=tv_batch_size,
        )
        
        if verbose:
            print(f"Step {step}: {len(mask_positions)} masked, TV matrix computed")
            state["tv_matrices"].append(tv_matrix.cpu())
        
        # Select tokens using configured algorithm
        k = min(tokens_per_step, len(mask_positions))
        selected_indices = select_subset(tv_matrix, k, algorithm=subset_alg, stop_threshold=stop_threshold, logits=logits[0, mask_positions])
        state["selected_per_step"].append(selected_indices)
        
        if verbose:
            print(f"  Selected {len(selected_indices)} tokens: {selected_indices}")
        
        # Get the actual positions in the sequence
        selected_positions = mask_positions[selected_indices]
        
        # Sample tokens for selected positions
        if logits is not None:
            selected_logits = logits[0, selected_positions]  # [k, vocab_size]
            
            if temperature > 0:
                selected_logits = selected_logits / temperature
            if top_p is not None and top_p < 1:
                selected_logits = _top_p_logits(selected_logits, top_p)
            if top_k is not None:
                selected_logits = _top_k_logits(selected_logits, top_k)
            
            probs = F.softmax(selected_logits, dim=-1)
            
            if temperature > 0:
                try:
                    sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
                except:
                    sampled_tokens = probs.argmax(dim=-1)
            else:
                sampled_tokens = probs.argmax(dim=-1)
            
            # Apply sampled tokens
            x[0, selected_positions] = sampled_tokens
            
            # Update progress bar
            if state["pbar"] is not None:
                state["pbar"].update(len(selected_positions))
        
        # Update state for next step
        state["prev_mask"] = (x == mask_token_id).clone()
        state["step"] = step + 1
        
        # Print intermediate step with colored new tokens
        if print_steps:
            # ANSI color codes - green background with black text for visibility
            GREEN_BG = "\033[42;30m"  # Green background, black text
            RESET = "\033[0m"
            
            gen_tokens = x[0, state["prompt_len"]:]
            # Build the output with colored new tokens
            parts = []
            for i, tok in enumerate(gen_tokens.tolist()):
                pos = state["prompt_len"] + i
                tok_text = tokenizer.decode([tok])
                if tok == mask_token_id:
                    parts.append("▒")  # Block character for masked tokens
                elif pos in selected_positions.tolist():
                    # This token was just revealed - color it
                    parts.append(f"{GREEN_BG}{tok_text}{RESET}")
                else:
                    parts.append(tok_text)
            gen_text = "".join(parts)
            # Truncate at eos
            if tokenizer.eos_token in gen_text:
                gen_text = gen_text.split(tokenizer.eos_token)[0]
            print(f"Step {step}: {gen_text}")
            print("-" * 80)
        
        return x
    
    return hook, state


def _top_p_logits(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Apply top-p (nucleus) filtering to logits."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    # Shift the indices to the right to keep the first token above the threshold
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
    return logits


def _top_k_logits(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Apply top-k filtering to logits."""
    top_k = min(top_k, logits.size(-1))  # Safety check
    # Remove all tokens with a probability less than the last token of the top-k
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)
    return logits


def visualize_tv_matrix(
    tv_matrix: torch.Tensor,
    labels: Optional[List[str]] = None,
    title: str = "Pairwise TV Matrix",
    save_path: Optional[str] = None,
):
    """
    Visualize a TV matrix as a heatmap.
    
    Args:
        tv_matrix: N×N TV matrix
        labels: Optional token labels for axes
        title: Plot title
        save_path: If provided, save figure to this path
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed, skipping visualization")
        return
    
    matrix = tv_matrix.cpu().numpy() if torch.is_tensor(tv_matrix) else tv_matrix
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap='Reds', vmin=0, vmax=1)
    
    ax.set_title(title)
    ax.set_xlabel("Token j (revealed)")
    ax.set_ylabel("Token i")
    
    if labels is not None and len(labels) <= 20:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
    
    plt.colorbar(im, ax=ax, label='TV Distance')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")
    else:
        # Default: save to tv_matrix.png for remote machines
        default_path = "tv_matrix.png"
        plt.savefig(default_path, dpi=150)
        print(f"Saved figure to {default_path}")
    
    plt.close()
