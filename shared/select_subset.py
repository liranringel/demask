from typing import List, Optional

import torch
import torch.nn.functional as F


def greedy_independent_subset(
    tv_matrix: torch.Tensor,
    k: int,
    stop_threshold: float,
    first_idx: Optional[int] = None,
) -> List[int]:
    """
    Greedy selection of approximately independent tokens.

    Algorithm:
    1. Start with empty set S
    2. Iteratively add token with minimum total TV to already-selected tokens
    3. Optionally stop early if total pairwise TV sum exceeds stop_threshold

    Args:
        tv_matrix: N×N pairwise TV distances
        k: Maximum tokens to select
        stop_threshold: Stop if total pairwise TV sum exceeds this. Use -1 for no early stopping.
        first_idx: If provided, use this as the first selected token. Otherwise, pick
                   the token with lowest average TV to all others.

    Returns:
        List of indices into the original mask_positions
    """
    N = tv_matrix.shape[0]
    if N == 0:
        return []
    if N == 1:
        return [0]
    
    selected = []
    available = set(range(N))

    # First token: use provided index or pick the one with lowest average TV to all others
    if first_idx is None:
        avg_tv = tv_matrix.mean(dim=1)
        first_idx = avg_tv.argmin().item()
    selected.append(first_idx)
    available.remove(first_idx)

    # Early stopping if stop_threshold is set (>= 0)
    use_threshold = stop_threshold >= 0
    if use_threshold:
        k = N

    selected_sum_tv = 0.0

    # Greedily add tokens
    while len(selected) < k and available:
        best_idx = None
        best_sum_tv = float('inf')
        selected_t = torch.tensor(selected, device=tv_matrix.device)

        for candidate in available:
            candidate_sum_tv = tv_matrix[candidate, selected_t].sum().item()
            if candidate_sum_tv < best_sum_tv:
                best_sum_tv = candidate_sum_tv
                best_idx = candidate
        if use_threshold and ((selected_sum_tv + best_sum_tv) > stop_threshold):
            break

        selected.append(best_idx)
        available.remove(best_idx)
        selected_sum_tv += best_sum_tv

    return selected


def greedy_top1_independent_subset(
    tv_matrix: torch.Tensor, # [N, N]
    k: int,
    stop_threshold: float,
    top1: torch.Tensor, # [N]
) -> List[int]:
    N = tv_matrix.shape[0]
    if N == 0:
        return []
    if N == 1:
        return [0]
    
    selected = []
    available = set(range(N))
    top1 = top1.clone()  # going to modify in place

    # First token: token with maximum top1 probability
    top1_idx = top1.argmax().item()
    selected.append(top1_idx)
    available.remove(top1_idx)
    top1[top1_idx] = 0.0

    k = N

    selected_sum_tv = 0.0

    # Greedily add tokens
    while len(selected) < k and available:
        # find the token with maximum top1 probability among the available tokens
        selected_t = torch.tensor(selected, device=tv_matrix.device)
        top1_idx = top1.argmax().item()
        candidate_sum_tv = tv_matrix[top1_idx, selected_t].sum().item()
        if (selected_sum_tv + candidate_sum_tv) > stop_threshold:
            break
        selected.append(top1_idx)
        available.remove(top1_idx)
        selected_sum_tv += candidate_sum_tv
        top1[top1_idx] = 0.0

    return selected

def greedy_top1_threshold_independent_subset(
    tv_matrix: torch.Tensor,  # [M, M]
    stop_threshold: float,
    top1: torch.Tensor,  # [M]
    top1_threshold: float,
) -> List[int]:
    M = tv_matrix.shape[0]
    if M == 0:
        return []
    if M == 1:
        return [0]

    selected = []
    available = set(range(M))

    # First selected token is the first masked token in the sequence
    FIRST_MASKED_TOKEN_IDX = 0
    selected.append(FIRST_MASKED_TOKEN_IDX)
    available.remove(FIRST_MASKED_TOKEN_IDX)

    selected_sum_tv = 0.0

    # Greedily add tokens
    while available:
        selected_t = torch.tensor(selected, device=tv_matrix.device)

        # Find candidates with top1 > top1_threshold
        candidates = [idx for idx in available if top1[idx].item() > top1_threshold]
        if not candidates:
            break

        # Among candidates, select the one with best (lowest) sum TV
        best_idx = None
        best_sum_tv = float('inf')
        for candidate in candidates:
            candidate_sum_tv = tv_matrix[candidate, selected_t].sum().item()
            if candidate_sum_tv < best_sum_tv:
                best_sum_tv = candidate_sum_tv
                best_idx = candidate

        if (selected_sum_tv + best_sum_tv) > stop_threshold:
            break

        selected.append(best_idx)
        available.remove(best_idx)
        selected_sum_tv += best_sum_tv

    return selected


def greedy_top1_threshold_independent_subset_optimized(
    tv_matrix: torch.Tensor,  # [M, M]
    stop_threshold: float,
    top1: torch.Tensor,  # [M]
    top1_threshold: float,
) -> List[int]:
    """
    Optimized greedy selection. Runs on CPU for small tensor efficiency.
    """
    M = tv_matrix.shape[0]
    if M == 0:
        return []
    if M == 1:
        return [0]

    tv_matrix = tv_matrix.cpu()
    top1 = top1.cpu()

    # Available candidates: top1 > threshold AND not yet selected
    is_available = top1 > top1_threshold
    is_available[0] = False  # First token always selected
    num_available = is_available.sum().item()

    selected = [0]
    # tv_sum[i] = sum of TV from token i to all selected tokens
    tv_sum = tv_matrix[:, 0].clone()
    selected_sum_tv = 0.0

    inf_tensor = torch.full((M,), float('inf'))

    while num_available > 0:
        # Find available candidate with minimum TV sum to selected set
        scores = torch.where(is_available, tv_sum, inf_tensor)
        best_idx = scores.argmin().item()
        best_sum_tv = scores[best_idx].item()

        if (selected_sum_tv + best_sum_tv) > stop_threshold:
            break

        is_available[best_idx] = False
        num_available -= 1
        selected.append(best_idx)
        selected_sum_tv += best_sum_tv
        tv_sum += tv_matrix[:, best_idx]

    return selected


def select_subset(
    tv_matrix: torch.Tensor,
    algorithm: str,
    stop_threshold: float,
    logits: torch.Tensor,
    top1_threshold: Optional[float] = None,
) -> List[int]:
    """
    Select subset of tokens to unmask.
    
    Args:
        tv_matrix: N×N pairwise TV distances
        algorithm: Selection algorithm ("greedy", "greedy_entropy_first")
        stop_threshold: Stop if avg TV exceeds this. Use -1 for no early stopping.
        logits: N×V logits (required for "greedy_entropy_first")
        
    Returns:
        List of indices into the original mask_positions
    """
    probs = F.softmax(logits, dim=-1)

    assert algorithm == "greedy_top1_threshold"

    if algorithm == "greedy":
        return greedy_independent_subset(tv_matrix, k, stop_threshold)
    elif algorithm == "greedy_top1":
        top1 = probs.max(dim=-1).values  # [N]
        return greedy_top1_independent_subset(tv_matrix, k, stop_threshold, top1=top1)
    elif algorithm == "greedy_top1_threshold":
        assert top1_threshold is not None
        top1 = probs.max(dim=-1).values  # [N]
        return greedy_top1_threshold_independent_subset_optimized(tv_matrix, stop_threshold, top1=top1, top1_threshold=top1_threshold)
    elif algorithm == "greedy_entropy_first":
        if logits is None:
            raise ValueError("logits required for greedy_entropy_first algorithm")
        # Compute first token by lowest entropy
        probs = F.softmax(logits, dim=-1)
        eps = 1e-10
        entropy = -(probs * torch.log(probs + eps)).sum(dim=-1)
        first_idx = entropy.argmin().item()
        return greedy_independent_subset(tv_matrix, k, stop_threshold, first_idx=first_idx)
    else:
        raise ValueError(f"Unknown subset selection algorithm: {algorithm}")