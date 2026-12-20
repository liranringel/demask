"""
Generate TV dataset for training the dependency predictor using multiprocessing.

Uses one worker process per GPU, with centralized progress tracking and checkpointing
from the main process. Automatically detects available GPUs.

Usage:
    python -m shared.generate_tv_dataset \
        --model Dream-org/Dream-v0-Instruct-7B \
        --data-file /path/to/train.parquet \
        --output-dir /path/to/tv_cache \
        --num-samples 100000

The cached dataset contains:
- input_ids: Original tokenized input
- attention_mask: Attention mask
- loss_mask: Which tokens can be masked (response only)
- mask_indices: Which positions were masked for this sample
- tv_matrix: N×N TV matrix for the masked positions
"""

import argparse
import json
import multiprocessing as mp
import os
import random
from multiprocessing import Process, Queue
from typing import Any, Dict, List

import pandas as pd
import torch
from tqdm import tqdm

from .model_utils import get_model_type

# Number of TV samples to generate per response (with different random masks)
N_SAMPLES_PER_RESPONSE = 5


def parse_args():
    parser = argparse.ArgumentParser(description="Generate TV dataset with multiprocessing")
    parser.add_argument("--model", type=str, default="Dream-org/Dream-v0-Instruct-7B",
                        help="Dream model to use for TV computation")
    parser.add_argument("--data-file", type=str, required=True,
                        help="Input parquet file (Tulu3 format)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for cached TV data")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Number of samples to process (default: all)")
    parser.add_argument("--max-length", type=int, default=512,
                        help="Maximum sequence length")
    parser.add_argument("--max-masks", type=int, default=256,
                        help="Maximum mask positions per sample")
    parser.add_argument("--tv-batch-size", type=int, default=256,
                        help="Batch size for TV computation")
    parser.add_argument("--save-every", type=int, default=10000,
                        help="Save checkpoint every N samples")
    parser.add_argument("--block-size", type=int, default=32,
                        help="Block size for LLaDA block-wise sampling (ignored for Dream)")
    return parser.parse_args()


def q_sample(
    input_ids,
    maskable_mask,
    mask_token_id,
    min=0.0,
    max=1.0,
    eos_token_id=None,
    t=None,
    t_mask=None,
):
    import torch
    import torch.nn.functional as F
    
    x_0 = input_ids

    if t_mask is None:
        if t is None:
            t = torch.rand((x_0.shape[0],), dtype=torch.float, device=input_ids.device)
            t = min + (max - min) * t
        u = torch.rand_like(x_0, dtype=torch.float)  # t/T prob to mask
        t_mask = (u < t[:, None]) & maskable_mask

    x_t = x_0.masked_fill(t_mask, mask_token_id)

    if eos_token_id is not None:
        # get the last non-eos token index
        last_non_eos_token_idx = ((input_ids != eos_token_id) | (~maskable_mask)).sum(
            dim=-1
        ) - 1
        seq_len = x_0.shape[1]

        for i in range(x_0.shape[0]):
            if last_non_eos_token_idx[i] < seq_len - 1:  # with eos tokens
                t_mask_at_eos = t_mask[
                    i, last_non_eos_token_idx[i] + 1
                ]  # use arbitrary eos token
                # t_mask[i, last_non_eos_token_idx[i] + 2:] = False  # only learn the first eos token
                if t_mask_at_eos:
                    x_t[i, last_non_eos_token_idx[i] + 1 :] = mask_token_id
                    t_mask[i, last_non_eos_token_idx[i] + 1 :] = True
                else:
                    x_t[i, last_non_eos_token_idx[i] + 1 :] = eos_token_id
                    t_mask[i, last_non_eos_token_idx[i] + 1 :] = False

    return x_t, t, t_mask  #  True means it's "MASK" token and should have loss


def generate_llada_block_samples(
    response_tokens: torch.Tensor,
    prompt_len: int,
    block_size: int = 32,
    mask_ratio_range: tuple = (0.0, 1.0),
):
    """
    Generate training samples for LLaDA using block-wise sampling.

    During LLaDA inference, tokens are generated block by block.
    Each block sees previous blocks as fully revealed.

    Args:
        response_tokens: Full response token tensor [L]
        prompt_len: Length of prompt (not masked)
        block_size: Size of each block (default 32)
        mask_ratio_range: Range for random masking within block (matches Dream's 0-1)

    Returns:
        List of dicts with:
            - block_start: Start position of current block
            - block_end: End position of current block
            - mask_positions: Positions within block that are masked (relative to full seq)
            - mask_ratio: Actual mask ratio used
    """
    response_len = len(response_tokens) - prompt_len
    if response_len <= 0:
        return []

    samples = []
    num_blocks = (response_len + block_size - 1) // block_size

    for block_idx in range(num_blocks):
        block_start = prompt_len + block_idx * block_size
        block_end = min(prompt_len + (block_idx + 1) * block_size, len(response_tokens))
        block_len = block_end - block_start

        if block_len < 2:  # Need at least 2 tokens for pairwise TV
            continue

        # Random masking within block (same as Dream: Uniform(0, 1))
        # Retry if we get fewer than 2 masks
        for _ in range(100):
            mask_ratio = random.uniform(*mask_ratio_range)
            num_masks = int(block_len * mask_ratio)
            if num_masks >= 2:
                break

        if num_masks < 2:
            continue  # Skip this block if can't get enough masks

        num_masks = min(num_masks, block_len)

        # Sample positions within block
        block_positions = list(range(block_len))
        mask_positions_in_block = sorted(random.sample(block_positions, num_masks))

        # Convert to absolute positions
        mask_positions = [block_start + p for p in mask_positions_in_block]

        samples.append({
            'block_idx': block_idx,
            'block_start': block_start,
            'block_end': block_end,
            'mask_positions': mask_positions,
            'mask_ratio': mask_ratio,
        })

    return samples


def worker_process(
    gpu_id: int,
    model_name: str,
    task_queue: Queue,
    result_queue: Queue,
    max_masks: int,
    tv_batch_size: int,
    block_size: int = 32,
):
    """Worker process that runs on a specific GPU."""
    # Set GPU before importing CUDA-dependent modules
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    from .explicit_tv import compute_tv_matrix

    device = "cuda"

    # Load model
    print(f"[Worker {gpu_id}] Loading model...")
    model_name_lower = model_name.lower()
    is_llada2 = "llada2" in model_name_lower
    is_llada1 = "llada" in model_name_lower and not is_llada2
    model_cls = AutoModelForCausalLM if is_llada2 else AutoModel
    model = model_cls.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(model.config, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(tokenizer, "eos_token_id", None)
    if mask_token_id is None:
        raise ValueError("mask_token_id not found in tokenizer or model config.")

    # Detect model type
    model_type = get_model_type(model)
    print(f"[Worker {gpu_id}] Model loaded (type: {model_type})")

    # Process tasks from queue
    while True:
        task = task_queue.get()

        if task is None:  # Poison pill - shutdown signal
            break

        sample_idx, response_id, sample = task

        try:
            # Convert lists back to tensors
            input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(device)
            loss_mask = torch.tensor(sample["loss_mask"]).unsqueeze(0).to(device)

            block_info = sample.get("block_info")
            if block_info is not None:
                # LLaDA: Use block-wise sampling from pre-computed block info
                mask_positions = torch.tensor(block_info["mask_positions"], device=device)
                if len(mask_positions) < 2:
                    result_queue.put((sample_idx, None))
                    continue

                # Create masked input: only mask within current block
                masked_input_ids = input_ids.clone()
                masked_input_ids[0, mask_positions] = mask_token_id
            else:
                # Dream: Apply random masking with Uniform(0.0, 1.0)
                assert model_type == "dream", f"Expected dream model for non-block samples, got {model_type}"
                for _ in range(100):  # max retries
                    masked_input_ids, t, t_mask = q_sample(
                        input_ids,
                        maskable_mask=loss_mask,
                        mask_token_id=mask_token_id,
                        min=0.0,
                        max=1.0,
                    )
                    mask_positions = torch.where(t_mask[0])[0]
                    assert len(mask_positions.shape) == 1
                    if len(mask_positions) >= 2:
                        break

                if len(mask_positions) < 2:
                    result_queue.put((sample_idx, None))
                    continue

            # Limit mask positions for memory efficiency
            if len(mask_positions) > max_masks:
                perm = torch.randperm(len(mask_positions))[:max_masks]
                mask_positions = mask_positions[perm].sort().values

                masked_input_ids = input_ids.clone()
                masked_input_ids[0, mask_positions] = mask_token_id

            # Compute TV matrix
            with torch.no_grad():
                tv_matrix = compute_tv_matrix(
                    model=model,
                    x=masked_input_ids,
                    mask_positions=mask_positions,
                    temperature=0.1,
                    batch_size=tv_batch_size,
                )

            result = {
                "response_id": response_id,
                "mask_indices": mask_positions.cpu().numpy().tolist(),
                "tv_matrix": tv_matrix.cpu().numpy().flatten().tolist(),
                "num_masks": len(mask_positions),
            }
            if block_info is not None:
                result["block_idx"] = block_info["block_idx"]

            result_queue.put((sample_idx, result))

        except Exception as e:
            print(f"[Worker {gpu_id}] Error processing sample {sample_idx}: {e}")
            result_queue.put((sample_idx, None))

    print(f"[Worker {gpu_id}] Shutting down")


def _tokenize_single(args):
    """Tokenize a single sample (for parallel processing)."""
    row, model_name, max_length = args
    from transformers import AutoTokenizer

    # Each worker loads its own tokenizer (cached after first call)
    if not hasattr(_tokenize_single, "_tokenizer"):
        _tokenize_single._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = _tokenize_single._tokenizer

    prompt = row.get("prompt", row.get("input", ""))
    response = row.get("response", row.get("output", ""))

    # Handle multi-turn format
    if not isinstance(prompt, str):
        prompt_chat = list(prompt)
    else:
        prompt_chat = [{"role": "user", "content": prompt}]

    prompt_str = tokenizer.apply_chat_template(
        prompt_chat, add_generation_prompt=True, tokenize=False
    )
    response_str = response + tokenizer.eos_token

    # Tokenize
    prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    response_ids = tokenizer(response_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    input_ids = torch.cat([prompt_ids, response_ids])

    # Skip samples that exceed max_length
    if len(input_ids) > max_length:
        return None

    prompt_len = len(prompt_ids)

    # Loss mask: 1 for response tokens (can be masked)
    loss_mask = torch.zeros(len(input_ids), dtype=torch.bool)
    loss_mask[prompt_len:] = True

    # Attention mask
    attention_mask = torch.ones(len(input_ids), dtype=torch.bool)

    return {
        "input_ids": input_ids.tolist(),
        "attention_mask": attention_mask.tolist(),
        "loss_mask": loss_mask.tolist(),
    }


def load_and_tokenize_data(
    data_file: str,
    model_name: str,
    max_length: int,
    num_samples: int | None,
    num_workers: int = 32,
) -> List[Dict[str, Any]]:
    """Load and tokenize the training data with parallel processing."""
    from multiprocessing import Pool

    print(f"Loading data from: {data_file}")

    df = pd.read_parquet(data_file)
    if num_samples is not None:
        df = df.sample(n=num_samples, random_state=42)

    total_count = len(df)
    rows = [row.to_dict() for _, row in df.iterrows()]

    # Parallel tokenization
    print(f"Tokenizing with {num_workers} workers...")
    args = [(row, model_name, max_length) for row in rows]

    with Pool(num_workers) as pool:
        results = list(tqdm(pool.imap(_tokenize_single, args, chunksize=100), total=total_count, desc="Tokenizing"))

    # Filter out None (samples that exceeded max_length)
    samples = [s for s in results if s is not None]

    pct = 100 * len(samples) / total_count
    print(f"Kept {len(samples)}/{total_count} samples ({pct:.1f}%) with length <= {max_length}")
    return samples


def save_checkpoint(
    samples: List[Dict[str, Any]],
    results: Dict[int, Dict[str, Any]],
    output_path: str,
):
    """Save cached TV data to parquet (called only from main process)."""
    records = []
    for task_idx, result in results.items():
        if result is None:
            continue

        response_id = result["response_id"]
        sample = samples[response_id]
        record = {
            "sample_idx": task_idx,
            "response_id": response_id,
            "input_ids": sample["input_ids"],
            "attention_mask": sample["attention_mask"],
            "loss_mask": sample["loss_mask"],
            "mask_indices": result["mask_indices"],
            "tv_matrix": result["tv_matrix"],
            "num_masks": result["num_masks"],
        }
        records.append(record)

    df = pd.DataFrame(records)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(records)} samples to {output_path}")


def main():
    args = parse_args()

    # Use spawn method for CUDA compatibility
    mp.set_start_method("spawn", force=True)

    # Detect available GPUs
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs available")
    print(f"Found {num_gpus} GPU(s)")

    os.makedirs(args.output_dir, exist_ok=True)

    # Detect model type from model name
    model_name_lower = args.model.lower()
    is_llada = "llada" in model_name_lower
    model_type = "llada" if is_llada else "dream"
    print(f"Model type: {model_type}")

    # Load and tokenize data in main process
    samples = load_and_tokenize_data(
        args.data_file,
        args.model,
        args.max_length,
        args.num_samples,
    )

    # Create multiprocessing queues
    task_queue = Queue()
    result_queue = Queue()

    # Start worker processes (one per GPU)
    workers = []
    for gpu_id in range(num_gpus):
        p = Process(
            target=worker_process,
            args=(
                gpu_id,
                args.model,
                task_queue,
                result_queue,
                args.max_masks,
                args.tv_batch_size,
                args.block_size,
            ),
        )
        p.start()
        workers.append(p)

    # Enqueue all tasks
    task_idx = 0
    if is_llada:
        # LLaDA: Generate block-wise samples
        print(f"Using block-wise sampling (block_size={args.block_size})")
        for response_id, sample in enumerate(samples):
            # Get prompt length from loss_mask (first True position)
            loss_mask = sample["loss_mask"]
            prompt_len = next((i for i, v in enumerate(loss_mask) if v), len(loss_mask))

            # Generate block samples
            input_ids_tensor = torch.tensor(sample["input_ids"])
            block_samples = generate_llada_block_samples(
                input_ids_tensor,
                prompt_len,
                block_size=args.block_size,
            )

            for block_info in block_samples:
                task_sample = sample.copy()
                task_sample["block_info"] = block_info
                task_queue.put((task_idx, response_id, task_sample))
                task_idx += 1

        total_tasks = task_idx
        print(f"Generated {total_tasks} block-wise tasks from {len(samples)} responses")
    else:
        # Dream: N_SAMPLES_PER_RESPONSE per response
        total_tasks = len(samples) * N_SAMPLES_PER_RESPONSE
        for response_id, sample in enumerate(samples):
            for _ in range(N_SAMPLES_PER_RESPONSE):
                task_queue.put((task_idx, response_id, sample))
                task_idx += 1

    # Add poison pills to signal workers to shut down
    for _ in range(num_gpus):
        task_queue.put(None)

    # Collect results with progress bar (main process only)
    results = {}
    pbar = tqdm(total=total_tasks, desc="Computing TV matrices")

    checkpoint_counter = 0
    while len(results) < total_tasks:
        sample_idx, result = result_queue.get()
        results[sample_idx] = result
        pbar.update(1)

        # Save checkpoint periodically (main process only)
        if len(results) % args.save_every == 0:
            checkpoint_counter += 1
            checkpoint_path = os.path.join(
                args.output_dir,
                f"tv_cache_checkpoint_{checkpoint_counter}.parquet"
            )
            save_checkpoint(samples, results, checkpoint_path)

    pbar.close()

    # Wait for all workers to finish
    for p in workers:
        p.join()

    # Final save (main process only)
    output_path = os.path.join(args.output_dir, "tv_cache.parquet")
    save_checkpoint(samples, results, output_path)

    # Save metadata
    valid_count = sum(1 for r in results.values() if r is not None)
    metadata = {
        "model": args.model,
        "data_file": args.data_file,
        "num_responses": len(samples),
        "samples_per_response": N_SAMPLES_PER_RESPONSE,
        "num_samples": valid_count,
        "max_length": args.max_length,
        "max_masks": args.max_masks,
        "num_gpus": num_gpus,
    }
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done! Generated {valid_count} TV samples")


if __name__ == "__main__":
    main()
