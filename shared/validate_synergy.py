"""
Empirical validation for the bounded synergy (sub-additivity) assumption.

For each sample, we:
  1) Mask a subset of response tokens (as in generate_tv_dataset.py)
  2) Choose a random subset S of masked positions (size 1-6)
  3) Compute:
     - Pairwise TVs: TV(P_i | all masked, P_i | reveal j) for each j in S
     - Joint TV:    TV(P_i | all masked, P_i | reveal all of S)
  4) Compare LHS (joint TV) to RHS (sum of pairwise TVs) for targets i ∉ S

Outputs a parquet with per-sample arrays for LHS/RHS so different plots/tables
can be generated later.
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
import torch.nn.functional as F
from tqdm import tqdm

from .generate_tv_dataset import (
    q_sample,
    generate_llada_block_samples,
    load_and_tokenize_data,
)
from .model_utils import (
    get_model_type,
    forward_model,
    align_logits,
    get_attention_mask_for_tv,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Validate bounded synergy assumption")
    parser.add_argument("--model", type=str, default="Dream-org/Dream-v0-Instruct-7B",
                        help="Model to use for TV computation")
    parser.add_argument("--data-file", type=str, required=True,
                        help="Input parquet file (Tulu-3 SFT format)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for cached validation data")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Number of samples to process (default: all)")
    parser.add_argument("--samples-per-response", type=int, default=5,
                        help="Number of random masks per response (Dream only)")
    parser.add_argument("--max-length", type=int, default=512,
                        help="Maximum sequence length")
    parser.add_argument("--max-masks", type=int, default=256,
                        help="Maximum mask positions per sample")
    parser.add_argument("--tv-batch-size", type=int, default=256,
                        help="Batch size for forward passes (controls memory usage)")
    parser.add_argument("--save-every", type=int, default=10000,
                        help="Save checkpoint every N samples")
    parser.add_argument("--block-size", type=int, default=32,
                        help="Block size for LLaDA block-wise sampling (ignored for Dream)")
    parser.add_argument("--s-min", type=int, default=1,
                        help="Minimum size of S")
    parser.add_argument("--s-max", type=int, default=6,
                        help="Maximum size of S")
    parser.add_argument("--max-targets", type=int, default=-1,
                        help="Max target positions per sample (-1 = all)")
    parser.add_argument("--temperature", type=float, default=0.1,
                        help="Softmax temperature for probability computation")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed")
    return parser.parse_args()


def _set_sample_seed(base_seed: int, sample_idx: int):
    seed = base_seed + sample_idx
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_probs(
    model,
    x: torch.Tensor,
    mask_positions: torch.Tensor,
    temperature: float,
    attention_mask,
) -> torch.Tensor:
    """Return probabilities over vocab at masked positions: [B, N, V]."""
    with torch.no_grad():
        logits = forward_model(model, x, attention_mask).logits
        logits = align_logits(model, logits)
    logits_masked = logits[:, mask_positions, :]
    if temperature > 0:
        logits_masked = logits_masked / temperature
    return F.softmax(logits_masked, dim=-1)


def worker_process(
    gpu_id: int,
    model_name: str,
    task_queue: Queue,
    result_queue: Queue,
    max_masks: int,
    tv_batch_size: int,
    block_size: int,
    s_min: int,
    s_max: int,
    max_targets: int,
    temperature: float,
    base_seed: int,
):
    """Worker process that runs on a specific GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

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

    model_type = get_model_type(model)
    print(f"[Worker {gpu_id}] Model loaded (type: {model_type})")

    while True:
        task = task_queue.get()

        if task is None:
            break

        sample_idx, response_id, sample = task

        try:
            _set_sample_seed(base_seed, sample_idx)

            input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(device)
            loss_mask = torch.tensor(sample["loss_mask"]).unsqueeze(0).to(device)

            block_info = sample.get("block_info")
            if block_info is not None:
                mask_positions = torch.tensor(block_info["mask_positions"], device=device)
                if len(mask_positions) < 2:
                    result_queue.put((sample_idx, None))
                    continue
                masked_input_ids = input_ids.clone()
                masked_input_ids[0, mask_positions] = mask_token_id
            else:
                assert model_type == "dream", f"Expected dream model, got {model_type}"
                for _ in range(100):
                    masked_input_ids, _t, t_mask = q_sample(
                        input_ids,
                        maskable_mask=loss_mask,
                        mask_token_id=mask_token_id,
                        min=0.0,
                        max=1.0,
                    )
                    mask_positions = torch.where(t_mask[0])[0]
                    if len(mask_positions) >= 2:
                        break
                if len(mask_positions) < 2:
                    result_queue.put((sample_idx, None))
                    continue

            if len(mask_positions) > max_masks:
                perm = torch.randperm(len(mask_positions))[:max_masks]
                mask_positions = mask_positions[perm].sort().values
                masked_input_ids = input_ids.clone()
                masked_input_ids[0, mask_positions] = mask_token_id

            num_masks = len(mask_positions)
            if num_masks < 2:
                result_queue.put((sample_idx, None))
                continue

            # Choose S size and indices (ensure at least one target remains)
            max_s_allowed = min(s_max, num_masks - 1)
            if max_s_allowed < s_min:
                result_queue.put((sample_idx, None))
                continue
            s_size = random.randint(s_min, max_s_allowed)
            s_indices_in_mask = torch.randperm(num_masks, device=device)[:s_size]
            s_indices_in_mask = s_indices_in_mask.sort().values

            attention_mask = get_attention_mask_for_tv(model, masked_input_ids)

            # Base probabilities (all masked)
            base_probs = _compute_probs(
                model, masked_input_ids, mask_positions, temperature, attention_mask
            )[0]  # [N, V]

            # Sample tokens once from base probs
            sampled_tokens = torch.multinomial(base_probs, num_samples=1).squeeze(-1)  # [N]

            # Reveal each j in S (batched)
            s_size = len(s_indices_in_mask)
            x_batch = masked_input_ids.expand(s_size, -1).clone()
            row_idx = torch.arange(s_size, device=device)
            x_batch[row_idx, mask_positions[s_indices_in_mask]] = sampled_tokens[s_indices_in_mask]

            revealed_chunks = []
            for batch_start in range(0, s_size, tv_batch_size):
                batch_end = min(batch_start + tv_batch_size, s_size)
                x_sub = x_batch[batch_start:batch_end]
                revealed_chunks.append(
                    _compute_probs(
                        model, x_sub, mask_positions, temperature, attention_mask
                    )
                )
            revealed_probs = torch.cat(revealed_chunks, dim=0)  # [S, N, V]

            # TV for each reveal j in S: [S, N]
            tv_pairwise = 0.5 * torch.abs(
                base_probs.unsqueeze(0) - revealed_probs
            ).sum(dim=-1)
            rhs_tv = tv_pairwise.sum(dim=0)  # [N]

            # Reveal all of S
            x_all = masked_input_ids.clone()
            x_all[0, mask_positions[s_indices_in_mask]] = sampled_tokens[s_indices_in_mask]
            probs_all = _compute_probs(
                model, x_all, mask_positions, temperature, attention_mask
            )[0]  # [N, V]
            lhs_tv = 0.5 * torch.abs(base_probs - probs_all).sum(dim=-1)  # [N]

            # Targets: masked positions not in S
            target_mask = torch.ones(num_masks, dtype=torch.bool, device=device)
            target_mask[s_indices_in_mask] = False
            target_indices = torch.where(target_mask)[0]

            if max_targets is not None and max_targets > 0 and len(target_indices) > max_targets:
                perm = torch.randperm(len(target_indices), device=device)[:max_targets]
                target_indices = target_indices[perm].sort().values

            if len(target_indices) == 0:
                result_queue.put((sample_idx, None))
                continue

            result = {
                "response_id": response_id,
                "mask_indices": mask_positions.cpu().tolist(),
                "num_masks": num_masks,
                "s_indices_in_mask": s_indices_in_mask.cpu().tolist(),
                "s_indices": mask_positions[s_indices_in_mask].cpu().tolist(),
                "s_size": s_size,
                "target_indices": mask_positions[target_indices].cpu().tolist(),
                "lhs_tv": lhs_tv[target_indices].cpu().tolist(),
                "rhs_tv": rhs_tv[target_indices].cpu().tolist(),
            }
            if block_info is not None:
                result["block_idx"] = block_info["block_idx"]

            result_queue.put((sample_idx, result))

        except Exception as e:
            print(f"[Worker {gpu_id}] Error processing sample {sample_idx}: {e}")
            result_queue.put((sample_idx, None))

    print(f"[Worker {gpu_id}] Shutting down")


def save_checkpoint(
    samples: List[Dict[str, Any]],
    results: Dict[int, Dict[str, Any]],
    output_path: str,
):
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
            "num_masks": result["num_masks"],
            "s_indices_in_mask": result["s_indices_in_mask"],
            "s_indices": result["s_indices"],
            "s_size": result["s_size"],
            "target_indices": result["target_indices"],
            "lhs_tv": result["lhs_tv"],
            "rhs_tv": result["rhs_tv"],
        }
        if "block_idx" in result:
            record["block_idx"] = result["block_idx"]
        records.append(record)

    df = pd.DataFrame(records)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(records)} samples to {output_path}")


def main():
    args = parse_args()

    mp.set_start_method("spawn", force=True)

    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPUs available")
    print(f"Found {num_gpus} GPU(s)")

    os.makedirs(args.output_dir, exist_ok=True)

    model_name_lower = args.model.lower()
    is_llada = "llada" in model_name_lower
    model_type = "llada" if is_llada else "dream"
    print(f"Model type: {model_type}")

    random.seed(args.seed)

    samples = load_and_tokenize_data(
        args.data_file,
        args.model,
        args.max_length,
        args.num_samples,
    )

    task_queue = Queue()
    result_queue = Queue()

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
                args.s_min,
                args.s_max,
                args.max_targets,
                args.temperature,
                args.seed,
            ),
        )
        p.start()
        workers.append(p)

    task_idx = 0
    if is_llada:
        print(f"Using block-wise sampling (block_size={args.block_size})")
        for response_id, sample in enumerate(samples):
            loss_mask = sample["loss_mask"]
            prompt_len = next((i for i, v in enumerate(loss_mask) if v), len(loss_mask))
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
        total_tasks = len(samples) * args.samples_per_response
        for response_id, sample in enumerate(samples):
            for _ in range(args.samples_per_response):
                task_queue.put((task_idx, response_id, sample))
                task_idx += 1

    for _ in range(num_gpus):
        task_queue.put(None)

    results = {}
    pbar = tqdm(total=total_tasks, desc="Computing synergy validation")
    checkpoint_counter = 0
    while len(results) < total_tasks:
        sample_idx, result = result_queue.get()
        results[sample_idx] = result
        pbar.update(1)

        if len(results) % args.save_every == 0:
            checkpoint_counter += 1
            checkpoint_path = os.path.join(
                args.output_dir,
                f"synergy_validation_checkpoint_{checkpoint_counter}.parquet",
            )
            save_checkpoint(samples, results, checkpoint_path)

    pbar.close()

    for p in workers:
        p.join()

    output_path = os.path.join(args.output_dir, "synergy_validation.parquet")
    save_checkpoint(samples, results, output_path)

    valid_count = sum(1 for r in results.values() if r is not None)
    metadata = {
        "model": args.model,
        "data_file": args.data_file,
        "num_responses": len(samples),
        "samples_per_response": args.samples_per_response,
        "num_samples": valid_count,
        "max_length": args.max_length,
        "max_masks": args.max_masks,
        "s_min": args.s_min,
        "s_max": args.s_max,
        "max_targets": args.max_targets,
        "temperature": args.temperature,
        "num_gpus": num_gpus,
        "seed": args.seed,
    }
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done! Generated {valid_count} validation samples")


if __name__ == "__main__":
    main()
