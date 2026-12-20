"""
Train the dependency predictor on cached TV data.

Uses DDP for distributed training. Trains only the predictor layer while keeping Dream frozen.
Uses float32 for predictor training for numerical stability.

Usage:
    torchrun --standalone --nnodes=1 --nproc_per_node=8 \
        -m shared.train_dependency_predictor \
        data.train_files=$HOME/data/tv_cache/tv_cache.parquet \
        model.partial_pretrain=Dream-org/Dream-v0-Instruct-7B \
        optim.lr=3e-6 \
        trainer.total_epochs=5
"""

import glob
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import hydra
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm
from transformers import AutoModel, AutoConfig, AutoTokenizer

from .model_utils import build_block_attention_mask, get_model_type
from verl.utils.distributed import initialize_global_process_group
from verl.utils.fs import copy_local_path_from_hdfs
from verl.utils.torch_functional import get_cosine_schedule_with_warmup

from .dependency_predictor import DependencyPredictor


class TVDataset(Dataset):
    """Dataset for training the dependency predictor with bucket support."""

    BUCKET_BOUNDARIES = [8, 16, 32, 64, 96, 128, 192, 256]

    def __init__(self, parquet_files: List[str], max_masks: int = 256):
        if isinstance(parquet_files, str):
            parquet_files = [parquet_files]

        # Expand glob patterns
        expanded = []
        for p in parquet_files:
            p = os.path.expanduser(p)
            if glob.has_magic(p):
                expanded.extend(sorted(glob.glob(p)))
            else:
                expanded.append(p)

        # Load data
        dfs = [pd.read_parquet(copy_local_path_from_hdfs(f, verbose=True)) for f in expanded]
        self.df = pd.concat(dfs, ignore_index=True)

        # Filter samples: need at least 2 masks for pairwise dependency
        n_before = len(self.df)
        self.df = self.df[(self.df["num_masks"] >= 2) & (self.df["num_masks"] <= max_masks)].reset_index(drop=True)
        print(f"Loaded {n_before} samples, kept {len(self.df)} with 2 <= num_masks <= {max_masks}")

        self._assign_buckets()

    def _assign_buckets(self):
        """Assign each sample to a bucket based on num_masks."""
        self.buckets = defaultdict(list)
        for idx in range(len(self.df)):
            n = self.df.iloc[idx]["num_masks"]
            bucket = next((b for b in self.BUCKET_BOUNDARIES if n <= b), self.BUCKET_BOUNDARIES[-1])
            self.buckets[bucket].append(idx)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        num_masks = row["num_masks"]
        return {
            "input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.bool),
            "mask_indices": torch.tensor(row["mask_indices"], dtype=torch.long),
            "tv_matrix": torch.tensor(row["tv_matrix"], dtype=torch.float32).reshape(num_masks, num_masks),
            "num_masks": num_masks,
        }


class PaddingCollator:
    """Collate function that pads variable-size TV matrices to max N in batch."""

    def __init__(self, mask_token_id: int = 126336):
        self.mask_token_id = mask_token_id

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_n = max(item["num_masks"] for item in batch)
        max_seq = max(len(item["input_ids"]) for item in batch)

        input_ids = torch.zeros(batch_size, max_seq, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_seq, dtype=torch.bool)
        mask_indices = torch.full((batch_size, max_n), -1, dtype=torch.long)
        tv_matrices = torch.zeros(batch_size, max_n, max_n, dtype=torch.float32)
        valid_mask = torch.zeros(batch_size, max_n, max_n, dtype=torch.bool)
        num_masks = torch.zeros(batch_size, dtype=torch.long)

        for i, item in enumerate(batch):
            n = item["num_masks"]
            seq_len = len(item["input_ids"])

            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            mask_indices[i, :n] = item["mask_indices"]
            tv_matrices[i, :n, :n] = item["tv_matrix"]
            num_masks[i] = n

            # Valid mask: True for real (non-padded, non-diagonal) positions
            valid_mask[i, :n, :n] = True
            for j in range(n):
                valid_mask[i, j, j] = False

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_indices": mask_indices,
            "tv_matrix": tv_matrices,
            "valid_mask": valid_mask,
            "num_masks": num_masks,
        }


class BucketBatchSampler(Sampler):
    """Sampler that groups samples by bucket for efficient padding."""

    def __init__(
        self,
        dataset: TVDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        all_batches = []
        for bucket_size, indices in self.dataset.buckets.items():
            indices = list(indices)
            if self.shuffle:
                perm = torch.randperm(len(indices), generator=g).tolist()
                indices = [indices[i] for i in perm]

            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    all_batches.append(batch)

        if self.shuffle:
            perm = torch.randperm(len(all_batches), generator=g).tolist()
            all_batches = [all_batches[i] for i in perm]

        num_batches = (len(all_batches) // self.world_size) * self.world_size
        all_batches = all_batches[:num_batches]

        batches_for_rank = all_batches[self.rank::self.world_size]
        yield from batches_for_rank

    def __len__(self):
        total_batches = sum(
            len(indices) // self.batch_size if self.drop_last else (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.dataset.buckets.values()
        )
        return total_batches // self.world_size


def mse_loss(logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """MSE loss with masking for padded batches."""
    logits_flat = logits[valid_mask]
    targets_flat = targets[valid_mask]
    if len(logits_flat) == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    preds = torch.sigmoid(logits_flat)
    return F.mse_loss(preds, targets_flat)


class Trainer:
    """Trainer for dependency predictor with float32 training."""

    def __init__(self, config: DictConfig):
        self.config = config
        self.local_rank, self.rank, self.world_size = initialize_global_process_group()
        self.device = f"cuda:{self.local_rank}"
        torch.cuda.set_device(self.device)

        self.batch_size = config.trainer.get("batch_size", 16)
        self.grad_accum_steps = config.trainer.get("gradient_accumulation_steps", 1)
        self.max_grad_norm = config.optim.get("max_grad_norm", 1.0)

        self._setup_data()
        self._setup_model()
        self._setup_optimizer()
        self._setup_wandb()

    def _setup_data(self):
        dataset = TVDataset(self.config.data.train_files)

        # Split by response_id to prevent data leakage
        # (multiple samples from same response should all be in train or all in val)
        if "response_id" in dataset.df.columns:
            unique_response_ids = dataset.df["response_id"].unique().tolist()
            random.seed(42)
            random.shuffle(unique_response_ids)

            n_val_responses = min(
                self.config.data.get("max_val_responses", 100),
                int(len(unique_response_ids) * 0.01)
            )
            val_response_ids = set(unique_response_ids[:n_val_responses])
            train_response_ids = set(unique_response_ids[n_val_responses:])

            train_indices = [i for i in range(len(dataset)) if dataset.df.iloc[i]["response_id"] in train_response_ids]
            val_indices = [i for i in range(len(dataset)) if dataset.df.iloc[i]["response_id"] in val_response_ids]
        else:
            # Fallback for old datasets without response_id
            n_val = min(self.config.data.get("max_val_samples", 500), int(len(dataset) * 0.01))
            indices = list(range(len(dataset)))
            random.seed(42)
            random.shuffle(indices)
            train_indices = indices[:-n_val]
            val_indices = indices[-n_val:]

        self.full_dataset = dataset

        # Reassign buckets for training subset
        train_buckets = defaultdict(list)
        for i, idx in enumerate(train_indices):
            n = dataset.df.iloc[idx]["num_masks"]
            bucket = next((b for b in TVDataset.BUCKET_BOUNDARIES if n <= b), TVDataset.BUCKET_BOUNDARIES[-1])
            train_buckets[bucket].append(idx)

        class TrainSubset:
            def __init__(self, dataset, indices, buckets):
                self.dataset = dataset
                self.indices = indices
                self.buckets = buckets

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, idx):
                return self.dataset[idx]

        self.train_set = TrainSubset(dataset, train_indices, train_buckets)

        self.train_sampler = BucketBatchSampler(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            rank=self.rank,
            world_size=self.world_size,
        )

        self.collator = PaddingCollator(mask_token_id=126336)

        self.train_loader = DataLoader(
            dataset,
            batch_sampler=self.train_sampler,
            num_workers=self.config.data.get("num_workers", 4),
            pin_memory=True,
            collate_fn=self.collator,
        )

        self.val_set = [dataset[idx] for idx in val_indices]

        if self.rank == 0:
            print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Batch size: {self.batch_size}")
            print(f"Effective batch size: {self.batch_size * self.grad_accum_steps * self.world_size}")

    def _setup_model(self):
        # Load frozen base model
        path = copy_local_path_from_hdfs(self.config.model.partial_pretrain, verbose=True)
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        self.dream = AutoModel.from_pretrained(
            path, config=cfg, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(self.device).eval()
        for p in self.dream.parameters():
            p.requires_grad = False

        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        mask_token_id = getattr(cfg, "mask_token_id", None)
        if mask_token_id is None:
            mask_token_id = getattr(tokenizer, "mask_token_id", None)
        if mask_token_id is None:
            raise ValueError("mask_token_id not found in config or tokenizer.")
        self.collator.mask_token_id = mask_token_id

        # Log model type
        model_type = get_model_type(self.dream)
        if self.rank == 0:
            print(f"Base model type: {model_type}, mask_token_id: {self.collator.mask_token_id}")

        # Create predictor (float32)
        self.predictor = DependencyPredictor(cfg).to(self.device)
        self.ddp_predictor = DDP(self.predictor, device_ids=[self.local_rank])

        if self.rank == 0:
            n_params = sum(p.numel() for p in self.predictor.parameters())
            print(f"Predictor: {n_params:,} params (float32)")

    def _setup_optimizer(self):
        self.optimizer = torch.optim.AdamW(
            self.ddp_predictor.parameters(),
            lr=self.config.optim.lr,
            weight_decay=self.config.optim.weight_decay,
        )

        steps_per_epoch = len(self.train_sampler) // self.grad_accum_steps
        total_steps = steps_per_epoch * self.config.trainer.total_epochs
        warmup = int(total_steps * self.config.optim.warmup_steps_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup, total_steps)

        if self.rank == 0:
            print(f"Total optimization steps: {total_steps}, Warmup: {warmup}")

    def _setup_wandb(self):
        if self.rank == 0:
            wandb.init(
                project=self.config.trainer.get("project_name", "dependency-predictor"),
                name=self.config.trainer.get("experiment_name", None),
                config=OmegaConf.to_container(self.config, resolve=True),
            )

    def _forward_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass on a batch, returns loss."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        mask_indices = batch["mask_indices"].to(self.device)
        target_tv = batch["tv_matrix"].to(self.device)
        valid_mask = batch["valid_mask"].to(self.device)
        num_masks = batch["num_masks"].to(self.device)

        B, L = input_ids.shape
        max_n = mask_indices.shape[1]

        # Mask inputs
        masked_ids = input_ids.clone()
        for b in range(B):
            n = num_masks[b].item()
            masked_ids[b, mask_indices[b, :n]] = self.collator.mask_token_id

        # Forward (frozen, bfloat16)
        model_type = get_model_type(self.dream)
        if model_type == "dream":
            attn = attention_mask.unsqueeze(1).unsqueeze(-2) & attention_mask.unsqueeze(1).unsqueeze(-1)
        elif model_type == "llada2":
            block_length = getattr(self.dream.config, "block_length", 32)
            L = masked_ids.shape[1]
            attn = build_block_attention_mask(
                attention_mask,
                seq_len=L,
                block_length=block_length,
                device=masked_ids.device,
                dtype=torch.bfloat16,
            )
        elif model_type == "llada1":
            attn = None
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out = self.dream(masked_ids, attention_mask=attn, output_hidden_states=True)

        # Convert to float32 for predictor
        hidden = out.hidden_states[-1].float()

        # Process each sample in batch
        all_logits = []
        for b in range(B):
            n = num_masks[b].item()
            h = hidden[b:b+1]
            m_idx = mask_indices[b, :n]

            logits_b = self.ddp_predictor(h, m_idx, return_logits=True)

            # Pad to max_n
            logits_padded = torch.zeros(1, max_n, max_n, device=self.device, dtype=logits_b.dtype)
            logits_padded[0, :n, :n] = logits_b[0]
            all_logits.append(logits_padded)

        logits = torch.cat(all_logits, dim=0)
        loss = mse_loss(logits, target_tv, valid_mask)

        return loss

    def _forward_single(self, sample: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on a single sample (for validation)."""
        input_ids = sample["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(self.device)
        mask_indices = sample["mask_indices"].to(self.device)
        target_tv = sample["tv_matrix"].to(self.device)

        masked_ids = input_ids.clone()
        masked_ids[0, mask_indices] = self.collator.mask_token_id

        # Model-type-specific attention mask
        model_type = get_model_type(self.dream)
        if model_type == "dream":
            attn = attention_mask.unsqueeze(1).unsqueeze(-2) & attention_mask.unsqueeze(1).unsqueeze(-1)
        elif model_type == "llada2":
            block_length = getattr(self.dream.config, "block_length", 32)
            L = masked_ids.shape[1]
            attn = build_block_attention_mask(
                attention_mask,
                seq_len=L,
                block_length=block_length,
                device=masked_ids.device,
                dtype=torch.bfloat16,
            )
        elif model_type == "llada1":
            attn = None
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out = self.dream(masked_ids, attention_mask=attn, output_hidden_states=True)
        hidden = out.hidden_states[-1].float()

        logits = self.predictor(hidden, mask_indices, return_logits=True)[0]

        N = logits.shape[0]
        if N < 2:
            return torch.tensor(0.0, device=self.device), torch.tensor([]), torch.tensor([])

        valid_mask = ~torch.eye(N, device=self.device, dtype=torch.bool)

        preds = torch.sigmoid(logits)[valid_mask]
        targets = target_tv[valid_mask]

        loss = mse_loss(logits.unsqueeze(0), target_tv.unsqueeze(0), valid_mask.unsqueeze(0))
        return loss, preds, targets

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """Validation on rank 0 only."""
        self.predictor.eval()
        total_loss, count = 0.0, 0
        all_preds = []
        all_targets = []

        for sample in tqdm(self.val_set, desc="Validating"):
            loss, preds, targets = self._forward_single(sample)
            total_loss += loss.item()
            count += 1
            if len(preds) > 0:
                all_preds.append(preds)
                all_targets.append(targets)

        self.predictor.train()

        avg_loss = total_loss / count if count > 0 else 0.0
        if all_preds:
            all_preds_cat = torch.cat(all_preds)
            all_targets_cat = torch.cat(all_targets)
            pred_mean = all_preds_cat.mean().item()
            pred_std = all_preds_cat.std().item()
            true_mean = all_targets_cat.mean().item()
            true_std = all_targets_cat.std().item()
        else:
            pred_mean, pred_std = 0.0, 0.0
            true_mean, true_std = 0.0, 0.0

        return {
            "loss": avg_loss,
            "pred_mean": pred_mean,
            "pred_std": pred_std,
            "true_mean": true_mean,
            "true_std": true_std,
        }

    def _save(self, step):
        if self.rank == 0:
            path = os.path.join(self.config.trainer.default_local_dir, f"predictor_step_{step}.pt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(self.predictor.state_dict(), path)
            print(f"Saved: {path}")

    def train(self):
        save_steps = self.config.trainer.get("save_steps", 5000)
        step = 0
        accum_step = 0
        accum_loss = 0.0

        # Initial validation
        if self.rank == 0:
            val_stats = self._validate()
            print(f"Step 0: val_loss={val_stats['loss']:.4f}, pred_mean={val_stats['pred_mean']:.4f}, pred_std={val_stats['pred_std']:.4f}")
            wandb.log({
                "val/loss": val_stats["loss"],
                "val/pred_mean": val_stats["pred_mean"],
                "val/pred_std": val_stats["pred_std"],
                "val/true_mean": val_stats["true_mean"],
                "val/true_std": val_stats["true_std"],
            }, step=0)

        for epoch in range(self.config.trainer.total_epochs):
            self.train_sampler.set_epoch(epoch)
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", disable=self.rank != 0)

            for batch in pbar:
                loss = self._forward_batch(batch)
                loss = loss / self.grad_accum_steps
                loss.backward()
                accum_loss += loss.item()
                accum_step += 1

                if accum_step >= self.grad_accum_steps:
                    grad_norm = nn.utils.clip_grad_norm_(self.ddp_predictor.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    step += 1
                    total_loss = accum_loss * self.grad_accum_steps
                    accum_loss = 0.0
                    accum_step = 0

                    if self.rank == 0:
                        pbar.set_postfix(loss=f"{total_loss:.4f}", grad=f"{grad_norm:.2f}")
                        wandb.log({
                            "train/loss": total_loss,
                            "train/grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else grad_norm,
                            "train/lr": self.scheduler.get_last_lr()[0],
                        }, step=step)

                    if step % save_steps == 0:
                        self._save(step)

            # Handle leftover accumulation
            if accum_step > 0:
                grad_norm = nn.utils.clip_grad_norm_(self.ddp_predictor.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                step += 1
                accum_step = 0
                accum_loss = 0.0

            dist.barrier()

            if self.rank == 0:
                val_stats = self._validate()
                print(f"Epoch {epoch} done. val_loss={val_stats['loss']:.4f}, pred_mean={val_stats['pred_mean']:.4f}")
                wandb.log({
                    "val/loss": val_stats["loss"],
                    "val/pred_mean": val_stats["pred_mean"],
                    "val/pred_std": val_stats["pred_std"],
                    "val/true_mean": val_stats["true_mean"],
                    "val/true_std": val_stats["true_std"],
                }, step=step)

            dist.barrier()
            self._save(step)

        dist.barrier()

        if self.rank == 0:
            wandb.finish()
            print("Done!")


@hydra.main(config_path="./trainer_config", config_name="sft_trainer", version_base=None)
def main(config: DictConfig):
    torch.manual_seed(config.trainer.get("seed", 42))
    trainer = Trainer(config)
    trainer.train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
