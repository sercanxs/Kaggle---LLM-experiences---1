from bisect import bisect_right
from itertools import accumulate
from functools import partial

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

class CLMBlockDataset(Dataset):
    """
    RAM-resident continuous-token CLM dataset.

    Each item contains block_size + 1 tokens:
      x = ids[:-1]
      y = ids[1:]

    Token blocks are retrieved on demand from shards
    previously loaded into RAM.
    """

    def __init__(self, shards, block_size: int = 128):
        self.shards = shards
        self.block_size = block_size

        self.block_counts = [
            max(0, (len(shard) - 1) // block_size)
            for shard in shards
        ]

        self.cumulative_blocks = list(
            accumulate(self.block_counts)
        )

        self.total_blocks = sum(self.block_counts)

    def __len__(self) -> int:
        return self.total_blocks

    def __getitem__(self, idx: int) -> dict[str, Tensor]:

        if idx < 0 or idx >= self.total_blocks:
            raise IndexError(idx)

        shard_idx = bisect_right(
            self.cumulative_blocks, idx
        )

        previous_blocks = (
            self.cumulative_blocks[shard_idx - 1]
            if shard_idx > 0 else 0
        )

        local_idx = idx - previous_blocks

        start = local_idx * self.block_size
        end = start + self.block_size + 1

        chunk = self.shards[shard_idx][start:end]

        ids = torch.from_numpy(
            chunk.astype(np.int64)
        )

        return {"input_ids": ids}

## References --> ChatGPT


def clm_collate_fn(batch: list[dict[str, Tensor]], pad_id: int) -> dict[str, Tensor]:

    # Padding is not needed because CLMBlockDataset returns
    # fixed-length sequences of block_size + 1 tokens.

    # Original padding implementation:
    # max_len = max(item["input_ids"].numel() for item in batch)
    # input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    #
    # for i, item in enumerate(batch):
    #     ids = item["input_ids"]
    #     input_ids[i, : ids.numel()] = ids

    # Stack fixed-length sequences directly.
    input_ids = torch.stack([
        item["input_ids"] for item in batch
    ])

    return {"input_ids": input_ids}

## References --> ChatGPT


class ResumableBatchSampler:
    """Deterministically shuffle indices and resume at a saved batch boundary."""

    def __init__(self, dataset_size: int, batch_size: int, epoch: int,
                 start_batch: int = 0, shuffle_seed: int = 42) -> None:
        import math

        self.batch_size = batch_size
        self.start_batch = start_batch
        self.total_batches = math.ceil(dataset_size / batch_size)
        if not 0 <= start_batch <= self.total_batches:
            raise ValueError("Checkpoint batch position is out of range.")
        generator = torch.Generator().manual_seed(shuffle_seed + epoch)
        self.indices = torch.randperm(dataset_size, generator=generator)

    def __iter__(self):
        for batch_idx in range(self.start_batch, self.total_batches):
            start = batch_idx * self.batch_size
            yield self.indices[start:start + self.batch_size].tolist()

    def __len__(self) -> int:
        return self.total_batches - self.start_batch

## References --> ChatGPT


def make_loaders(prepared, config, pad_id: int = 0):
    """Create fixed-length CLM datasets and the ordered validation loader."""
    train_dataset = CLMBlockDataset(prepared.train_shards, config.block_size)
    valid_dataset = CLMBlockDataset(prepared.valid_shards, config.block_size)
    if not len(train_dataset) or not len(valid_dataset):
        raise ValueError("Both splits need at least one complete CLM block.")
    valid_loader = DataLoader(
        valid_dataset, batch_size=config.batch_size, shuffle=False,
        collate_fn=partial(clm_collate_fn, pad_id=pad_id), num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(config.seed),
    )
    print(f"Train blocks: {len(train_dataset):,}")
    print(f"Valid blocks: {len(valid_dataset):,}")
    return train_dataset, valid_loader

## References --> ChatGPT


def make_epoch_loader(dataset, config, epoch: int, start_batch: int,
                      seed: int, pad_id: int):
    """Use the same deterministic shuffle order across checkpoint restarts."""
    sampler = ResumableBatchSampler(len(dataset), config.batch_size, epoch,
                                    start_batch, seed)
    loader = DataLoader(
        dataset, batch_sampler=sampler,
        collate_fn=partial(clm_collate_fn, pad_id=pad_id), num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed + epoch),
    )
    return loader, sampler.total_batches

## References --> ChatGPT
