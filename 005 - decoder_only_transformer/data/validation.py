import hashlib
import json
from pathlib import Path

import numpy as np

from .config import DatasetConfig


def verify_source(
    output_dir: Path,
    name: str,
    splits: dict,
    targets: dict[str, int],
    shard_size: int,
    vocab_size: int,
) -> dict[str, int]:
    """Verify shard names, sizes, quotas, and token-ID ranges."""
    if set(splits) != set(targets):
        raise ValueError(f"Unexpected splits for {name}.")
    totals = {}
    for split, target in targets.items():
        info = splits[split]
        expected_files = [
            f"{split}/{name}/shard_{index:05d}.bin"
            for index in range((target + shard_size - 1) // shard_size)
        ]
        if info["tokens"] != target or info["files"] != expected_files:
            raise ValueError(f"Invalid shard manifest for {name}/{split}.")
        count = 0
        for rel in expected_files:
            path = output_dir / rel
            expected_count = min(shard_size, target - count)
            if path.stat().st_size != 2 * expected_count:
                raise ValueError(f"Invalid shard size: {path}")
            arr = np.memmap(path, dtype="<u2", mode="r")
            # Inspect bounded slices rather than loading all tokens into RAM.
            for start in range(0, len(arr), 1_000_000):
                if int(arr[start:start + 1_000_000].max()) >= vocab_size:
                    raise ValueError(f"Out-of-vocabulary token in {path}")
            count += len(arr)
            del arr
        if count != target:
            raise ValueError(f"Token quota not met for {name}/{split}.")
        totals[split] = count
        print(name, split, f"{count:,}", flush=True)
    return totals

## References --> ChatGPT


def validate_dataset(config: DatasetConfig, state: dict | None = None) -> dict:
    """Validate the stored tokenizer, every shard, and total token counts."""
    output_dir = config.output_dir
    if state is None:
        state = json.loads((output_dir / "progress.json").read_text(encoding="utf-8"))
    actual_hash = hashlib.sha256((output_dir / "bpe_tokenizer.json").read_bytes()).hexdigest()
    if state["settings"] != config.settings(actual_hash):
        raise ValueError("Saved tokenizer or dataset settings do not match the checkpoint.")
    completed = state["completed"]
    if set(completed) != {source[0] for source in config.sources}:
        raise ValueError("Not all configured sources have completed.")
    totals = {"train": 0, "validation": 0}
    for name, _, _, percent in config.sources:
        counts = verify_source(
            output_dir, name, completed[name], config.targets(percent),
            config.shard_size, config.vocab_size,
        )
        for split, count in counts.items():
            totals[split] += count
    if totals != {"train": config.train_tokens, "validation": config.validation_tokens}:
        raise ValueError(f"Unexpected total token counts: {totals}")
    return {"settings": state["settings"], "totals": totals, "sources": completed}

## References --> ChatGPT
