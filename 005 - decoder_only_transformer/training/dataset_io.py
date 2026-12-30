import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PreparedData:
    """Verified dataset metadata and source-ordered token arrays."""

    path: Path
    metadata: dict
    tokenizer_path: Path
    manifest_hash: str
    train_shards: list[np.ndarray]
    valid_shards: list[np.ndarray]

## References --> ChatGPT


def find_dataset(explicit_path: str | Path | None = None) -> Path:
    """Resolve an attached full dataset, never silently select a test dataset."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if not (path / "metadata.json").is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {path}")
        return path
    matches = sorted({
        p.parent for p in Path("/kaggle/input").rglob("metadata.json")
        if p.parent.name == "dataset" and (p.parent / "bpe_tokenizer.json").is_file()
    })
    working = Path("/kaggle/working/dataset")
    if (working / "metadata.json").is_file() and (working / "bpe_tokenizer.json").is_file():
        matches.append(working)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one full dataset; set DATASET_PATH explicitly. Found: {matches}"
        )
    return matches[0]

## References --> ChatGPT


def load_prepared_data(dataset_path: Path, load_into_ram: bool = True) -> PreparedData:
    """Verify the tokenizer and shard sizes, then load or map the uint16 arrays."""
    dataset_path = Path(dataset_path).resolve()
    raw = (dataset_path / "metadata.json").read_bytes()
    metadata = json.loads(raw)
    settings = metadata["settings"]
    tokenizer_path = dataset_path / "bpe_tokenizer.json"
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_hash != settings["tokenizer_sha256"]:
        raise ValueError("Tokenizer fingerprint does not match metadata.")
    if settings["dtype"] != "<u2" or settings["vocab_size"] != 32000 or settings["eos_id"] != 2:
        raise ValueError("Expected the original uint16, 32K-vocabulary BPE dataset.")

    arrays = {"train": [], "validation": []}
    seen = set()
    started = time.perf_counter()
    # Preserve manifest iteration order for the original deterministic sampler.
    for name, splits in metadata["sources"].items():
        for split in arrays:
            info = splits[split]
            count = 0
            for rel in info["files"]:
                shard_path = (dataset_path / rel).resolve()
                if not shard_path.is_relative_to(dataset_path) or shard_path in seen:
                    raise ValueError(f"Unsafe or repeated shard path: {rel}")
                if Path(rel).parts[:2] != (split, name):
                    raise ValueError(f"Shard is assigned to the wrong split or source: {rel}")
                seen.add(shard_path)
                size = shard_path.stat().st_size
                if size == 0 or size % 2 or size // 2 > settings["shard_size"]:
                    raise ValueError(f"Invalid shard size: {shard_path}")
                shard = (np.fromfile(shard_path, dtype="<u2") if load_into_ram
                         else np.memmap(shard_path, dtype="<u2", mode="r"))
                count += len(shard)
                arrays[split].append(shard)
            if count != info["tokens"]:
                raise ValueError(f"Token count mismatch: {name}/{split}")
    for split, shards in arrays.items():
        if sum(map(len, shards)) != metadata["totals"][split]:
            raise ValueError(f"Wrong total for {split}.")
    token_bytes = sum(s.nbytes for shards in arrays.values() for s in shards)
    print(f"Dataset {'RAM' if load_into_ram else 'mapped'} size: {token_bytes / 2**30:.3f} GiB")
    print(f"Dataset loading time: {time.perf_counter() - started:.2f} seconds")
    print("Dataset:", dataset_path)
    print("Tokens:", metadata["totals"])
    return PreparedData(dataset_path, metadata, tokenizer_path,
                        hashlib.sha256(raw).hexdigest(),
                        arrays["train"], arrays["validation"])

## References --> ChatGPT


def read_tokenizer(prepared: PreparedData):
    """Load the exact tokenizer distributed with the prepared dataset."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(prepared.tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = tuple(tokenizer.token_to_id(t) for t in ("[PAD]", "[BOS]", "[EOS]", "[UNK]"))
    if tokenizer.get_vocab_size() != 32000 or ids != (0, 1, 2, 3):
        raise ValueError(f"Incompatible tokenizer: vocabulary or IDs {ids}.")
    return tokenizer

## References --> ChatGPT
