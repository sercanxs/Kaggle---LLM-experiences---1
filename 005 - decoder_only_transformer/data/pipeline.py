import hashlib
import json
import shutil
from pathlib import Path

from .config import DatasetConfig
from .corpus import iter_batches, load_source
from .shards import ShardWriter
from .tokenizer_io import load_tokenizer
from .utils import atomic_json, check_ram
from .validation import validate_dataset


def initialize_run(config: DatasetConfig, tokenizer_hash: str) -> dict:
    """Create or recover a compatible source-level checkpoint."""
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    settings = config.settings(tokenizer_hash)
    state_path = output / "progress.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["settings"] != settings:
            raise RuntimeError("Settings changed; choose a fresh output directory.")
    else:
        # Do not overwrite existing dataset files without a checkpoint.
        if any(output.iterdir()):
            raise RuntimeError(f"Output directory is not empty: {output}")
        state = {"settings": settings, "completed": {}}
        atomic_json(state_path, state)

    saved_tokenizer = output / "bpe_tokenizer.json"
    if config.tokenizer_path.resolve() != saved_tokenizer.resolve():
        temp = output / "bpe_tokenizer.json.tmp"
        shutil.copyfile(config.tokenizer_path, temp)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != tokenizer_hash:
            temp.unlink()
            raise ValueError("Tokenizer changed while copying.")
        temp.replace(saved_tokenizer)
    if hashlib.sha256(saved_tokenizer.read_bytes()).hexdigest() != tokenizer_hash:
        raise ValueError("Tokenizer copy does not match the fingerprint.")
    print(f"Tokenizer SHA-256: {tokenizer_hash}", flush=True)
    print(f"Free disk GB: {shutil.disk_usage(output).free / 1e9:.2f}", flush=True)
    return state

## References --> ChatGPT


def progress_bar(**kwargs):
    """Create a progress bar for the active source."""
    from tqdm.auto import tqdm

    return tqdm(**kwargs)

## References --> ChatGPT


def prepare_source(
    config: DatasetConfig,
    tokenizer,
    source: tuple[str, str, str | None, int],
) -> dict:
    """Rebuild a single unfinished source and return its shard manifest."""
    name, repo, dataset_config, percent = source
    targets = config.targets(percent)
    writers = {}
    for split, target in targets.items():
        directory = config.output_dir / split / name
        # An interrupted source is restarted from scratch.
        if directory.exists():
            shutil.rmtree(directory)
        writers[split] = ShardWriter(
            directory, config.output_dir, target, config.shard_size
        )

    print(f"Loading source: {name} ({repo})", flush=True)
    rows = load_source(repo, dataset_config)
    with progress_bar(
        total=sum(targets.values()), desc=name, unit="tok", unit_scale=True
    ) as bar:
        for batch in iter_batches(rows, config.tokenize_batch_size, config.max_doc_bytes):
            active = [(s, t) for s, t in batch if writers[s].count < targets[s]]
            if active:
                encodings = tokenizer.encode_batch(
                    [text for _, text in active], add_special_tokens=False
                )
                for (split, _), encoding in zip(active, encodings):
                    writer = writers[split]
                    remaining = writer.target - writer.count
                    if remaining <= 0 or not encoding.ids:
                        continue
                    # Preserve EOS when the final chunk is clipped by the quota.
                    ids = encoding.ids[:remaining - 1] + [config.eos_id]
                    bar.update(writer.append(ids))
            if all(w.count == w.target for w in writers.values()):
                break

    if any(w.count != w.target for w in writers.values()):
        counts = [(s, w.count, w.target) for s, w in writers.items()]
        raise RuntimeError(f"Insufficient tokens for {name}: {counts}")
    return {split: writer.manifest() for split, writer in writers.items()}

## References --> ChatGPT


def prepare_dataset(config: DatasetConfig) -> dict:
    """Prepare all sources, resume completed work, and publish verified metadata."""
    import os

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    check_ram()
    tokenizer, tokenizer_hash = load_tokenizer(config)
    state = initialize_run(config, tokenizer_hash)
    state_path = config.output_dir / "progress.json"
    for source in config.sources:
        name = source[0]
        if name in state["completed"]:
            print(f"Already completed: {name}", flush=True)
            continue
        state["completed"][name] = prepare_source(config, tokenizer, source)
        atomic_json(state_path, state)
        check_ram()

    # Publish the manifest only after every shard passes validation.
    metadata = validate_dataset(config, state)
    atomic_json(config.output_dir / "metadata.json", metadata)
    print("Verified:", metadata["totals"])
    print("Token file bytes:", 2 * sum(metadata["totals"].values()))
    print("Output:", config.output_dir)
    check_ram()
    return metadata

## References --> ChatGPT
