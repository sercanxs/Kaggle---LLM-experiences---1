import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class TrainingState:
    """Serializable training progress with the original checkpoint field names."""

    epoch: int = 0
    next_batch: int = 0
    global_step: int = 0
    optimizer_step: int = 0
    total_train_loss: float = 0.0
    total_train_tokens: int = 0
    train_losses: list[float] = field(default_factory=list)
    valid_losses: list[float] = field(default_factory=list)
    training_history: list[dict] = field(default_factory=list)
    shuffle_seed: int = 42

    @classmethod
    def from_checkpoint(cls, payload: dict):
        """Restore the exact saved position and accumulated metrics."""
        return cls(**{key: payload[key] for key in cls.__dataclass_fields__})

## References --> ChatGPT


def checkpoint_identity(config, model_config, prepared, train_blocks: int) -> dict:
    """Record the dataset and architecture properties required for safe resumption."""
    return {
        "batch_size": config.batch_size,
        "block_size": config.block_size,
        "train_blocks": train_blocks,
        "tokenizer_sha256": prepared.metadata["settings"]["tokenizer_sha256"],
        "dataset_manifest_sha256": prepared.manifest_hash,
        "model_config": asdict(model_config),
        "mode": "test" if config.test_mode else "full",
    }

## References --> ChatGPT


def validate_checkpoint(payload: dict, identity: dict, allow_legacy: bool = False) -> None:
    """Reject incompatible checkpoints before loading model or optimizer state."""
    for key in ("batch_size", "block_size", "train_blocks", "tokenizer_sha256"):
        if payload.get(key) != identity[key]:
            raise ValueError(f"Checkpoint mismatch: {key}")
    for key in ("dataset_manifest_sha256", "model_config", "mode"):
        if key not in payload:
            if not allow_legacy:
                raise ValueError(
                    f"Legacy checkpoint lacks {key}. Only enable legacy loading "
                    "if you have verified the original data, architecture and mode."
                )
        elif payload[key] != identity[key]:
            raise ValueError(f"Checkpoint mismatch: {key}")

## References --> ChatGPT


def save_checkpoint(path: Path, state: TrainingState, identity: dict,
                    model, optimizer, scheduler, scaler) -> Path:
    """Atomically save a single rolling, portable training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        **asdict(state),
        **identity,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "num_gpus": torch.cuda.device_count(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    temp_path = path.with_suffix(".tmp")
    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f"Checkpoint saved at step {state.global_step:,}: {path}", flush=True)
    return path

## References --> ChatGPT


def load_checkpoint(path: Path, identity: dict, model, optimizer, scheduler,
                    scaler, allow_legacy: bool = False) -> TrainingState:
    """Restore a trusted local checkpoint, including optimizer and RNG state."""
    # This is a full training checkpoint, not an untrusted model download.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    validate_checkpoint(payload, identity, allow_legacy)
    state = TrainingState.from_checkpoint(payload)
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler.is_enabled() and payload.get("scaler_state_dict"):
        scaler.load_state_dict(payload["scaler_state_dict"])

    torch.set_rng_state(payload["torch_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    random.setstate(payload["python_rng_state"])
    if torch.cuda.is_available():
        saved = payload.get("cuda_rng_state", [])
        count = torch.cuda.device_count()
        if payload.get("num_gpus", len(saved)) == count and len(saved) == count:
            torch.cuda.set_rng_state_all(saved)
        else:
            torch.cuda.manual_seed_all(state.shuffle_seed + state.global_step)
            print("GPU count changed; CUDA RNG states were reinitialized.")
    print(f"Resuming step {state.global_step:,}, epoch {state.epoch + 1}, "
          f"next batch {state.next_batch}")
    return state

## References --> ChatGPT
