"""Read-only loading of trusted pretraining checkpoints."""

import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

MODULE_VERSION = "1.0.0"

ORIGINAL_CHECKPOINT_KEYS = frozenset({
    "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
    "scaler_state_dict", "epoch", "next_batch", "global_step",
    "optimizer_step", "total_train_loss", "total_train_tokens",
    "train_losses", "valid_losses", "training_history", "shuffle_seed",
    "batch_size", "block_size", "train_blocks", "tokenizer_sha256",
    "torch_rng_state", "cuda_rng_state", "num_gpus", "numpy_rng_state",
    "python_rng_state",
})


def compute_file_sha256(path):
    """Compute the SHA-256 digest without loading the entire file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compute_model_state_sha256(
    model: nn.Module
) -> str:
    """
    Compute a deterministic fingerprint of the model state.

    The fingerprint includes tensor names, shapes, dtypes,
    and raw tensor values.

    Non-persistent buffers are excluded because they are
    not included in the model state dictionary.
    """

    sha256 = hashlib.sha256()

    for name, tensor in sorted(
        model.state_dict().items()
    ):

        tensor = (
            tensor.detach()
            .cpu()
            .contiguous()
        )

        tensor_metadata = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype)
        }

        sha256.update(
            json.dumps(
                tensor_metadata,
                sort_keys=True
            ).encode("utf-8")
        )

        sha256.update(
            tensor.numpy().tobytes()
        )

    return sha256.hexdigest()


def load_pretrained_checkpoint(
    model: nn.Module,
    checkpoint_path,
    tokenizer_path,
    *,
    expected_checkpoint_sha256: str,
    expected_checkpoint_size: int,
    expected_tokenizer_sha256: str,
    expected_metadata: dict,
) -> dict:
    """Load verified pretrained weights into a CPU model in place.

    Only use a trusted checkpoint and independently established digests.
    No optimizer, scheduler, scaler or RNG state is restored.
    On any exception, discard the supplied model before retrying.
    The historical model-state identity is checked separately by the caller.
    """
    started = time.perf_counter()
    checks = {}

    def require(name, condition):
        checks[name] = bool(condition)
        if not checks[name]:
            raise ValueError(f"Checkpoint verification failed: {name}")

    path = Path(checkpoint_path)
    tokenizer_path = Path(tokenizer_path)
    require("checkpoint_exists", path.is_file())
    require("tokenizer_exists", tokenizer_path.is_file())
    require("checkpoint_size", path.stat().st_size == expected_checkpoint_size)
    require("tokenizer_digest_before", compute_file_sha256(tokenizer_path)
            == expected_tokenizer_sha256)
    require("cpu_model", all(t.device.type == "cpu" for t in
                             list(model.parameters()) + list(model.buffers())))
    require("initial_weight_tying", model.token_embedding.embedding.weight
            is model.lm_head.weight)
    initial_digest = compute_model_state_sha256(model)

    # Hash and deserialize from the same open file descriptor.
    # The expected digest must come from a trusted independent record.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require("checkpoint_digest_before", digest == expected_checkpoint_sha256)
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)

    require("checkpoint_dictionary", isinstance(checkpoint, dict))
    require("original_schema", set(checkpoint) == ORIGINAL_CHECKPOINT_KEYS)
    required_metadata = {"epoch", "next_batch", "global_step", "optimizer_step",
                         "batch_size", "block_size", "train_blocks"}
    require("expected_metadata_coverage", set(expected_metadata) == required_metadata)
    metadata = {}
    for name, expected in expected_metadata.items():
        value = checkpoint[name]
        require(f"metadata.{name}", type(value) is int and value == expected)
        metadata[name] = value
    require("checkpoint_tokenizer_digest", checkpoint["tokenizer_sha256"]
            == expected_tokenizer_sha256)
    metadata["skipped_updates"] = metadata["global_step"] - metadata["optimizer_step"]
    require("valid_training_position", 0 < metadata["optimizer_step"] <= metadata["global_step"])
    for name in ("train_losses", "valid_losses"):
        losses = checkpoint[name]
        require(f"{name}_available", isinstance(losses, list) and bool(losses))
        require(f"{name}_finite", all(math.isfinite(float(v)) for v in losses))
        metadata["final_train_loss" if name == "train_losses" else "final_validation_loss"] = float(losses[-1])
    history = checkpoint["training_history"]
    require("training_history_available", isinstance(history, list) and bool(history))
    metadata["training_history_entries"] = len(history)
    metadata["final_validation_perplexity"] = math.exp(float(checkpoint["valid_losses"][-1]))

    state = checkpoint["model_state_dict"]
    target = model.state_dict()
    require("state_dictionary", isinstance(state, dict))
    require("state_keys_match", set(state) == set(target))
    require("state_entries_are_tensors", all(isinstance(t, torch.Tensor) for t in state.values()))
    require("state_shapes_match", all(state[k].shape == target[k].shape for k in target))
    require("state_dtypes_match", all(state[k].dtype == target[k].dtype for k in target))
    require("state_tensors_finite", all(torch.isfinite(t).all().item() for t in state.values()))
    require("checkpoint_tied_weights_equal", torch.equal(
        state["token_embedding.embedding.weight"], state["lm_head.weight"]))

    result = model.load_state_dict(state, strict=True, assign=False)
    require("no_missing_keys", not result.missing_keys)
    require("no_unexpected_keys", not result.unexpected_keys)
    loaded = model.state_dict()
    require("loaded_tensors_exactly_match", all(torch.equal(loaded[k], state[k]) for k in state))
    require("weight_tying_preserved", model.token_embedding.embedding.weight is model.lm_head.weight)
    loaded_digest = compute_model_state_sha256(model)
    require("weights_differ_from_initialization", loaded_digest != initial_digest)
    model.eval()
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    require("evaluation_mode", all(not m.training for m in model.modules()))
    require("parameters_frozen", all(not p.requires_grad for p in model.parameters()))
    require("no_gradients", all(p.grad is None for p in model.parameters()))
    require("checkpoint_digest_after", compute_file_sha256(path) == expected_checkpoint_sha256)
    require("tokenizer_digest_after", compute_file_sha256(tokenizer_path) == expected_tokenizer_sha256)

    return {
        "schema_version": "1.0.0",
        "module_version": MODULE_VERSION,
        "checkpoint_path": str(path),
        "checkpoint_sha256": digest,
        "tokenizer_sha256": expected_tokenizer_sha256,
        "initial_model_sha256": initial_digest,
        "loaded_model_sha256": loaded_digest,
        "pretraining": metadata,
        "checkpoint_keys": sorted(checkpoint),
        "state_dict_entries": len(state),
        "checks": checks,
        "summary": {
            "total_checks": len(checks),
            "passed_checks": sum(checks.values()),
            "loading_passed": all(checks.values()),
            "optimizer_restored": False,
            "scheduler_restored": False,
            "scaler_restored": False,
            "training_rng_restored": False,
            "parameter_updates": 0,
            "elapsed_seconds": time.perf_counter() - started,
        },
    }


# References --> 000004-decoder-only-transformer-model (2)(1).ipynb (index 18: checkpoint schema)
# References --> 004-decoder-only-transformer-reasoning-benchmark(4).ipynb (index 11: state fingerprint and loading checks)
# References --> ChatGPT
