"""Read-only final integrity verification for reasoning fine-tuning.

The original model is verified independently of training readiness. No
optimizer is created, no checkpoint is loaded into the live model, and no
training or benchmark download is performed. A nonexistent fine-tuned model
is explicitly reported as not applicable.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from pathlib import Path
import hashlib
import json
import math
import tempfile

from . import training
from . import checkpoint as reasoning_checkpoint

MODULE_VERSION = "1.1.0"

ORIGINAL_MODEL_CONFIG = {
    "vocab_size": 32000,
    "d_model": 512,
    "n_heads": 8,
    "n_layers": 8,
    "d_ff": 2048,
    "dropout": 0.1,
    "max_len": 512,
    "pad_id": 0,
}
ORIGINAL_PARAMETER_COUNT = 41604096
ORIGINAL_STATE_ENTRIES = 132
ORIGINAL_SPECIAL_TOKENS = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
ORIGINAL_MODEL_SHA256 = "c9c6a6d63df2e3acf51400bf159fb05905f2db109fbbae6ddf85e42b2dcbc64e"
ORIGINAL_CHECKPOINT_SHA256 = "e68aa8e414ede05caf2258805096cc007b3b7bbed942fc5ea456db20f07d8781"
ORIGINAL_CHECKPOINT_SIZE = 499524147
ORIGINAL_TOKENIZER_SHA256 = "c0b7059795fb5341644c1bf56f0c6d9894915d0693220faf018bdc00b097686d"
ORIGINAL_TOKENIZER_STATE_SHA256 = "634f191dbbae25ea7145ba86da3a2ce3531eddeeadd34db6a8e4fedaf9b29add"


def _report(checks, strict=False, **details):
    checks = {name: bool(value) for name, value in checks.items()}
    failed = [name for name, value in checks.items() if not value]
    result = {
        "module_version": MODULE_VERSION, "checks": checks,
        "total_checks": len(checks), "passed_checks": len(checks) - len(failed),
        "failed_checks": failed, "passed": not failed, **details,
    }
    if strict and failed:
        raise RuntimeError("Integrity verification failed: " + ", ".join(failed))
    return result


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _config_dict(config):
    if is_dataclass(config) and not isinstance(config, type):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("Expected a GPTConfig dataclass or mapping.")


def expected_parameter_count(config):
    """Count unique parameters, with the output head tied to the embedding."""
    c = _config_dict(config)
    if set(c) != set(ORIGINAL_MODEL_CONFIG):
        raise ValueError("Unexpected model configuration fields.")
    for key in ("vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "max_len"):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError("Invalid model dimension: " + key)
    if c["d_model"] % c["n_heads"] or type(c["pad_id"]) is not int or not 0 <= c["pad_id"] < c["vocab_size"]:
        raise ValueError("Invalid attention head or padding configuration.")
    if type(c["dropout"]) not in (int, float) or not 0 <= c["dropout"] < 1:
        raise ValueError("Invalid dropout configuration.")
    d, f = c["d_model"], c["d_ff"]
    block = 4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d
    return c["vocab_size"] * d + c["n_layers"] * block + 2 * d


def compute_file_sha256(path):
    """Hash file bytes without loading the entire file into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint_file(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected a regular non-symlink artifact: " + str(path))
    before = path.stat()
    digest = compute_file_sha256(path)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise RuntimeError("Artifact changed during hashing: " + str(path))
    return {"path": str(path.resolve()), "size_bytes": after.st_size, "sha256": digest}


def verify_artifacts(paths, expected_sha256, *, expected_sizes=None, strict=True):
    """Verify explicit prior fingerprints, not freshly generated expectations."""
    if not isinstance(paths, Mapping) or not isinstance(expected_sha256, Mapping):
        raise TypeError("Artifact paths and expected digests must be mappings.")
    sizes = {} if expected_sizes is None else dict(expected_sizes)
    checks = {
        "artifact_inventory_nonempty": bool(paths),
        "artifact_digest_coverage_exact": set(paths) == set(expected_sha256),
        "artifact_size_keys_valid": set(sizes) <= set(paths),
    }
    records = {}
    for name, path in paths.items():
        expected = expected_sha256.get(name)
        checks[f"{name}.expected_digest_valid"] = _valid_digest(expected)
        try:
            record = fingerprint_file(path)
        except (OSError, ValueError, RuntimeError) as exc:
            records[name] = {"path": str(path), "error": str(exc)}
            checks[f"{name}.readable"] = False
            continue
        records[name] = record
        checks[f"{name}.readable"] = True
        checks[f"{name}.sha256_match"] = record["sha256"] == expected
        if name in sizes:
            checks[f"{name}.size_match"] = type(sizes[name]) is int and record["size_bytes"] == sizes[name]
    return _report(checks, strict, fingerprints=records)


def snapshot_checkpoint_directory(directory):
    """Read-only recursive snapshot; refuse symlinks and non-regular files."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Checkpoint directory must already exist and be non-symlinked.")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlink in checkpoint directory: " + str(path))
        if path.is_dir():
            continue
        record = fingerprint_file(path)
        result[str(path.relative_to(root))] = {
            "size_bytes": record["size_bytes"], "sha256": record["sha256"]
        }
    return result


def verify_training_boundary(authorization, device, *, actual_fine_tuning_executed,
                             pretrained_parameter_updates, fine_tuned_model_created,
                             production_checkpoint_snapshot, strict=True):
    """Audit the existing fail-closed policy; never authorize or run training."""
    gate = training.evaluate_training_authorization(authorization, device)
    mode = gate["authorization_mode"]
    runtime_checks = {"fine_tuning_requested", "cuda_requirement_satisfied",
                      "cuda_device_requested", "actual_cuda_available"}
    if mode == "approved_procedural_exception":
        policy_valid = all(value is True for name, value in gate["checks"].items()
                           if name not in runtime_checks)
    else:
        policy_valid = (mode == "verified_contamination_screening"
                        and gate["checks"].get("benchmark_contamination_verified") is False
                        and gate["checks"].get("no_detected_contamination") is True)
    checks = {
        "mandatory_contamination_verification": authorization.get("require_contamination_verification") is True,
        "contamination_override_disabled": authorization.get("allow_contamination_policy_override") is False,
        "benchmark_contamination_unverified": authorization.get("benchmark_contamination_verified") is False,
        "training_not_requested": authorization.get("fine_tuning_requested") is False,
        "base_checkpoint_protection_enabled": authorization.get("base_checkpoint_protection_enabled") is True,
        "strict_integrity_checks_enabled": authorization.get("strict_integrity_checks_enabled") is True,
        "contamination_policy_boundary_valid": policy_valid,
        "training_unauthorized": gate["authorized"] is False,
        "no_actual_fine_tuning": actual_fine_tuning_executed is False,
        "no_pretrained_parameter_updates": type(pretrained_parameter_updates) is int and pretrained_parameter_updates == 0,
        "fine_tuned_model_not_created": fine_tuned_model_created is False,
        "production_checkpoint_directory_empty": isinstance(production_checkpoint_snapshot, Mapping)
            and len(production_checkpoint_snapshot) == 0,
        "checkpoint_schema_compatible": reasoning_checkpoint.CHECKPOINT_SCHEMA_VERSION == training.CHECKPOINT_SCHEMA_VERSION,
    }
    result = _report(checks, strict, authorization_report=gate,
                     authorization_mode=mode,
                     procedural_exception_verified=(mode == "approved_procedural_exception" and policy_valid),
                     benchmark_contamination_status=("NOT VERIFIED" if checks["benchmark_contamination_unverified"] else "UNEXPECTED"),
                     actual_fine_tuning_executed=actual_fine_tuning_executed,
                     pretrained_parameter_updates=pretrained_parameter_updates)
    result["fine_tuned_model_status"] = (
        "NOT CREATED" if fine_tuned_model_created is False else "UNEXPECTED MODEL REPORTED"
    )
    result["fine_tuned_model_integrity"] = (
        "NOT APPLICABLE" if fine_tuned_model_created is False else "NOT VERIFIED"
    )
    result["training_ready"] = False
    return result


def verify_datasets(datasets, expected_digests, expected_counts, strict=True):
    """Recheck the actual ReasoningDataset objects used in Cell 18."""
    checks = {
        "dataset_inventory_exact": set(datasets) == set(expected_digests) == set(expected_counts)
            == {"train", "validation"}
    }
    records = {}
    ids = {}
    for key, dataset in datasets.items():
        checks[f"{key}.expected_digest_valid"] = _valid_digest(expected_digests.get(key))
        checks[f"{key}.identity_matches"] = dataset.dataset_sha256 == expected_digests.get(key)
        checks[f"{key}.contents_verified"] = dataset.verify_integrity() is True
        checks[f"{key}.record_count_matches"] = type(expected_counts.get(key)) is int and len(dataset) == expected_counts[key]
        ids[key] = set(dataset.record_ids)
        checks[f"{key}.record_ids_unique"] = len(ids[key]) == len(dataset)
        checks[f"{key}.supervised_tokens_positive"] = dataset.supervised_tokens > 0
        records[key] = {"sha256": dataset.dataset_sha256, "records": len(dataset),
                        "supervised_tokens": dataset.supervised_tokens}
    checks["train_validation_record_ids_disjoint"] = (
        "train" in ids and "validation" in ids and not ids["train"].intersection(ids["validation"])
    )
    return _report(checks, strict, datasets=records,
                   semantic_leakage_verified=False, benchmark_contamination_verified=False)


@contextmanager
def _preserve_rng():
    """Do not initialize CUDA solely to audit a CPU model."""
    import torch
    device = "cuda" if torch.cuda.is_initialized() else "cpu"
    before = training._capture_rng(device)
    result = {}
    try:
        yield result
    finally:
        after = training._capture_rng(device)
        result.update({
            "python_rng_preserved": before["python"] == after["python"],
            "numpy_rng_preserved": before["numpy"] == after["numpy"],
            "torch_cpu_rng_preserved": torch.equal(before["torch_cpu"], after["torch_cpu"]),
            "torch_cuda_rng_preserved": len(before["torch_cuda"]) == len(after["torch_cuda"])
                and all(torch.equal(a, b) for a, b in zip(before["torch_cuda"], after["torch_cuda"])),
        })
        if not all(result.values()):
            training._restore_rng(before, device)


def _tensor_digest(tensors):
    """Independent snapshot including non-persistent buffers."""
    h = hashlib.sha256()
    for name, tensor in sorted(tensors):
        value = tensor.detach().cpu().contiguous()
        h.update(json.dumps({"name": name, "shape": list(value.shape),
                             "dtype": str(value.dtype)}, sort_keys=True).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def _expected_position_buffer(model, config):
    import torch
    d, length = config["d_model"], config["max_len"]
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    divisor = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    result = torch.zeros(length, d, dtype=torch.float32)
    result[:, 0::2] = torch.sin(positions * divisor)
    result[:, 1::2] = torch.cos(positions * divisor[:result[:, 1::2].shape[1]])
    return result.unsqueeze(0)


def _forward_checks(model, config, *, atol=1e-5, rtol=1e-5):
    """Check actual forward behavior, including an internal masked key perturbation."""
    import torch
    from .. import model as architecture

    valid = [i for i in range(config["vocab_size"]) if i != config["pad_id"]][:6]
    if len(valid) < 6 or config["max_len"] < 6:
        raise ValueError("Forward probe requires six non-padding IDs and context length >= 6.")
    a, b, c, d, e, f = valid
    pad = config["pad_id"]
    x = torch.tensor([[a, b, c, d, e, f]], dtype=torch.long)
    future = torch.tensor([[a, b, c, f, a, b]], dtype=torch.long)
    internal = torch.tensor([[a, pad, b, c, pad, d]], dtype=torch.long)
    right = torch.tensor([[a, b, c, pad, pad, pad]], dtype=torch.long)
    expected_mask = torch.tensor(
        [[[[j <= i and token != pad for j, token in enumerate(internal[0].tolist())]
           for i in range(6)]]], dtype=torch.bool
    )
    checks = {}
    captured = []
    handles = []
    def observe(block, args):
        captured.append(args[1].detach().clone())
    try:
        for block in model.blocks:
            handles.append(block.register_forward_pre_hook(observe))
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
            internal_logits = model(internal)
    finally:
        for handle in handles:
            handle.remove()
    checks["decoder_mask_boolean_shape_and_values"] = (
        torch.equal(architecture.make_decoder_mask(internal, pad), expected_mask)
    )
    checks["padding_mask_values"] = torch.equal(
        architecture.make_pad_mask(internal, pad), (internal != pad).view(1, 1, 1, 6)
    )
    causal_expected = torch.tensor([[[[j <= i for j in range(6)] for i in range(6)]]])
    checks["causal_mask_values"] = torch.equal(
        architecture.make_causal_mask(6, torch.device("cpu")), causal_expected
    )
    checks["all_decoder_blocks_receive_correct_mask"] = (
        len(captured) == config["n_layers"] and all(torch.equal(mask, expected_mask) for mask in captured)
    )
    def perturb_masked_embedding(module, args, output):
        modified = output.clone()
        # A non-uniform perturbation cannot disappear under LayerNorm as a
        # constant channel-wise offset could.
        offset = torch.arange(output.shape[-1], dtype=output.dtype,
                              device=output.device) * 3.0
        modified[internal == pad] += offset
        return modified
    with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
        first = model(x)
        second = model(x)
        changed_future = model(future)
        padded = model(right)
        short = model(x[:, :3])
        handle = model.token_embedding.register_forward_hook(perturb_masked_embedding)
        try:
            perturbed = model(internal)
        finally:
            handle.remove()
    tensors = (first, second, changed_future, padded, short, internal_logits, perturbed)
    checks["forward_output_shapes"] = (
        all(t.shape == (1, 6, config["vocab_size"]) for t in
            (first, second, changed_future, padded, internal_logits, perturbed))
        and short.shape == (1, 3, config["vocab_size"])
    )
    checks["forward_fp32"] = all(t.dtype == torch.float32 for t in tensors)
    checks["forward_finite"] = all(bool(t.isfinite().all()) for t in tensors)
    checks["forward_gradient_free"] = all(not t.requires_grad for t in tensors)
    checks["repeated_forward_exact"] = torch.equal(first, second)
    checks["causal_prefix_invariance"] = torch.allclose(first[:, :3], changed_future[:, :3], atol=atol, rtol=rtol)
    checks["right_padding_prefix_invariance"] = torch.allclose(short, padded[:, :3], atol=atol, rtol=rtol)
    keep = internal != pad
    checks["internal_padding_key_isolation"] = torch.allclose(
        internal_logits[keep], perturbed[keep], atol=atol, rtol=rtol
    )
    def diff(left, right):
        maximum = float((left - right).abs().max())
        return maximum if math.isfinite(maximum) else None
    return checks, {
        "atol": atol, "rtol": rtol, "probe_device": "cpu",
        "repeated_max_abs_difference": diff(first, second),
        "causal_max_abs_difference": diff(first[:, :3], changed_future[:, :3]),
        "right_padding_max_abs_difference": diff(short, padded[:, :3]),
        "internal_padding_max_abs_difference": diff(internal_logits[keep], perturbed[keep]),
    }


def verify_model_integrity(model, expected_config, expected_model_sha256, *,
                           expected_parameters=None, expected_state_entries=None,
                           strict=True, atol=1e-5, rtol=1e-5):
    """Audit a frozen CPU FP32 model without setting mode or changing parameters."""
    import torch
    from ..model import DecoderOnlyTransformer
    from ..checkpoint import compute_model_state_sha256

    config = _config_dict(expected_config)
    theoretical_count = expected_parameter_count(config)
    expected_parameters = theoretical_count if expected_parameters is None else expected_parameters
    expected_state_entries = (16 * config["n_layers"] + 4
                              if expected_state_entries is None else expected_state_entries)
    if not isinstance(model, DecoderOnlyTransformer):
        return _report({"decoder_only_transformer_type": False}, strict)
    params = list(model.parameters())
    buffers = list(model.named_buffers())
    state = model.state_dict()
    actual_config = _config_dict(model.config)
    count = sum(p.numel() for p in params)
    def safe_fingerprint(function):
        try:
            return function()
        except (TypeError, RuntimeError, ValueError):
            return None

    before_state = safe_fingerprint(lambda: compute_model_state_sha256(model))
    before_buffers = safe_fingerprint(lambda: _tensor_digest(buffers))
    before_modes = tuple((name, child.training) for name, child in model.named_modules())
    before_flags = tuple(p.requires_grad for p in params)
    before_aliases = training._parameter_aliases(model)
    checks = {
        "decoder_only_transformer_type": True,
        "model_config_matches": actual_config == config,
        "parameter_count_matches": count == expected_parameters == theoretical_count,
        "state_entry_count_matches": len(state) == expected_state_entries,
        "expected_model_digest_valid": _valid_digest(expected_model_sha256),
        "historical_state_matches": before_state is not None and before_state == expected_model_sha256,
        "buffer_fingerprint_available": before_buffers is not None,
        "all_parameters_cpu": bool(params) and all(p.device.type == "cpu" for p in params),
        "all_parameters_fp32": all(p.dtype == torch.float32 for p in params),
        "parameters_finite": all(bool(p.isfinite().all()) for p in params),
        "buffers_finite": all(bool(t.isfinite().all()) for _, t in buffers),
        "buffers_cpu_fp32": all(t.device.type == "cpu" and t.dtype == torch.float32 for _, t in buffers),
        "all_modules_eval": all(not mode for _, mode in before_modes),
        "all_parameters_frozen": all(not p.requires_grad for p in params),
        "no_parameter_gradients": all(p.grad is None for p in params),
        "decoder_block_count": len(model.blocks) == config["n_layers"],
    }
    embedding = model.token_embedding.embedding.weight
    head = model.lm_head.weight
    checks.update({
        "weight_tying_identity": embedding is head,
        "weight_tying_storage": embedding.data_ptr() == head.data_ptr(),
        "embedding_and_head_shape": tuple(embedding.shape) == tuple(head.shape) == (config["vocab_size"], config["d_model"]),
        "head_bias_disabled": model.lm_head.bias is None,
        "embedding_scale_matches": model.token_embedding.scale == math.sqrt(config["d_model"]),
        "block_dimensions_match": all(
            block.self_attn.n_heads == config["n_heads"]
            and block.self_attn.d_model == config["d_model"]
            and block.self_attn.d_head == config["d_model"] // config["n_heads"]
            and block.ff.net[0].out_features == config["d_ff"]
            and block.self_attn.dropout_p == config["dropout"]
            for block in model.blocks
        ),
        "dropout_configuration_matches": all(
            module.p == config["dropout"] for module in model.modules()
            if isinstance(module, torch.nn.Dropout)
        ),
        "positional_encoding_nonpersistent": "positional_encoding.pe" not in state,
    })
    position = model.positional_encoding.pe
    expected_position = _expected_position_buffer(model, config)
    checks["positional_encoding_shape"] = tuple(position.shape) == tuple(expected_position.shape)
    checks["positional_encoding_values"] = (
        checks["positional_encoding_shape"] and torch.allclose(position.detach().cpu(),
                                                                expected_position, atol=1e-6, rtol=1e-6)
    )
    forward = {"status": "NOT RUN"}
    with _preserve_rng() as rng_checks:
        if all(checks.values()):
            try:
                observed, forward = _forward_checks(model, config, atol=atol, rtol=rtol)
                checks.update(observed)
                forward["status"] = "COMPLETED"
            except (RuntimeError, ValueError, TypeError, IndexError) as exc:
                checks["forward_execution_succeeded"] = False
                forward = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
        else:
            checks["forward_prerequisites_satisfied"] = False
    checks.update(rng_checks)
    after_state = safe_fingerprint(lambda: compute_model_state_sha256(model))
    after_buffers = safe_fingerprint(lambda: _tensor_digest(list(model.named_buffers())))
    checks.update({
        "model_state_preserved": before_state is not None and before_state == after_state,
        "all_buffers_preserved": before_buffers is not None and before_buffers == after_buffers,
        "module_modes_preserved": before_modes == tuple((n, m.training) for n, m in model.named_modules()),
        "requires_grad_preserved": before_flags == tuple(p.requires_grad for p in model.parameters()),
        "parameter_aliases_preserved": before_aliases == training._parameter_aliases(model),
        "gradients_remain_absent": all(p.grad is None for p in model.parameters()),
    })
    return _report(checks, strict, actual_config=actual_config,
                   parameter_count=count, state_entries=len(state),
                   model_sha256_before=before_state, model_sha256_after=after_state,
                   buffers_sha256_before=before_buffers, buffers_sha256_after=after_buffers,
                   forward=forward)


def verify_tokenizer_integrity(tokenizer, tokenizer_path, expected_file_sha256,
                               expected_state_sha256, expected_config,
                               expected_special_tokens=None, *, probe_text="What is 2 + 3?",
                               strict=True):
    """Verify the live tokenizer and compare it against the original file."""
    from .. import tokenizer as api

    config = _config_dict(expected_config)
    specials = dict(ORIGINAL_SPECIAL_TOKENS if expected_special_tokens is None else expected_special_tokens)
    file_report = verify_artifacts({"tokenizer": tokenizer_path}, {"tokenizer": expected_file_sha256}, strict=False)
    before = api.calculate_tokenizer_state_sha256(tokenizer)
    checks = {
        "tokenizer_file_identity": file_report["passed"],
        "tokenizer_state_identity": _valid_digest(expected_state_sha256) and before == expected_state_sha256,
        "padding_id_matches_model": specials.get("[PAD]") == config["pad_id"],
    }
    configuration = api.inspect_tokenizer_configuration(tokenizer)
    checks.update({
        "bpe_model": configuration["model_type"] == "BPE",
        "tokenizer_dropout_disabled": configuration["model_dropout"] in (None, 0.0),
        "tokenizer_padding_disabled": configuration["padding"] is None,
        "tokenizer_truncation_disabled": configuration["truncation"] is None,
    })
    for group, result in (
        ("vocabulary", api.verify_vocabulary(tokenizer, config["vocab_size"])),
        ("special_tokens", api.verify_special_tokens(tokenizer, specials)),
    ):
        checks.update({f"{group}.{k}": v for k, v in result["checks"].items()})
    ids = tokenizer.encode(probe_text, add_special_tokens=False).ids
    checks["probe_ids_nonempty_and_in_range"] = bool(ids) and all(0 <= i < config["vocab_size"] for i in ids)
    checks["probe_tokenization_deterministic"] = ids == tokenizer.encode(probe_text, add_special_tokens=False).ids
    if file_report["passed"]:
        reference = api.load_tokenizer(tokenizer_path, expected_sha256=expected_file_sha256)
        checks["live_tokenizer_matches_verified_file"] = api.calculate_tokenizer_state_sha256(reference) == before
    else:
        checks["live_tokenizer_matches_verified_file"] = False
    after = api.calculate_tokenizer_state_sha256(tokenizer)
    checks["tokenizer_state_preserved"] = before == after
    checks["tokenizer_file_preserved"] = verify_artifacts(
        {"tokenizer": tokenizer_path}, {"tokenizer": expected_file_sha256}, strict=False
    )["passed"]
    return _report(checks, strict, tokenizer_state_sha256_before=before,
                   tokenizer_state_sha256_after=after, probe_token_count=len(ids))


def verify_original_model(model, tokenizer, *, checkpoint_path, tokenizer_path,
                          expected_tokenizer_state_sha256=ORIGINAL_TOKENIZER_STATE_SHA256,
                          strict=True):
    """Final original-model audit against the historical experiment identities."""
    artifacts = verify_artifacts(
        {"base_checkpoint": checkpoint_path, "tokenizer": tokenizer_path},
        {"base_checkpoint": ORIGINAL_CHECKPOINT_SHA256, "tokenizer": ORIGINAL_TOKENIZER_SHA256},
        expected_sizes={"base_checkpoint": ORIGINAL_CHECKPOINT_SIZE}, strict=False,
    )
    model_report = verify_model_integrity(
        model, ORIGINAL_MODEL_CONFIG, ORIGINAL_MODEL_SHA256,
        expected_parameters=ORIGINAL_PARAMETER_COUNT, expected_state_entries=ORIGINAL_STATE_ENTRIES,
        strict=False,
    )
    tokenizer_report = verify_tokenizer_integrity(
        tokenizer, tokenizer_path, ORIGINAL_TOKENIZER_SHA256, expected_tokenizer_state_sha256,
        ORIGINAL_MODEL_CONFIG, strict=False,
    )
    after = verify_artifacts(
        {"base_checkpoint": checkpoint_path, "tokenizer": tokenizer_path},
        {"base_checkpoint": ORIGINAL_CHECKPOINT_SHA256, "tokenizer": ORIGINAL_TOKENIZER_SHA256},
        expected_sizes={"base_checkpoint": ORIGINAL_CHECKPOINT_SIZE}, strict=False,
    )
    import torch
    checks = {
        "strict_deterministic_algorithms_enabled": (
            torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "original_artifacts_verified": artifacts["passed"],
        "original_model_verified": model_report["passed"],
        "original_tokenizer_verified": tokenizer_report["passed"],
        "original_artifacts_preserved": after["passed"] and artifacts["fingerprints"] == after["fingerprints"],
    }
    return _report(checks, strict, original_model_status="VERIFIED" if all(checks.values()) else "FAILED",
                   artifacts=artifacts, model=model_report, tokenizer=tokenizer_report,
                   artifacts_after=after)


def _synthetic_authorization():
    return {
        "fine_tuning_requested": False,
        "dataset_integrity_verified": True,
        "dataset_split_verified": True,
        "dataset_preparation_complete": False,
        "benchmark_contamination_requirement_satisfied": False,
        "benchmark_contamination_verified": False,
        "require_contamination_verification": True,
        "allow_contamination_policy_override": False,
        "cuda_requirement_satisfied": False,
        "base_checkpoint_protection_enabled": True,
        "strict_integrity_checks_enabled": True,
    }


def _synthetic_exception_authorization():
    evidence = {
        "policy_version": "1.1.0", "scope": "internally_generated_procedural_dataset_only",
        "approved": True, "eligible": True, "requirements_satisfied": True,
        "dataset_provenance": {"generation_method": "procedural", "external_datasets_used": False,
                               "external_teacher_models_used": False, "external_questions_copied": False},
        "llm_generated_examples_used": False, "independent_answer_validation_passed": True,
        "deduplication_passed": True, "split_isolation_passed": True,
        "allowed_external_licenses": ["cc0-1.0", "public-domain"],
        "reference_downloads_performed": False, "screening_performed": False,
        "exact_matches": None, "normalized_matches": None, "near_duplicate_matches": None,
        "allow_training_with_detected_contamination": False, "allow_contamination_free_claims": False,
        "scientific_limitations": ["Benchmark screening was not performed."],
    }
    for key in ("policy_amendment_sha256", "eligibility_report_sha256", "authorization_report_sha256",
                "fine_tuning_config_sha256", "train_dataset_sha256", "validation_dataset_sha256"):
        evidence[key] = "a" * 64
    exception = dict(_synthetic_authorization(), dataset_preparation_complete=True,
                     benchmark_contamination_requirement_satisfied=True, authorization_mode="approved_procedural_exception",
                     benchmark_contamination_verified=False, procedural_exception_evidence=evidence)
    return exception


def _boundary_fixture(authorization, **changes):
    args = {
        "actual_fine_tuning_executed": False, "pretrained_parameter_updates": 0,
        "fine_tuned_model_created": False, "production_checkpoint_snapshot": {},
    }
    args.update(changes)
    return verify_training_boundary(authorization, "cpu", **args, strict=False)


def run_configuration_tests(strict=True):
    """Execute pure Python integrity and policy tests without importing torch."""
    checks = {}
    checks["historical_parameter_count_formula"] = expected_parameter_count(ORIGINAL_MODEL_CONFIG) == ORIGINAL_PARAMETER_COUNT
    checks["historical_state_entry_formula"] = 16 * ORIGINAL_MODEL_CONFIG["n_layers"] + 4 == ORIGINAL_STATE_ENTRIES
    checks["historical_digest_format"] = all(_valid_digest(value) for value in (
        ORIGINAL_MODEL_SHA256, ORIGINAL_CHECKPOINT_SHA256, ORIGINAL_TOKENIZER_SHA256,
        ORIGINAL_TOKENIZER_STATE_SHA256
    ))
    try:
        expected_parameter_count(dict(ORIGINAL_MODEL_CONFIG, n_heads=7))
    except ValueError:
        checks["invalid_head_count_rejected"] = True
    else:
        checks["invalid_head_count_rejected"] = False
    try:
        expected_parameter_count(dict(ORIGINAL_MODEL_CONFIG, pad_id=-1))
    except ValueError:
        checks["invalid_padding_id_rejected"] = True
    else:
        checks["invalid_padding_id_rejected"] = False
    authorization = _synthetic_authorization()
    status = _boundary_fixture(authorization)
    checks["blocked_training_boundary_valid"] = status["passed"]
    checks["nonexistent_fine_tuned_model_reported"] = (
        status["fine_tuned_model_status"] == "NOT CREATED"
        and status["fine_tuned_model_integrity"] == "NOT APPLICABLE"
    )
    checks["licensing_override_rejected"] = not _boundary_fixture(
        dict(authorization, allow_contamination_policy_override=True)
    )["passed"]
    checks["disabled_contamination_requirement_rejected"] = not _boundary_fixture(
        dict(authorization, require_contamination_verification=False)
    )["passed"]
    checks["missing_contamination_evidence_rejected"] = not _boundary_fixture(
        {k: v for k, v in authorization.items() if k != "benchmark_contamination_verified"}
    )["passed"]
    checks["actual_training_rejected"] = not _boundary_fixture(
        authorization, actual_fine_tuning_executed=True
    )["passed"]
    checks["parameter_updates_rejected"] = not _boundary_fixture(
        authorization, pretrained_parameter_updates=1
    )["passed"]
    checks["unexpected_fine_tuned_model_rejected"] = not _boundary_fixture(
        authorization, fine_tuned_model_created=True
    )["passed"]
    checks["unexpected_production_checkpoint_rejected"] = not _boundary_fixture(
        authorization, production_checkpoint_snapshot={"unexpected.pt": {}}
    )["passed"]
    exception = _synthetic_exception_authorization()
    exception_status = _boundary_fixture(exception)
    checks["approved_exception_boundary_valid"] = (
        exception_status["passed"] and exception_status["procedural_exception_verified"]
        and exception_status["benchmark_contamination_status"] == "NOT VERIFIED"
        and exception_status["authorization_report"]["authorized"] is False)
    invalid = deepcopy(exception)
    invalid["procedural_exception_evidence"]["eligible"] = False
    checks["ineligible_exception_rejected"] = not _boundary_fixture(invalid)["passed"]
    checks["detected_contamination_rejected"] = not _boundary_fixture(
        dict(exception, detected_contamination=True))["passed"]
    class DatasetFixture:
        def __init__(self, values):
            self.values = list(values)
            self.dataset_sha256 = _canonical_digest(self.values)
            self.record_ids = tuple(values)
            self.supervised_tokens = len(values)
        def __len__(self):
            return len(self.values)
        def verify_integrity(self):
            return _canonical_digest(self.values) == self.dataset_sha256

    datasets = {"train": DatasetFixture(["a", "b"]), "validation": DatasetFixture(["c"])}
    digests = {k: v.dataset_sha256 for k, v in datasets.items()}
    counts = {"train": 2, "validation": 1}
    checks["dataset_fingerprint_valid"] = verify_datasets(datasets, digests, counts)["passed"]
    datasets["train"].values[0] = "tampered"
    checks["dataset_mutation_detected"] = not verify_datasets(datasets, digests, counts, strict=False)["passed"]
    datasets = {"train": DatasetFixture(["a", "b"]), "validation": DatasetFixture(["a"])}
    checks["overlapping_dataset_ids_rejected"] = not verify_datasets(
        datasets, {k: v.dataset_sha256 for k, v in datasets.items()}, counts, strict=False
    )["passed"]
    with tempfile.TemporaryDirectory(prefix="reasoning-integrity-config-") as name:
        folder = Path(name)
        artifact = folder / "fixture.json"
        artifact.write_bytes(b"synthetic integrity fixture")
        expected = hashlib.sha256(b"synthetic integrity fixture").hexdigest()
        paths = {"fixture": artifact}
        checks["file_identity_verified"] = verify_artifacts(
            paths, {"fixture": expected}, expected_sizes={"fixture": artifact.stat().st_size}
        )["passed"]
        checks["wrong_file_size_rejected"] = not verify_artifacts(
            paths, {"fixture": expected}, expected_sizes={"fixture": -1}, strict=False
        )["passed"]
        checks["wrong_file_digest_rejected"] = not verify_artifacts(
            paths, {"fixture": "0" * 64}, strict=False
        )["passed"]
        checks["missing_expected_digest_rejected"] = not verify_artifacts(paths, {}, strict=False)["passed"]
        checks["missing_file_rejected"] = not verify_artifacts(
            {"missing": folder / "missing"}, {"missing": expected}, strict=False
        )["passed"]
        empty = folder / "checkpoints"
        empty.mkdir()
        checks["empty_checkpoint_snapshot"] = snapshot_checkpoint_directory(empty) == {}
        (empty / "fixture.pt").write_bytes(b"not a model")
        checks["unexpected_checkpoint_snapshot_detected"] = len(snapshot_checkpoint_directory(empty)) == 1
        artifact.write_bytes(b"changed fixture")
        checks["artifact_mutation_detected"] = not verify_artifacts(paths, {"fixture": expected}, strict=False)["passed"]
        link = folder / "link.json"
        link.symlink_to(artifact)
        checks["symlink_artifact_rejected"] = not verify_artifacts(
            {"link": link}, {"link": expected}, strict=False
        )["passed"]
    return _report(checks, strict, synthetic_only=True, pretrained_parameter_updates=0)


def run_self_tests(seed=42, strict=True):
    """Run positive and negative tests on an isolated tiny Transformer/tokenizer."""
    import torch
    from tokenizers import Tokenizer, models
    from .. import model as architecture
    from .. import tokenizer as tokenizer_api
    from ..checkpoint import compute_model_state_sha256

    checks = dict(run_configuration_tests()["checks"])
    outer = training._capture_rng("cuda" if torch.cuda.is_initialized() else "cpu")
    rng_device = "cuda" if torch.cuda.is_initialized() else "cpu"
    try:
        training._seed(seed, "cpu")
        config = architecture.GPTConfig(vocab_size=10, d_model=16, n_heads=4,
                                        n_layers=2, d_ff=32, dropout=0.1,
                                        max_len=16, pad_id=0)
        cfg = asdict(config)
        base = architecture.DecoderOnlyTransformer(config).eval().requires_grad_(False)
        sha = compute_model_state_sha256(base)
        good = verify_model_integrity(base, cfg, sha, strict=False)
        checks.update({f"synthetic_model.{name}": value for name, value in good["checks"].items()})
        checks["synthetic_parameter_formula_matches"] = good["parameter_count"] == expected_parameter_count(cfg)
        checks["synthetic_state_preserved"] = compute_model_state_sha256(base) == sha

        wrong = verify_model_integrity(base, cfg, "0" * 64, strict=False)
        checks["wrong_model_fingerprint_rejected"] = not wrong["passed"] and not wrong["checks"]["historical_state_matches"]
        changed = deepcopy(base)
        with torch.no_grad():
            changed.final_norm.weight[0] += 1.0
        bad = verify_model_integrity(changed, cfg, sha, strict=False)
        checks["parameter_mutation_detected"] = not bad["checks"]["historical_state_matches"]
        untied = deepcopy(base)
        untied.lm_head.weight = torch.nn.Parameter(untied.lm_head.weight.detach().clone(), requires_grad=False)
        bad = verify_model_integrity(untied, cfg, sha, strict=False)
        checks["untied_weights_detected_even_with_same_state_hash"] = (
            not bad["checks"]["weight_tying_identity"] and bad["checks"]["historical_state_matches"]
        )
        changed_buffer = deepcopy(base)
        with torch.no_grad():
            changed_buffer.positional_encoding.pe[0, 0, 0] += 1.0
        bad = verify_model_integrity(changed_buffer, cfg, sha, strict=False)
        checks["nonpersistent_buffer_mutation_detected"] = (
            not bad["checks"]["positional_encoding_values"] and bad["checks"]["historical_state_matches"]
        )
        active = deepcopy(base).train()
        bad = verify_model_integrity(active, cfg, sha, strict=False)
        checks["training_mode_detected_without_changing_mode"] = not bad["checks"]["all_modules_eval"] and active.training
        unfrozen = deepcopy(base).requires_grad_(True)
        bad = verify_model_integrity(unfrozen, cfg, sha, strict=False)
        checks["unfrozen_parameters_detected"] = not bad["checks"]["all_parameters_frozen"]
        poisoned = deepcopy(base)
        with torch.no_grad():
            poisoned.final_norm.weight[0] = float("nan")
        bad = verify_model_integrity(poisoned, cfg, sha, strict=False)
        checks["nonfinite_parameters_detected"] = not bad["checks"]["parameters_finite"]

        class FutureLeak(architecture.DecoderOnlyTransformer):
            def forward(self, input_ids):
                return super().forward(input_ids) + input_ids[:, -1:].unsqueeze(-1).float()

        leaky = FutureLeak(config).eval().requires_grad_(False)
        leaky.load_state_dict(base.state_dict())
        bad = verify_model_integrity(leaky, cfg, sha, strict=False)
        checks["future_token_leak_detected"] = not bad["checks"]["causal_prefix_invariance"]

        class PaddingLeak(architecture.DecoderOnlyTransformer):
            def forward(self, input_ids):
                mask = architecture.make_causal_mask(input_ids.size(1), input_ids.device)
                x = self.positional_encoding(self.token_embedding(input_ids))
                for block in self.blocks:
                    x = block(x, mask)
                return self.lm_head(self.final_norm(x))

        leaky_padding = PaddingLeak(config).eval().requires_grad_(False)
        leaky_padding.load_state_dict(base.state_dict())
        bad = verify_model_integrity(leaky_padding, cfg, sha, strict=False)
        checks["padding_mask_omission_detected"] = not bad["checks"]["all_decoder_blocks_receive_correct_mask"]
        checks["internal_padding_leak_detected"] = not bad["checks"]["internal_padding_key_isolation"]

        with tempfile.TemporaryDirectory(prefix="reasoning-integrity-tokenizer-") as name:
            path = Path(name) / "tokenizer.json"
            vocab = dict(ORIGINAL_SPECIAL_TOKENS)
            vocab.update({token: i for i, token in enumerate("abcdef", 4)})
            tiny = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
            tiny.add_special_tokens(list(ORIGINAL_SPECIAL_TOKENS))
            tiny.save(str(path))
            file_sha = compute_file_sha256(path)
            state_sha = tokenizer_api.calculate_tokenizer_state_sha256(tiny)
            result = verify_tokenizer_integrity(tiny, path, file_sha, state_sha, cfg,
                                                probe_text="abc", strict=False)
            checks.update({f"synthetic_tokenizer.{key}": value for key, value in result["checks"].items()})
            bad = verify_tokenizer_integrity(tiny, path, file_sha, "0" * 64, cfg,
                                             probe_text="abc", strict=False)
            checks["wrong_tokenizer_state_detected"] = not bad["checks"]["tokenizer_state_identity"]
            bad = verify_tokenizer_integrity(tiny, path, file_sha, state_sha, dict(cfg, pad_id=1),
                                             probe_text="abc", strict=False)
            checks["tokenizer_padding_mismatch_detected"] = not bad["checks"]["padding_id_matches_model"]
        checks["synthetic_base_final_state_preserved"] = compute_model_state_sha256(base) == sha
    finally:
        training._restore_rng(outer, rng_device)
    current = training._capture_rng(rng_device)
    checks["self_test_python_rng_preserved"] = current["python"] == outer["python"]
    checks["self_test_numpy_rng_preserved"] = current["numpy"] == outer["numpy"]
    checks["self_test_torch_cpu_rng_preserved"] = torch.equal(current["torch_cpu"], outer["torch_cpu"])
    checks["self_test_torch_cuda_rng_preserved"] = (
        len(current["torch_cuda"]) == len(outer["torch_cuda"])
        and all(torch.equal(a, b) for a, b in zip(current["torch_cuda"], outer["torch_cuda"]))
    )
    return _report(checks, strict, synthetic_only=True, pretrained_parameter_updates=0)


def get_module_metadata():
    return {
        "module_version": MODULE_VERSION,
        "original_model_parameter_count": ORIGINAL_PARAMETER_COUNT,
        "original_model_state_entries": ORIGINAL_STATE_ENTRIES,
        "verification_precision": "fp32",
        "verification_device": "cpu",
        "nonpersistent_buffer_verification": True,
        "internal_padding_key_isolation": True,
        "checkpoint_schema_version": reasoning_checkpoint.CHECKPOINT_SCHEMA_VERSION,
        "training_authorization_owned_by": "training.py",
        "mandatory_contamination_policy_preserved": True,
        "scoped_procedural_exception_supported": True,
        "default_contamination_verification_required": True,
        "fine_tuned_model_verification": "NOT APPLICABLE WITHOUT A FINE-TUNED MODEL",
        "synthetic_self_tests_only": True,
    }


# References --> ChatGPT
