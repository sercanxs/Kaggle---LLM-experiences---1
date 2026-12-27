"""Immutable reasoning fine-tuning checkpoints and training statistics.

This module stores Cell 20 payloads without changing their schema. It never
loads the pretrained checkpoint, creates a training optimizer for a real
model, grants training authorization, or changes the contamination policy.
Use a dedicated local POSIX filesystem directory for each training run.

SHA-256 detects corruption, not malicious replacement of both a file and
its manifest. Resume only from trusted manifests and independently verified
source identities. Tensor payloads are loaded with weights_only=True.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
import uuid

from . import training

MODULE_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = training.CHECKPOINT_SCHEMA_VERSION

_SOURCE_KEYS = (
    "base_model_state_sha256", "base_checkpoint_sha256", "tokenizer_sha256",
    "train_dataset_sha256", "validation_dataset_sha256",
    "fine_tuning_config_sha256",
)
_VERSION_PATTERN = re.compile(r"epoch_[0-9]{6}_[0-9a-f]{32}")
_ROLES = ("latest", "best", "final")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _report(checks):
    checks = {key: bool(value) for key, value in checks.items()}
    failed = [key for key, value in checks.items() if not value]
    return {
        "checks": checks, "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": failed, "passed": not failed,
    }


def _json_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def compute_file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_info(path):
    return {"size_bytes": path.stat().st_size, "sha256": compute_file_sha256(path)}


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json(path, value):
    with path.open("xb") as stream:
        stream.write(_json_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path, value):
    """Replace one mutable pointer file atomically on the same filesystem."""
    fd, name = tempfile.mkstemp(prefix=".index-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_json_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _read_json(path):
    _require(path.is_file() and not path.is_symlink(), "Missing or unsafe JSON file.")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_file(path):
    _require(path.is_file() and not path.is_symlink(), "Missing or unsafe artifact: " + path.name)
    return path


def _scalar(value):
    return type(value) in (int, float) and math.isfinite(value)


def _positive_int(value):
    return type(value) is int and value > 0


def _same_number(a, b):
    return _scalar(a) and _scalar(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _identity_for_plan(source_identity, plan):
    training.validate_training_plan(plan)
    _require(isinstance(source_identity, Mapping), "Source identity must be a mapping.")
    identity = deepcopy(dict(source_identity))
    for name in _SOURCE_KEYS:
        _require(_valid_digest(identity.get(name)), "Missing or invalid identity: " + name)
    plan_sha = _digest(asdict(plan))
    _require(identity.get("training_plan_sha256", plan_sha) == plan_sha,
             "Training plan digest mismatch.")
    identity["training_plan_sha256"] = plan_sha
    _json_bytes(identity)
    return identity


def _validate_metrics(metrics, samples, batches):
    _require(isinstance(metrics, Mapping), "Missing training metrics.")
    tokens = metrics.get("supervised_tokens")
    loss_sum = metrics.get("loss_sum")
    loss = metrics.get("loss")
    _require(_positive_int(tokens) and _scalar(loss_sum) and loss_sum >= 0,
             "Invalid supervised token or loss accounting.")
    _require(_same_number(loss, loss_sum / tokens), "Token-weighted loss mismatch.")
    expected_ppl = math.exp(loss) if loss < 709 else None
    _require((expected_ppl is None and metrics.get("perplexity") is None)
             or _same_number(metrics.get("perplexity"), expected_ppl),
             "Perplexity mismatch.")
    _require(type(metrics.get("examples")) is int and metrics["examples"] == samples
             and type(metrics.get("micro_batches")) is int and metrics["micro_batches"] == batches,
             "Dataset coverage mismatch.")


def validate_history(history, plan, completed_epochs):
    """Validate actual Cell 20 history and exact cumulative update accounting."""
    training.validate_training_plan(plan)
    _require(type(completed_epochs) is int and 0 <= completed_epochs <= plan.epochs,
             "Invalid completed epoch count.")
    _require(isinstance(history, Mapping) and isinstance(history.get("epochs"), list)
             and len(history["epochs"]) == completed_epochs, "Invalid history length.")
    _validate_metrics(history.get("baseline_validation"), plan.validation_samples,
                      plan.validation_micro_batches_per_epoch)
    previous_step = 0
    for index, epoch in enumerate(history["epochs"], 1):
        _require(type(epoch.get("epoch")) is int and epoch["epoch"] == index,
                 "History epoch order mismatch.")
        _require(_valid_digest(epoch.get("sampler_order_sha256")), "Missing sampler fingerprint.")
        train, validation = epoch["train"], epoch["validation"]
        _validate_metrics(train, plan.train_samples, plan.train_micro_batches_per_epoch)
        _validate_metrics(validation, plan.validation_samples, plan.validation_micro_batches_per_epoch)
        updates = train.get("updates")
        _require(isinstance(updates, list) and len(updates) == plan.optimizer_steps_per_epoch
                 and train.get("optimizer_updates") == len(updates), "Update count mismatch.")
        total_tokens = total_batches = 0
        for item in updates:
            previous_step += 1
            _require(type(item.get("optimizer_step")) is int
                     and item["optimizer_step"] == previous_step, "Optimizer step order mismatch.")
            count = item.get("micro_batches")
            expected_count = min(plan.gradient_accumulation_steps,
                                 plan.train_micro_batches_per_epoch - total_batches)
            _require(_positive_int(count) and count == expected_count,
                     "Accumulation group size mismatch.")
            _require(_positive_int(item.get("supervised_tokens")), "Invalid update token count.")
            lr = item.get("learning_rate")
            before, after = item.get("gradient_norm_before"), item.get("gradient_norm_after")
            _require(_scalar(lr) and 0 <= lr <= plan.learning_rate * (1 + 1e-9),
                     "Invalid learning rate.")
            _require(_scalar(before) and _scalar(after) and before >= 0 and after >= 0
                     and after <= before + 1e-6 and after <= plan.max_grad_norm + 1e-5,
                     "Invalid gradient norm.")
            total_tokens += item["supervised_tokens"]
            total_batches += count
        _require(total_tokens == train["supervised_tokens"]
                 and total_batches == train["micro_batches"], "Update accounting mismatch.")
    _json_bytes(history)
    return True


def build_training_statistics(history, plan):
    """Return actual observed metrics only; no fabricated epoch data."""
    validate_history(history, plan, len(history["epochs"]))
    epochs = []
    updates = []
    for epoch in history["epochs"]:
        train, val = epoch["train"], epoch["validation"]
        epochs.append({
            "epoch": epoch["epoch"], "train_loss": train["loss"],
            "validation_loss": val["loss"],
            "train_perplexity": train["perplexity"], "validation_perplexity": val["perplexity"],
            "train_loss_sum": train["loss_sum"], "validation_loss_sum": val["loss_sum"],
            "train_supervised_tokens": train["supervised_tokens"],
            "validation_supervised_tokens": val["supervised_tokens"],
            "optimizer_updates": train["optimizer_updates"],
        })
        updates.extend({"epoch": epoch["epoch"], **item} for item in train["updates"])
    best = min(epochs, key=lambda row: (row["validation_loss"], row["epoch"])) if epochs else None
    train_tokens = sum(row["train_supervised_tokens"] for row in epochs)
    return {
        "completed_epochs": len(epochs), "planned_epochs": plan.epochs,
        "optimizer_updates": len(updates),
        "training_complete": len(epochs) == plan.epochs,
        "baseline_validation": deepcopy(history["baseline_validation"]),
        "best_epoch": best["epoch"] if best else None,
        "best_validation_loss": best["validation_loss"] if best else None,
        "latest_validation_loss": epochs[-1]["validation_loss"] if epochs else None,
        "aggregate_train_loss": (sum(row["train_loss_sum"] for row in epochs) / train_tokens
                                 if train_tokens else None),
        "epoch_statistics": epochs, "update_statistics": updates,
    }


def _validate_payload_metadata(payload, plan, identity):
    _require(isinstance(payload, Mapping), "Checkpoint must be a mapping.")
    _require(payload.get("checkpoint_type") == "reasoning_fine_tuning"
             and type(payload.get("schema_version")) is int
             and payload["schema_version"] == CHECKPOINT_SCHEMA_VERSION
             and payload.get("module_version") == training.MODULE_VERSION,
             "Unsupported Cell 20 checkpoint format.")
    _require(payload.get("identity") == identity, "Checkpoint source identity mismatch.")
    _require(payload.get("training_plan") == asdict(plan), "Checkpoint training plan mismatch.")
    epoch, step = payload.get("completed_epochs"), payload.get("global_step")
    _require(_positive_int(epoch) and epoch <= plan.epochs
             and type(step) is int and step == epoch * plan.optimizer_steps_per_epoch,
             "Checkpoint must represent a completed epoch.")
    _require(payload.get("device_type") in ("cpu", "cuda"), "Unsupported checkpoint device type.")
    _require(_valid_digest(payload.get("model_state_sha256")), "Invalid model fingerprint.")
    _require(all(isinstance(payload.get(key), Mapping) for key in (
        "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "history", "rng_state"
    )), "Missing checkpoint state.")
    _require(payload["scheduler_state_dict"].get("completed_steps") == step,
             "Scheduler step mismatch.")
    validate_history(payload["history"], plan, epoch)
    return True


def _tensor_state_hash(state):
    """Use the existing pretrained module's exact model fingerprint algorithm."""
    from ..checkpoint import compute_model_state_sha256

    class StateView:
        def state_dict(self):
            return state
    return compute_model_state_sha256(StateView())


def _validate_rng(rng, device_type):
    import numpy as np
    import torch

    _require(set(rng) == {"python", "numpy", "torch_cpu", "torch_cuda"}, "Invalid RNG schema.")
    random.Random().setstate(rng["python"])
    name, keys, position, gaussian, cached = rng["numpy"]
    _require(name == "MT19937" and isinstance(keys, list) and len(keys) == 624
             and all(type(k) is int and 0 <= k < 2**32 for k in keys)
             and type(position) is int and 0 <= position <= 624
             and type(gaussian) is int and gaussian in (0, 1) and _scalar(cached),
             "Invalid NumPy RNG state.")
    np.random.RandomState().set_state(
        (name, np.array(keys, dtype=np.uint32), position, gaussian, cached)
    )
    cpu = rng["torch_cpu"]
    _require(isinstance(cpu, torch.Tensor) and cpu.device.type == "cpu"
             and cpu.dtype == torch.uint8 and cpu.ndim == 1, "Invalid CPU RNG tensor.")
    torch.Generator(device="cpu").set_state(cpu)
    cuda = rng["torch_cuda"]
    _require(isinstance(cuda, list) and (bool(cuda) == (device_type == "cuda")),
             "CUDA RNG state/device mismatch.")
    for tensor in cuda:
        _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                 and tensor.dtype == torch.uint8 and tensor.ndim == 1 and tensor.numel() > 0,
                 "Invalid CUDA RNG tensor.")
    # CUDA topology and actual RNG restoration are validated by Cell 20 on resume.


def validate_checkpoint_payload(payload, plan, source_identity, strict=True):
    """Validate metadata and tensors without restoring any model or global RNG."""
    try:
        identity = _identity_for_plan(source_identity, plan)
        _validate_payload_metadata(payload, plan, identity)
        import torch
        from . import optimization as opt

        state = payload["model_state_dict"]
        _require(bool(state), "Empty model state.")
        for name, tensor in state.items():
            _require(isinstance(name, str) and isinstance(tensor, torch.Tensor)
                     and tensor.device.type == "cpu" and tensor.layout == torch.strided
                     and bool(tensor.isfinite().all()), "Invalid model tensor: " + str(name))
        _require(_tensor_state_hash(state) == payload["model_state_sha256"],
                 "Model state fingerprint mismatch.")
        optimizer = payload["optimizer_state_dict"]
        groups, moments = optimizer.get("param_groups"), optimizer.get("state")
        _require(isinstance(groups, list) and bool(groups) and isinstance(moments, dict),
                 "Invalid optimizer state structure.")
        param_ids = []
        for group in groups:
            _require(tuple(group.get("betas", ())) == plan.betas
                     and group.get("eps") == plan.epsilon
                     and group.get("weight_decay") in (0.0, plan.weight_decay),
                     "AdamW configuration mismatch.")
            param_ids.extend(group["params"])
        _require(len(param_ids) == len(set(param_ids)) and set(param_ids) == set(moments),
                 "AdamW parameter state coverage mismatch.")
        for moment in moments.values():
            _require(isinstance(moment, Mapping) and {"step", "exp_avg", "exp_avg_sq"}.issubset(moment),
                     "Missing AdamW moment.")
            step = moment["step"]
            _require(isinstance(step, torch.Tensor) and step.device.type == "cpu"
                     and step.numel() == 1 and float(step) == payload["global_step"],
                     "AdamW step mismatch.")
            a, b = moment["exp_avg"], moment["exp_avg_sq"]
            _require(all(isinstance(t, torch.Tensor) and t.device.type == "cpu"
                         and t.dtype == torch.float32 and bool(t.isfinite().all()) for t in (a, b))
                     and a.shape == b.shape and bool((b >= 0).all()), "Invalid AdamW moments.")
        for epoch in payload["history"]["epochs"]:
            for item in epoch["train"]["updates"]:
                expected = opt.calculate_learning_rate(
                    update_step=item["optimizer_step"], total_steps=plan.total_optimizer_steps,
                    warmup_steps=plan.warmup_steps, learning_rate=plan.learning_rate,
                    min_learning_rate=plan.min_learning_rate,
                )
                _require(_same_number(item["learning_rate"], expected), "Learning rate schedule mismatch.")
        _validate_rng(payload["rng_state"], payload["device_type"])
        return {"passed": True, "error": None}
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OverflowError) as exc:
        if strict:
            raise
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def _select_roles(entries, planned_epochs):
    if not entries:
        return dict.fromkeys(_ROLES)
    latest = entries[-1]
    best = min(entries, key=lambda entry: (entry["validation_loss"], entry["epoch"]))
    return {
        "latest": latest["version"],
        "best": best["version"],
        "final": latest["version"] if latest["epoch"] == planned_epochs else None,
    }


def _write_csv(path, records, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_directory(root, version, writer):
    """Commit a complete immutable version; never overwrite an existing version."""
    _require(_VERSION_PATTERN.fullmatch(version) is not None, "Invalid version name.")
    destination = root / version
    _require(not destination.exists() and not destination.is_symlink(), "Version already exists.")
    stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        writer(stage)
        _fsync_dir(stage)
        _require(not destination.exists(), "Version already exists.")
        os.rename(stage, destination)
        _fsync_dir(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return destination


class CheckpointManager:
    """Single-run checkpoint store; only the index is mutable.

    Use save_checkpoint as execute_fine_tuning's checkpoint_callback.
    The final epoch callback automatically publishes the final role.
    A repeated epoch is rejected rather than overwriting a version.
    """

    def __init__(self, directory, *, plan, source_identity):
        self.plan = plan
        self.identity = _identity_for_plan(source_identity, plan)
        directory = Path(directory).expanduser().absolute()
        _require(not any(p.is_symlink() for p in (directory, *directory.parents)),
                 "Symlink checkpoint paths are unsupported.")
        resolved = directory.resolve()
        _require(resolved != Path(resolved.anchor)
                 and not resolved.is_relative_to(Path("/kaggle/input")),
                 "Checkpoint directory must be a dedicated writable run directory.")
        self.root = resolved
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions = self.root / "versions"
        self.index_path = self.root / "index.json"
        self.lock_path = self.root / ".checkpoint.lock"
        _require(not self.versions.is_symlink(), "Unsafe versions directory.")
        self.versions.mkdir(exist_ok=True)
        with self._lock():
            if not self.index_path.exists():
                _require(not any(self.versions.iterdir()), "Existing versions without an index.")
                _require(set(p.name for p in self.root.iterdir()) <= {"versions", self.lock_path.name},
                         "Checkpoint directory is not dedicated to this store.")
                _atomic_json(self.index_path, self._empty_index())
            self._read_index()

    @contextmanager
    def _lock(self):
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _empty_index(self):
        return {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "identity": deepcopy(self.identity),
            "training_plan_sha256": _digest(asdict(self.plan)),
            "entries": [], "roles": dict.fromkeys(_ROLES),
        }

    def _read_index(self):
        index = _read_json(self.index_path)
        _require(index.get("manifest_schema_version") == MANIFEST_SCHEMA_VERSION
                 and index.get("checkpoint_schema_version") == CHECKPOINT_SCHEMA_VERSION
                 and index.get("identity") == self.identity
                 and index.get("training_plan_sha256") == _digest(asdict(self.plan)),
                 "Checkpoint index identity or schema mismatch.")
        entries = index.get("entries")
        _require(isinstance(entries, list) and len(entries) <= self.plan.epochs,
                 "Invalid checkpoint index.")
        for epoch, entry in enumerate(entries, 1):
            _require(entry.get("epoch") == epoch
                     and entry.get("global_step") == epoch * self.plan.optimizer_steps_per_epoch
                     and isinstance(entry.get("version"), str)
                     and _VERSION_PATTERN.fullmatch(entry["version"]) is not None
                     and entry["version"].startswith(f"epoch_{epoch:06d}_")
                     and _valid_digest(entry.get("manifest_sha256"))
                     and _valid_digest(entry.get("history_sha256"))
                     and _scalar(entry.get("validation_loss")), "Invalid version entry.")
        _require(index.get("roles") == _select_roles(entries, self.plan.epochs),
                 "Checkpoint role index mismatch.")
        return index

    def _verify_entry(self, entry):
        folder = self.versions / entry["version"]
        _require(folder.is_dir() and not folder.is_symlink(), "Missing checkpoint version.")
        manifest_path = _safe_file(folder / "manifest.json")
        _require(compute_file_sha256(manifest_path) == entry["manifest_sha256"],
                 "Version manifest SHA-256 mismatch.")
        manifest = _read_json(manifest_path)
        _require(manifest.get("manifest_schema_version") == MANIFEST_SCHEMA_VERSION
                 and manifest["identity"] == self.identity and manifest["version"] == entry["version"]
                 and manifest["epoch"] == entry["epoch"] and manifest["global_step"] == entry["global_step"]
                 and manifest["history_sha256"] == entry["history_sha256"]
                 and manifest["validation_loss"] == entry["validation_loss"],
                 "Version manifest metadata mismatch.")
        files = manifest["files"]
        _require(set(files) == {"checkpoint.pt", "statistics.json", "epochs.csv", "updates.csv"},
                 "Unexpected checkpoint artifact inventory.")
        for name, expected in files.items():
            path = _safe_file(folder / name)
            _require(_file_info(path) == expected, "Artifact SHA-256 or size mismatch: " + name)
        return folder, manifest

    def get_status(self, verify=False):
        """Inspect roles and optionally verify every published artifact."""
        with self._lock():
            index = self._read_index()
            if verify:
                for entry in index["entries"]:
                    self._verify_entry(entry)
            return {
                "version_count": len(index["entries"]),
                "roles": deepcopy(index["roles"]),
                "entries": deepcopy(index["entries"]),
                "artifacts_verified": bool(verify),
                "unpublished_versions": sorted(
                    p.name for p in self.versions.iterdir()
                    if _VERSION_PATTERN.fullmatch(p.name)
                    and p.name not in {e["version"] for e in index["entries"]}
                ),
            }

    def save_checkpoint(self, payload):
        """Atomically publish one completed epoch from the Cell 20 callback."""
        import torch

        validate_checkpoint_payload(payload, self.plan, self.identity)
        epoch = payload["completed_epochs"]
        history = payload["history"]
        stats = build_training_statistics(history, self.plan)
        with self._lock():
            index = self._read_index()
            _require(epoch == len(index["entries"]) + 1, "Epoch already saved or out of order.")
            if index["entries"]:
                previous = index["entries"][-1]
                self._verify_entry(previous)
                prefix = {"baseline_validation": history["baseline_validation"],
                          "epochs": history["epochs"][:-1]}
                _require(_digest(prefix) == previous["history_sha256"],
                         "Checkpoint history does not extend the previous version.")
            version = f"epoch_{epoch:06d}_{uuid.uuid4().hex}"
            entry = {
                "version": version, "epoch": epoch, "global_step": payload["global_step"],
                "validation_loss": stats["latest_validation_loss"],
                "history_sha256": _digest(history),
            }

            def write_version(stage):
                with (stage / "checkpoint.pt").open("xb") as stream:
                    torch.save(dict(payload), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                _write_json(stage / "statistics.json", stats)
                _write_csv(stage / "epochs.csv", stats["epoch_statistics"],
                           list(stats["epoch_statistics"][0]))
                _write_csv(stage / "updates.csv", stats["update_statistics"],
                           list(stats["update_statistics"][0]))
                files = {name: _file_info(stage / name) for name in (
                    "checkpoint.pt", "statistics.json", "epochs.csv", "updates.csv"
                )}
                _write_json(stage / "manifest.json", {
                    **entry, "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
                    "identity": self.identity, "model_state_sha256": payload["model_state_sha256"],
                    "created_at_utc": datetime.now(timezone.utc).isoformat(), "files": files,
                })

            folder = _publish_directory(self.versions, version, write_version)
            entry["manifest_sha256"] = compute_file_sha256(folder / "manifest.json")
            self._verify_entry(entry)
            index["entries"].append(entry)
            index["roles"] = _select_roles(index["entries"], self.plan.epochs)
            _atomic_json(self.index_path, index)
            return deepcopy(entry)

    def load_checkpoint(self, role="latest", *, expected_checkpoint_sha256=None,
                        for_resume=False, device=None):
        """Verify and deserialize CPU state, never restore a live model or RNG.

        for_resume requires an unfinished latest checkpoint and matching device.
        Pass the returned payload to Cell 20 execute_fine_tuning, which still
        enforces the mandatory authorization gate and restores model/optimizer/RNG.
        """
        import torch

        _require(role in _ROLES, "Unknown checkpoint role.")
        with self._lock():
            index = self._read_index()
            version = index["roles"][role]
            _require(version is not None, "Requested checkpoint does not exist.")
            entry = next(e for e in index["entries"] if e["version"] == version)
            if for_resume:
                _require(role == "latest" and entry["epoch"] < self.plan.epochs
                         and device is not None, "Only unfinished latest checkpoints can resume.")
            folder, manifest = self._verify_entry(entry)
            expected = manifest["files"]["checkpoint.pt"]
            if expected_checkpoint_sha256 is not None:
                _require(_valid_digest(expected_checkpoint_sha256)
                         and expected_checkpoint_sha256 == expected["sha256"],
                         "Independent checkpoint digest mismatch.")
            with _safe_file(folder / "checkpoint.pt").open("rb") as stream:
                _require(hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"],
                         "Checkpoint digest mismatch before deserialization.")
                stream.seek(0)
                payload = torch.load(stream, map_location="cpu", weights_only=True)
            validate_checkpoint_payload(payload, self.plan, self.identity)
            _require(payload["completed_epochs"] == entry["epoch"]
                     and payload["global_step"] == entry["global_step"]
                     and payload["model_state_sha256"] == manifest["model_state_sha256"]
                     and _digest(payload["history"]) == entry["history_sha256"],
                     "Checkpoint payload/manifest mismatch.")
            if for_resume:
                target = torch.device(device)
                _require(target.type == payload["device_type"], "Resume device type mismatch.")
                if target.type == "cuda":
                    _require(torch.cuda.is_available()
                             and len(payload["rng_state"]["torch_cuda"]) == torch.cuda.device_count(),
                             "Resume CUDA RNG topology mismatch.")
            return payload


def _test_report(checks, strict):
    report = _report(checks)
    report["synthetic_only"] = True
    report["pretrained_parameter_updates"] = 0
    if strict and not report["passed"]:
        raise RuntimeError("Checkpoint tests failed: " + ", ".join(report["failed_checks"]))
    return report


def _reject(function, exceptions=(ValueError, RuntimeError, OSError)):
    try:
        function()
    except exceptions:
        return True
    return False


def _fixture_identity(plan):
    return _identity_for_plan({key: hashlib.sha256(key.encode()).hexdigest()
                               for key in _SOURCE_KEYS}, plan)


def _fixture_history(plan):
    baseline = training._metrics(12.0, 6, 3, 3)
    history = {"baseline_validation": baseline, "epochs": []}
    for epoch, validation_sum in ((1, 6.0), (2, 9.0)):
        train = training._metrics(8.0 + epoch, 6, 3, 3)
        train["optimizer_updates"] = 2
        train["updates"] = [
            {"optimizer_step": (epoch - 1) * 2 + n, "learning_rate": 1e-5,
             "supervised_tokens": 4 if n == 1 else 2, "micro_batches": 2 if n == 1 else 1,
             "gradient_norm_before": 0.5, "gradient_norm_after": 0.5}
            for n in (1, 2)
        ]
        history["epochs"].append({
            "epoch": epoch, "sampler_order_sha256": "a" * 64,
            "train": train, "validation": training._metrics(validation_sum, 6, 3, 3),
        })
    return history


def run_configuration_tests(strict=True):
    """Exercise real filesystem transactions and metadata without importing torch."""
    checks = {}
    plan = training.TrainingPlan(2, 1, 2, 3, 3, 4, 1)
    identity = _fixture_identity(plan)
    history = _fixture_history(plan)
    stats = build_training_statistics(history, plan)
    checks["training_plan_identity_matches"] = identity["training_plan_sha256"] == training._sha256(asdict(plan))
    checks["history_validation"] = validate_history(history, plan, 2)
    checks["observed_statistics_only"] = len(stats["epoch_statistics"]) == 2 and len(stats["update_statistics"]) == 4
    checks["best_epoch_minimum_loss"] = stats["best_epoch"] == 1
    checks["aggregate_token_weighted_loss"] = _same_number(stats["aggregate_train_loss"], 19 / 12)
    empty = {"baseline_validation": history["baseline_validation"], "epochs": []}
    empty_stats = build_training_statistics(empty, plan)
    checks["empty_history_has_no_fabricated_epochs"] = (
        empty_stats["best_epoch"] is None and empty_stats["aggregate_train_loss"] is None
        and empty_stats["optimizer_updates"] == 0
    )
    bad = deepcopy(history)
    bad["epochs"][0]["train"]["loss"] = 99
    checks["incorrect_loss_rejected"] = _reject(lambda: validate_history(bad, plan, 2))
    bad = deepcopy(history)
    bad["epochs"][1]["train"]["updates"][0]["optimizer_step"] = 2
    checks["invalid_step_history_rejected"] = _reject(lambda: validate_history(bad, plan, 2))
    bad = deepcopy(history)
    bad["epochs"][0]["train"]["updates"][0]["micro_batches"] = 1
    checks["invalid_accumulation_rejected"] = _reject(lambda: validate_history(bad, plan, 2))
    bad = deepcopy(history)
    bad["epochs"][0]["train"]["updates"][0]["supervised_tokens"] = 5
    checks["invalid_token_accounting_rejected"] = _reject(lambda: validate_history(bad, plan, 2))
    invalid_identity = dict(identity, tokenizer_sha256="bad")
    checks["invalid_identity_rejected"] = _reject(lambda: _identity_for_plan(invalid_identity, plan))
    checks["wrong_plan_digest_rejected"] = _reject(
        lambda: _identity_for_plan(dict(identity, training_plan_sha256="b" * 64), plan)
    )
    entries = [{"version": "first", "epoch": 1, "validation_loss": 1.0},
               {"version": "second", "epoch": 2, "validation_loss": 1.5}]
    checks["latest_best_final_selection"] = _select_roles(entries, 2) == {
        "latest": "second", "best": "first", "final": "second"
    }
    checks["final_not_published_early"] = _select_roles(entries[:1], 2)["final"] is None
    tied = [entries[0], dict(entries[1], validation_loss=1.0)]
    checks["best_tie_preserves_earliest"] = _select_roles(tied, 2)["best"] == "first"
    with tempfile.TemporaryDirectory(prefix="reasoning-checkpoint-configuration-") as name:
        root = Path(name)
        index = root / "test.json"
        _atomic_json(index, {"step": 1})
        checks["atomic_json_roundtrip"] = _read_json(index) == {"step": 1}
        _atomic_json(index, {"step": 2})
        checks["atomic_pointer_replace"] = _read_json(index) == {"step": 2}
        directory = root / "versions"
        directory.mkdir()
        v1 = "epoch_000001_" + "a" * 32
        destination = _publish_directory(directory, v1,
                                         lambda stage: _write_json(stage / "data.json", {"epoch": 1}))
        first_sha = compute_file_sha256(destination / "data.json")
        checks["immutable_version_publication"] = _read_json(destination / "data.json") == {"epoch": 1}
        checks["duplicate_version_rejected"] = _reject(
            lambda: _publish_directory(directory, v1, lambda stage: None)
        )
        checks["previous_version_preserved"] = compute_file_sha256(destination / "data.json") == first_sha
        def interrupted(stage):
            _write_json(stage / "data.json", {"epoch": 2})
            raise RuntimeError("Injected interruption.")
        v2 = "epoch_000002_" + "b" * 32
        checks["interrupted_write_rejected"] = _reject(
            lambda: _publish_directory(directory, v2, interrupted)
        )
        checks["interrupted_version_not_published"] = not (directory / v2).exists()
        checks["staging_cleanup"] = not any(p.name.startswith(".staging-") for p in directory.iterdir())
        checks["unsafe_version_name_rejected"] = _reject(
            lambda: _publish_directory(directory, "../escape", lambda stage: None)
        )
        manager = CheckpointManager(root / "store", plan=plan, source_identity=identity)
        status = manager.get_status(verify=True)
        checks["new_store_empty"] = status["version_count"] == 0 and status["roles"] == dict.fromkeys(_ROLES)
        checks["store_reopen"] = CheckpointManager(
            root / "store", plan=plan, source_identity=identity
        ).get_status()["version_count"] == 0
        checks["store_identity_mismatch_rejected"] = _reject(
            lambda: CheckpointManager(root / "store", plan=plan,
                                      source_identity=dict(identity, tokenizer_sha256="c" * 64))
        )
        # Exercise the artifact verifier against non-model synthetic byte files.
        fixture_entry = {
            "version": v1, "epoch": 1, "global_step": 2,
            "validation_loss": 1.0, "history_sha256": _digest(history),
        }
        def write_fixture(stage):
            names = ("checkpoint.pt", "statistics.json", "epochs.csv", "updates.csv")
            for filename in names:
                (stage / filename).write_bytes(b"synthetic filesystem fixture")
            _write_json(stage / "manifest.json", {
                **fixture_entry, "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
                "identity": identity, "files": {filename: _file_info(stage / filename)
                                               for filename in names},
            })
        fixture_folder = _publish_directory(manager.versions, v1, write_fixture)
        fixture_entry["manifest_sha256"] = compute_file_sha256(fixture_folder / "manifest.json")
        checks["artifact_sha256_verification"] = manager._verify_entry(fixture_entry)[0] == fixture_folder
        (fixture_folder / "statistics.json").write_bytes(b"altered")
        checks["changed_artifact_rejected"] = _reject(lambda: manager._verify_entry(fixture_entry))
        corrupted_index = manager._read_index()
        corrupted_index["roles"]["latest"] = "invalid"
        _atomic_json(manager.index_path, corrupted_index)
        checks["invalid_pointer_rejected"] = _reject(manager.get_status)
    return _test_report(checks, strict)


def run_self_tests(seed=42, strict=True):
    """Run real tensor persistence and exact resume using only a tiny CPU model."""
    import torch
    from . import optimization as opt
    from ..checkpoint import compute_model_state_sha256

    checks = dict(run_configuration_tests()["checks"])
    device = torch.device("cpu")
    original_rng = training._capture_rng(device)
    try:
        training._seed(seed, device)
        base = opt.SyntheticCausalModel().eval().requires_grad_(False)
        base_sha = compute_model_state_sha256(base)
        ids, labels = opt.build_loss_test_data()
        batches = [
            {"input_ids": ids[i:i+1].clone(), "labels": labels[i:i+1].clone(),
             "labels_shifted": False,
             "supervised_tokens": int((labels[i:i+1, 1:] != training.IGNORE_INDEX).sum())}
            for i in range(len(ids))
        ]
        plan = training.TrainingPlan(2, 1, 2, 3, 3, 4, 1, seed=seed,
                                     vocab_size=16, max_sequence_length=8, pad_to_multiple_of=1)
        identity = _fixture_identity(plan)
        identity["base_model_state_sha256"] = base_sha
        identity["synthetic_only"] = True

        def components():
            model = training._create_training_model(base, device)
            optimizer, scheduler = training._create_optimization(model, base, plan)
            return model, optimizer, scheduler

        def run_epoch(model, optimizer, scheduler, number):
            # This guard-free private engine call is restricted to this tiny synthetic fixture.
            train = training._train_epoch(model, batches, optimizer, scheduler, device, plan,
                                          before_update=lambda: None, validate=False)
            validation = training._evaluate(model, batches, device, plan, validate=False)
            return {
                "epoch": number, "sampler_order_sha256": "a" * 64,
                "train": train, "validation": validation,
            }

        with tempfile.TemporaryDirectory(prefix="reasoning-checkpoint-synthetic-") as name:
            manager = CheckpointManager(Path(name) / "store", plan=plan, source_identity=identity)
            model, optimizer, scheduler = components()
            history = {"baseline_validation": training._evaluate(
                model, batches, device, plan, validate=False), "epochs": []}
            history["epochs"].append(run_epoch(model, optimizer, scheduler, 1))
            first = training._checkpoint_payload(model, optimizer, scheduler, plan, identity, history, device)
            checks["cell_20_payload_compatible"] = validate_checkpoint_payload(first, plan, identity)["passed"]
            entry = manager.save_checkpoint(first)
            status = manager.get_status(verify=True)
            checks["first_roles_correct"] = (
                status["roles"] == {"latest": entry["version"], "best": entry["version"], "final": None}
            )
            first_folder, first_manifest = manager._verify_entry(entry)
            digest = first_manifest["files"]["checkpoint.pt"]["sha256"]
            restored = manager.load_checkpoint(
                "latest", for_resume=True, device=device, expected_checkpoint_sha256=digest
            )
            checks["safe_tensor_roundtrip"] = (
                restored["model_state_sha256"] == first["model_state_sha256"]
                and all(torch.equal(restored["model_state_dict"][key], tensor)
                        for key, tensor in first["model_state_dict"].items())
            )
            checks["rng_payload_roundtrip"] = (
                restored["rng_state"]["python"] == first["rng_state"]["python"]
                and restored["rng_state"]["numpy"] == first["rng_state"]["numpy"]
                and torch.equal(restored["rng_state"]["torch_cpu"], first["rng_state"]["torch_cpu"])
            )
            checks["independent_digest_mismatch_rejected"] = _reject(
                lambda: manager.load_checkpoint(expected_checkpoint_sha256="0" * 64)
            )
            checks["duplicate_epoch_rejected"] = _reject(lambda: manager.save_checkpoint(first))
            bad = dict(first, identity=dict(identity, tokenizer_sha256="0" * 64))
            checks["resume_identity_mismatch_rejected"] = _reject(
                lambda: validate_checkpoint_payload(bad, plan, identity)
            )
            bad = dict(first, model_state_sha256="0" * 64)
            checks["model_fingerprint_mismatch_rejected"] = _reject(
                lambda: validate_checkpoint_payload(bad, plan, identity)
            )
            checks["resume_device_mismatch_rejected"] = _reject(
                lambda: manager.load_checkpoint(for_resume=True, device="cuda")
            )
            # Compare continuation after actual disk restore with uninterrupted continuation.
            expected = run_epoch(model, optimizer, scheduler, 2)
            history["epochs"].append(expected)
            final = training._checkpoint_payload(model, optimizer, scheduler, plan, identity, history, device)
            resumed, resumed_optimizer, resumed_scheduler = components()
            completed, resumed_history = training._restore_checkpoint(
                restored, resumed, resumed_optimizer, resumed_scheduler, plan, identity, device
            )
            checks["resume_epoch_boundary"] = completed == 1 and resumed_scheduler.completed_steps == 2
            captured = training._capture_rng(device)
            checks["actual_rng_restoration"] = (
                captured["python"] == restored["rng_state"]["python"]
                and captured["numpy"] == restored["rng_state"]["numpy"]
                and torch.equal(captured["torch_cpu"], restored["rng_state"]["torch_cpu"])
            )
            replay = run_epoch(resumed, resumed_optimizer, resumed_scheduler, 2)
            checks["exact_resumed_metrics"] = replay == expected
            checks["exact_resumed_model"] = compute_model_state_sha256(resumed) == final["model_state_sha256"]
            checks["exact_resumed_scheduler"] = resumed_scheduler.state_dict() == scheduler.state_dict()
            resumed_history["epochs"].append(replay)
            second = manager.save_checkpoint(final)
            status = manager.get_status(verify=True)
            checks["final_roles_correct"] = (
                status["roles"]["latest"] == second["version"]
                and status["roles"]["final"] == second["version"]
                and status["roles"]["best"] == min(status["entries"],
                     key=lambda e: (e["validation_loss"], e["epoch"]))["version"]
            )
            checks["previous_disk_artifacts_preserved"] = _file_info(first_folder / "checkpoint.pt") == first_manifest["files"]["checkpoint.pt"]
            checks["final_checkpoint_load"] = manager.load_checkpoint("final")["global_step"] == 4
            checks["best_checkpoint_load"] = manager.load_checkpoint("best")["completed_epochs"] in (1, 2)
            checks["completed_training_resume_rejected"] = _reject(
                lambda: manager.load_checkpoint(for_resume=True, device=device)
            )
            final_folder, _ = manager._verify_entry(second)
            stats = _read_json(final_folder / "statistics.json")
            checks["statistics_export_matches_observed_history"] = stats == build_training_statistics(history, plan)
            with (final_folder / "updates.csv").open(encoding="utf-8") as stream:
                checks["csv_optimizer_update_count"] = len(list(csv.DictReader(stream))) == 4
            # Corrupt only the temporary synthetic checkpoint after all normal tests.
            with (final_folder / "checkpoint.pt").open("ab") as stream:
                stream.write(b"synthetic-corruption")
            checks["corrupted_checkpoint_rejected_before_load"] = _reject(
                lambda: manager.load_checkpoint("final")
            )
            checks["corrupted_storage_audit_rejected"] = _reject(
                lambda: manager.get_status(verify=True)
            )
        checks["synthetic_base_state_preserved"] = compute_model_state_sha256(base) == base_sha
        checks["synthetic_base_frozen"] = all(not p.requires_grad and p.grad is None for p in base.parameters())
    finally:
        training._restore_rng(original_rng, device)
    current = training._capture_rng(device)
    checks["python_rng_preserved"] = current["python"] == original_rng["python"]
    checks["numpy_rng_preserved"] = current["numpy"] == original_rng["numpy"]
    checks["torch_cpu_rng_preserved"] = torch.equal(current["torch_cpu"], original_rng["torch_cpu"])
    return _test_report(checks, strict)


def get_module_metadata():
    return {
        "module_version": MODULE_VERSION,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "atomic_publication": "same_filesystem_posix_rename",
        "immutable_versions": True,
        "checkpoint_roles": list(_ROLES),
        "resume_granularity": "completed_epoch",
        "serialization": "torch_weights_only",
        "training_authorization_owned_by": "training.py",
        "synthetic_self_tests_only": True,
    }


# References --> ChatGPT
