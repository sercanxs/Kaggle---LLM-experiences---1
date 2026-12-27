"""Protected, deterministic reasoning fine-tuning and epoch-boundary resume.

The production entry point fails closed before creating a training model.
Synthetic self-tests never receive or update the pretrained model.
Checkpoint payloads are in-memory fine-tuning states, not pretraining states.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import islice
from collections.abc import Mapping
import hashlib
import json
import math
import random

MODULE_VERSION = "1.1.0"
CHECKPOINT_SCHEMA_VERSION = 1
IGNORE_INDEX = -100

_REQUIRED_TRUE = (
    "fine_tuning_requested",
    "dataset_integrity_verified",
    "dataset_split_verified",
    "dataset_preparation_complete",
    "benchmark_contamination_requirement_satisfied",
    "benchmark_contamination_verified",
    "require_contamination_verification",
    "cuda_requirement_satisfied",
    "base_checkpoint_protection_enabled",
    "strict_integrity_checks_enabled",
)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _report(checks):
    checks = {name: bool(value) for name, value in checks.items()}
    failed = [name for name, value in checks.items() if not value]
    return {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": failed,
        "passed": not failed,
    }


def _sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _valid_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


@dataclass(frozen=True)
class TrainingPlan:
    """Explicit configuration derived from the verified notebook plan."""

    epochs: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    train_samples: int
    validation_samples: int
    total_optimizer_steps: int
    warmup_steps: int
    learning_rate: float = 2e-5
    min_learning_rate: float = 2e-6
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    seed: int = 42
    vocab_size: int = 32000
    max_sequence_length: int = 512
    pad_to_multiple_of: int = 8
    ignore_index: int = IGNORE_INDEX
    pin_memory: bool = False
    num_workers: int = 0
    precision: str = "fp32"

    @property
    def train_micro_batches_per_epoch(self):
        return math.ceil(self.train_samples / self.micro_batch_size)

    @property
    def validation_micro_batches_per_epoch(self):
        return math.ceil(self.validation_samples / self.micro_batch_size)

    @property
    def optimizer_steps_per_epoch(self):
        return math.ceil(
            self.train_micro_batches_per_epoch / self.gradient_accumulation_steps
        )


def validate_training_plan(plan, strict=True):
    """Reject inconsistent step budgets and unsupported execution settings."""
    if not isinstance(plan, TrainingPlan):
        raise TypeError("Expected a TrainingPlan.")
    integers = (
        plan.epochs, plan.micro_batch_size, plan.gradient_accumulation_steps,
        plan.train_samples, plan.validation_samples, plan.total_optimizer_steps,
        plan.vocab_size, plan.max_sequence_length, plan.pad_to_multiple_of,
    )
    positive = all(type(v) is int and v > 0 for v in integers)
    checks = {
        "positive_integer_dimensions": positive,
        "optimizer_step_budget": positive and (
            plan.total_optimizer_steps == plan.epochs * plan.optimizer_steps_per_epoch
        ),
        "warmup_budget": type(plan.warmup_steps) is int and positive
        and 0 <= plan.warmup_steps < plan.total_optimizer_steps,
        "seed_valid": type(plan.seed) is int and 0 <= plan.seed < 2**32,
        "fp32_only": plan.precision == "fp32",
        "single_process_loading": type(plan.num_workers) is int and plan.num_workers == 0,
        "pin_memory_boolean": type(plan.pin_memory) is bool,
        "padding_multiple_valid": positive and (
            plan.max_sequence_length % plan.pad_to_multiple_of == 0
        ),
        "ignore_index_preserved": plan.ignore_index == IGNORE_INDEX,
        "learning_rates_valid": math.isfinite(plan.learning_rate)
        and math.isfinite(plan.min_learning_rate)
        and 0 <= plan.min_learning_rate <= plan.learning_rate
        and plan.learning_rate > 0,
        "adamw_parameters_valid": math.isfinite(plan.weight_decay)
        and plan.weight_decay >= 0 and isinstance(plan.betas, tuple)
        and len(plan.betas) == 2 and all(
            math.isfinite(b) and 0 <= b < 1 for b in plan.betas
        ) and math.isfinite(plan.epsilon) and plan.epsilon > 0,
        "gradient_clipping_valid": math.isfinite(plan.max_grad_norm) and plan.max_grad_norm > 0,
    }
    report = _report(checks)
    if strict and not report["passed"]:
        raise ValueError("Invalid training plan: " + ", ".join(report["failed_checks"]))
    return report


def _procedural_exception_checks(authorization):
    """Validate scoped evidence; never convert unknown screening into verification."""
    evidence = authorization.get("procedural_exception_evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    provenance = evidence.get("dataset_provenance", {})
    provenance = provenance if isinstance(provenance, Mapping) else {}
    checks = {
        "exception_policy_version": evidence.get("policy_version") == "1.1.0",
        "exception_scope": evidence.get("scope") == "internally_generated_procedural_dataset_only",
        "exception_approved": evidence.get("approved") is True,
        "exception_eligible": evidence.get("eligible") is True,
        "exception_requirements_verified": evidence.get("requirements_satisfied") is True,
        "procedural_generation": provenance.get("generation_method") == "procedural",
        "no_external_datasets": provenance.get("external_datasets_used") is False,
        "no_external_teachers": provenance.get("external_teacher_models_used") is False,
        "no_copied_questions": provenance.get("external_questions_copied") is False,
        "no_llm_generated_examples": evidence.get("llm_generated_examples_used") is False,
        "independent_validation": evidence.get("independent_answer_validation_passed") is True,
        "deduplication": evidence.get("deduplication_passed") is True,
        "split_isolation": evidence.get("split_isolation_passed") is True,
        "license_policy_preserved": evidence.get("allowed_external_licenses") == ["cc0-1.0", "public-domain"],
        "no_unapproved_access": evidence.get("reference_downloads_performed") is False,
        "screening_not_performed": evidence.get("screening_performed") is False,
        "contamination_not_verified": authorization.get("benchmark_contamination_verified") is False,
        "unknown_match_counts": all(key in evidence and evidence[key] is None for key in
                                    ("exact_matches", "normalized_matches", "near_duplicate_matches")),
        "detected_contamination_prohibited": evidence.get("allow_training_with_detected_contamination") is False,
        "contamination_free_claim_prohibited": evidence.get("allow_contamination_free_claims") is False,
        "limitations_documented": isinstance(evidence.get("scientific_limitations"), list)
            and bool(evidence["scientific_limitations"])
            and all(isinstance(v, str) and v.strip() for v in evidence["scientific_limitations"]),
    }
    for key in ("policy_amendment_sha256", "eligibility_report_sha256",
                "authorization_report_sha256", "fine_tuning_config_sha256",
                "train_dataset_sha256", "validation_dataset_sha256"):
        checks[key + "_valid"] = _valid_digest(evidence.get(key))
    return checks


def evaluate_training_authorization(authorization, device):
    """Check explicit notebook authorization without modifying its policy.

    False, absent, or non-Boolean approvals cannot authorize training.
    Actual CUDA availability is checked only after the policy checks pass.
    """
    if not isinstance(authorization, Mapping):
        raise TypeError("Authorization must be a mapping.")
    checks = {key: authorization.get(key) is True for key in _REQUIRED_TRUE}
    mode = authorization.get("authorization_mode", "verified_contamination_screening")
    checks["authorization_mode_valid"] = mode in (
        "verified_contamination_screening", "approved_procedural_exception")
    if mode == "approved_procedural_exception":
        checks.pop("benchmark_contamination_verified")
        checks.update(_procedural_exception_checks(authorization))
    checks["no_detected_contamination"] = (
        authorization.get("detected_contamination", False) is False
    )
    checks["contamination_override_disabled"] = (
        authorization.get("allow_contamination_policy_override") is False
    )
    checks["cuda_device_requested"] = str(device).split(":")[0] == "cuda"
    checks["actual_cuda_available"] = False
    if all(value for key, value in checks.items() if key != "actual_cuda_available"):
        try:
            import torch
            target = torch.device(device)
            checks["actual_cuda_available"] = (
                target.type == "cuda" and torch.cuda.is_available()
                and (target.index is None or 0 <= target.index < torch.cuda.device_count())
            )
        except (ImportError, RuntimeError, ValueError, TypeError):
            pass
    report = _report(checks)
    report["authorization_mode"] = mode
    report["benchmark_contamination_verified"] = authorization.get("benchmark_contamination_verified") is True
    report["authorized"] = report["passed"]
    report["status"] = "AUTHORIZED" if report["passed"] else "BLOCKED"
    return report


def _guard(authorization, device):
    report = evaluate_training_authorization(authorization, device)
    if not report["authorized"]:
        raise PermissionError("Fine-tuning is blocked: " + ", ".join(report["failed_checks"]))
    return report


def _base_status(base, expected_sha256):
    from ..checkpoint import compute_model_state_sha256

    _require(not any(m.training for m in base.modules()), "Protected base model is not in evaluation mode.")
    _require(all(not p.requires_grad and p.grad is None for p in base.parameters()),
             "Protected base model must remain frozen and gradient-free.")
    _require(compute_model_state_sha256(base) == expected_sha256,
             "Protected base model fingerprint changed.")


def _parameter_aliases(model):
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(name)
    return sorted(tuple(names) for names in groups.values())


def _create_training_model(base, device):
    import torch
    from . import optimization as opt

    model = deepcopy(base).to(device=device, dtype=torch.float32)
    model.requires_grad_(True)
    _require(_parameter_aliases(model) == _parameter_aliases(base),
             "Parameter tying was not preserved.")
    opt.verify_model_isolation(model, base, strict=True)
    opt.verify_parameter_finiteness(model, strict=True)
    return model


def _create_optimization(model, base, plan):
    from . import optimization as opt

    optimizer, optimizer_report = opt.create_optimizer(
        training_model=model, protected_base_model=base,
        learning_rate=plan.learning_rate, weight_decay=plan.weight_decay,
        betas=plan.betas, epsilon=plan.epsilon,
    )
    scheduler, scheduler_report = opt.create_scheduler(
        optimizer=optimizer, total_steps=plan.total_optimizer_steps,
        warmup_steps=plan.warmup_steps, learning_rate=plan.learning_rate,
        min_learning_rate=plan.min_learning_rate,
    )
    _require(optimizer_report["passed"] and scheduler_report["passed"],
             "Optimizer or scheduler verification failed.")
    return optimizer, scheduler


def _make_loader(dataset, plan, epoch, shuffle):
    from .dataloader import create_dataloader

    return create_dataloader(
        dataset=dataset, batch_size=plan.micro_batch_size, shuffle=shuffle,
        seed=plan.seed, epoch=epoch, num_workers=plan.num_workers,
        pin_memory=plan.pin_memory, pad_to_multiple_of=plan.pad_to_multiple_of,
    )


def _verify_dataset(dataset, expected_digest, expected_samples):
    _require(dataset.verify_integrity() is True, "Dataset integrity verification failed.")
    _require(dataset.dataset_sha256 == expected_digest, "Dataset fingerprint mismatch.")
    _require(len(dataset) == expected_samples, "Dataset size mismatch.")
    _require(len(set(dataset.record_ids)) == len(dataset), "Duplicate dataset record IDs.")


def _loss(model, batch, device, plan, validate):
    from . import optimization as opt

    if validate:
        from .dataloader import validate_batch
        validate_batch(
            batch, vocab_size=plan.vocab_size,
            max_sequence_length=plan.max_sequence_length,
            pad_to_multiple_of=plan.pad_to_multiple_of, strict=True,
        )
    _require(batch["labels_shifted"] is False, "Labels must be unshifted.")
    logits = model(batch["input_ids"].to(device))
    result = opt.compute_response_only_loss(
        logits=logits, labels=batch["labels"].to(device),
        ignore_index=plan.ignore_index, labels_shifted=False, check_finite=True,
    )
    _require(result["supervised_tokens"] == batch["supervised_tokens"],
             "Supervised token count mismatch.")
    return result


def _metrics(loss_sum, tokens, examples, micro_batches):
    _require(tokens > 0 and math.isfinite(loss_sum), "Invalid loss accounting.")
    mean = loss_sum / tokens
    return {
        "loss_sum": loss_sum, "loss": mean,
        "perplexity": math.exp(mean) if mean < 709 else None,
        "supervised_tokens": tokens, "examples": examples,
        "micro_batches": micro_batches,
    }


def _evaluate(model, loader, device, plan, validate=True):
    import torch

    was_training = model.training
    model.eval()
    total_loss = 0.0
    tokens = examples = count = 0
    try:
        with torch.no_grad():
            for batch in loader:
                result = _loss(model, batch, device, plan, validate)
                total_loss += result["loss_sum"].item()
                tokens += result["supervised_tokens"]
                examples += batch["input_ids"].shape[0]
                count += 1
        return _metrics(total_loss, tokens, examples, count)
    finally:
        model.train(was_training)


def _train_epoch(model, loader, optimizer, scheduler, device, plan, before_update,
                 validate=True):
    """Train one epoch using a full group's supervised-token denominator."""
    from . import optimization as opt

    model.train()
    iterator = iter(loader)
    total_loss = 0.0
    tokens = examples = count = 0
    updates = []
    optimizer.zero_grad(set_to_none=True)
    try:
        while True:
            group = list(islice(iterator, plan.gradient_accumulation_steps))
            if not group:
                break
            accounting = opt.calculate_group_supervised_tokens(
                group, ignore_index=plan.ignore_index
            )
            denominator = accounting["total_supervised_tokens"]
            _require(scheduler.completed_steps < plan.total_optimizer_steps,
                     "Optimizer step budget exhausted.")
            lr = scheduler.get_next_update_lr()
            _require(all(math.isclose(g["lr"], lr, rel_tol=1e-12, abs_tol=0.0)
                         for g in optimizer.param_groups), "Installed learning rate mismatch.")
            optimizer.zero_grad(set_to_none=True)
            for batch, expected in zip(group, accounting["per_batch_supervised_tokens"]):
                result = _loss(model, batch, device, plan, validate)
                _require(result["supervised_tokens"] == expected, "Micro-batch accounting mismatch.")
                normalized = opt.compute_accumulation_loss(
                    loss_sum=result["loss_sum"], micro_batch_supervised_tokens=expected,
                    group_supervised_tokens=denominator,
                )
                normalized.backward()
                total_loss += result["loss_sum"].detach().item()
                tokens += expected
                examples += batch["input_ids"].shape[0]
                count += 1
            clipping = opt.clip_gradients(model, max_grad_norm=plan.max_grad_norm)
            _require(clipping["passed"] and clipping["safe_to_update"],
                     "Unsafe gradients; optimizer update blocked.")
            before_update()
            optimizer.step()
            opt.verify_parameter_finiteness(model, strict=True)
            _require(all(not hasattr(v, "is_floating_point") or not v.is_floating_point()
                         or bool(v.isfinite().all())
                         for state in optimizer.state.values() for v in state.values()),
                     "Non-finite optimizer state; training aborted.")
            scheduler.step()
            updates.append({
                "optimizer_step": scheduler.completed_steps,
                "learning_rate": float(lr),
                "supervised_tokens": denominator,
                "micro_batches": len(group),
                "gradient_norm_before": float(clipping["gradient_norm_before"]),
                "gradient_norm_after": float(clipping["gradient_norm_after"]),
            })
        result = _metrics(total_loss, tokens, examples, count)
        result["optimizer_updates"] = len(updates)
        result["updates"] = updates
        return result
    finally:
        optimizer.zero_grad(set_to_none=True)


def _capture_rng(device):
    import numpy as np
    import torch

    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        if torch.device(device).type == "cuda" else [],
    }


def _restore_rng(rng, device):
    import numpy as np
    import torch

    name, keys, position, gaussian, cached = rng["numpy"]
    random.setstate(rng["python"])
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.device(device).type == "cuda":
        _require(len(rng["torch_cuda"]) == torch.cuda.device_count(), "CUDA RNG topology mismatch.")
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])


def _seed(seed, device):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _cpu_copy(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return deepcopy(value)


def _checkpoint_payload(model, optimizer, scheduler, plan, identity, history, device):
    from ..checkpoint import compute_model_state_sha256

    completed = len(history["epochs"])
    _require(scheduler.completed_steps == completed * plan.optimizer_steps_per_epoch,
             "Checkpoint is not at a complete epoch boundary.")
    _require(all(p.grad is None for p in model.parameters()), "Pending gradients at checkpoint boundary.")
    return {
        "checkpoint_type": "reasoning_fine_tuning",
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "module_version": MODULE_VERSION,
        "identity": deepcopy(identity),
        "training_plan": asdict(plan),
        "completed_epochs": completed,
        "global_step": scheduler.completed_steps,
        "model_state_dict": _cpu_copy(model.state_dict()),
        "model_state_sha256": compute_model_state_sha256(model),
        "optimizer_state_dict": _cpu_copy(optimizer.state_dict()),
        "scheduler_state_dict": _cpu_copy(scheduler.state_dict()),
        "history": deepcopy(history),
        "rng_state": _capture_rng(device),
        "device_type": str(device).split(":")[0],
    }


def _restore_checkpoint(payload, model, optimizer, scheduler, plan, identity, device):
    import torch
    from ..checkpoint import compute_model_state_sha256
    from . import optimization as opt

    _require(isinstance(payload, Mapping), "Invalid fine-tuning checkpoint.")
    _require(payload.get("checkpoint_type") == "reasoning_fine_tuning"
             and payload.get("schema_version") == CHECKPOINT_SCHEMA_VERSION
             and payload.get("module_version") == MODULE_VERSION,
             "Unsupported fine-tuning checkpoint schema.")
    _require(payload["identity"] == identity and payload["training_plan"] == asdict(plan),
             "Checkpoint provenance or training plan mismatch.")
    _require(payload["device_type"] == str(device).split(":")[0], "Checkpoint device type mismatch.")
    completed = payload["completed_epochs"]
    step = payload["global_step"]
    _require(type(completed) is int and 0 <= completed < plan.epochs
             and type(step) is int and step == completed * plan.optimizer_steps_per_epoch,
             "Invalid checkpoint training position.")
    history = deepcopy(payload["history"])
    _require(len(history["epochs"]) == completed, "Checkpoint history length mismatch.")
    for index, epoch in enumerate(history["epochs"], 1):
        _require(epoch["epoch"] == index and epoch["train"]["optimizer_updates"] == plan.optimizer_steps_per_epoch,
                 "Checkpoint epoch history mismatch.")
        _require([u["optimizer_step"] for u in epoch["train"]["updates"]] ==
                 list(range((index - 1) * plan.optimizer_steps_per_epoch + 1,
                            index * plan.optimizer_steps_per_epoch + 1)),
                 "Checkpoint optimizer step history mismatch.")
    state = payload["model_state_dict"]
    current = model.state_dict()
    _require(set(state) == set(current), "Checkpoint state keys differ.")
    for name, tensor in state.items():
        _require(isinstance(tensor, torch.Tensor) and tensor.shape == current[name].shape
                 and tensor.dtype == current[name].dtype and bool(tensor.isfinite().all()),
                 "Invalid checkpoint tensor: " + name)
    for aliases in _parameter_aliases(model):
        _require(all(torch.equal(state[aliases[0]], state[name]) for name in aliases),
                 "Checkpoint tied parameter values differ.")
    model.load_state_dict(state, strict=True)
    _require(compute_model_state_sha256(model) == payload["model_state_sha256"],
             "Fine-tuning checkpoint model fingerprint mismatch.")
    expected_groups = optimizer.state_dict()["param_groups"]
    saved_groups = payload["optimizer_state_dict"]["param_groups"]
    _require(len(saved_groups) == len(expected_groups), "AdamW group count mismatch.")
    for saved, expected in zip(saved_groups, expected_groups):
        for key in expected:
            if key != "lr":
                _require(saved.get(key) == expected[key], "AdamW group mismatch: " + key)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    _require(isinstance(optimizer, torch.optim.AdamW), "Checkpoint optimizer must be AdamW.")
    for group in optimizer.param_groups:
        _require(tuple(group["betas"]) == plan.betas and group["eps"] == plan.epsilon
                 and group["weight_decay"] in (0.0, plan.weight_decay),
                 "Checkpoint optimizer configuration mismatch.")
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if step:
                _require(set(("step", "exp_avg", "exp_avg_sq")).issubset(state),
                         "Missing AdamW state.")
                _require(float(state["step"]) == step, "AdamW step count mismatch.")
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = state[key]
                    _require(moment.shape == parameter.shape and moment.dtype == parameter.dtype
                             and bool(moment.isfinite().all()), "Invalid AdamW moment.")
            else:
                _require(not state, "Unexpected optimizer state at step zero.")
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    _require(scheduler.completed_steps == step, "Scheduler step count mismatch.")
    opt.verify_parameter_finiteness(model, strict=True)
    _restore_rng(payload["rng_state"], device)
    return completed, history


def execute_fine_tuning(*, base_model, train_dataset, validation_dataset, plan,
                        authorization, device, source_identity,
                        resume_checkpoint=None, checkpoint_callback=None,
                        progress_callback=None):
    """Run only explicitly authorized full-parameter FP32 fine-tuning.

    Source identity must contain base_model_state_sha256, base_checkpoint_sha256,
    tokenizer_sha256, train_dataset_sha256, validation_dataset_sha256 and
    fine_tuning_config_sha256. Checkpoint callbacks receive detached CPU payloads
    at completed epoch boundaries. The caller owns atomic checkpoint persistence
    and must supply a trusted, previously verified resume payload.
    """
    gate = _guard(authorization, device)
    import torch
    from . import optimization as opt

    validate_training_plan(plan)
    _require(torch.are_deterministic_algorithms_enabled()
             and not torch.is_deterministic_algorithms_warn_only_enabled(),
             "Strict deterministic algorithms must be enabled.")
    _require(not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
             and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
             and torch.get_float32_matmul_precision() == "highest",
             "Deterministic FP32 backend settings are required.")
    identity = deepcopy(dict(source_identity))
    for key in ("base_model_state_sha256", "base_checkpoint_sha256", "tokenizer_sha256",
                "train_dataset_sha256", "validation_dataset_sha256", "fine_tuning_config_sha256"):
        _require(_valid_digest(identity.get(key)), "Missing or invalid source digest: " + key)
    if gate["authorization_mode"] == "approved_procedural_exception":
        evidence = authorization["procedural_exception_evidence"]
        for key in ("policy_amendment_sha256", "eligibility_report_sha256",
                    "authorization_report_sha256", "fine_tuning_config_sha256",
                    "train_dataset_sha256", "validation_dataset_sha256"):
            _require(identity.get(key) == evidence[key], "Authorization identity mismatch: " + key)
        identity["authorization_mode"] = gate["authorization_mode"]
        identity["procedural_exception_evidence_sha256"] = _sha256(evidence)
        identity["benchmark_contamination_verified"] = False
    identity["training_plan_sha256"] = _sha256(asdict(plan))
    base_sha = identity["base_model_state_sha256"]
    _base_status(base_model, base_sha)
    _verify_dataset(train_dataset, identity["train_dataset_sha256"], plan.train_samples)
    _verify_dataset(validation_dataset, identity["validation_dataset_sha256"], plan.validation_samples)
    _require(not set(train_dataset.record_ids).intersection(validation_dataset.record_ids),
             "Train and validation record IDs overlap.")
    _guard(authorization, device)
    authorization_digest = _sha256(dict(authorization))
    def guard_unchanged():
        _require(_sha256(dict(authorization)) == authorization_digest,
                 "Training authorization changed during execution.")
        return _guard(authorization, device)
    original_rng = _capture_rng(device)
    model = None
    try:
        _seed(plan.seed, device)
        model = _create_training_model(base_model, device)
        optimizer, scheduler = _create_optimization(model, base_model, plan)
        def validate_result(metrics, dataset, expected_batches):
            _require(metrics["examples"] == len(dataset) and
                     metrics["supervised_tokens"] == dataset.supervised_tokens and
                     metrics["micro_batches"] == expected_batches,
                     "Epoch dataset coverage mismatch.")

        def run_validation():
            loader, _ = _make_loader(validation_dataset, plan, 0, False)
            metrics = _evaluate(model, loader, device, plan)
            validate_result(metrics, validation_dataset, plan.validation_micro_batches_per_epoch)
            return metrics

        start_epoch = 0
        if resume_checkpoint is None:
            history = {"baseline_validation": run_validation(), "epochs": []}
        else:
            start_epoch, history = _restore_checkpoint(
                resume_checkpoint, model, optimizer, scheduler, plan, identity, device
            )
        for epoch_index in range(start_epoch, plan.epochs):
            guard_unchanged()
            loader, sampler = _make_loader(train_dataset, plan, epoch_index, True)
            train = _train_epoch(
                model, loader, optimizer, scheduler, device, plan,
                before_update=guard_unchanged,
            )
            validate_result(train, train_dataset, plan.train_micro_batches_per_epoch)
            _require(train["optimizer_updates"] == plan.optimizer_steps_per_epoch,
                     "Epoch optimizer step budget mismatch.")
            _require(scheduler.completed_steps == (epoch_index + 1) * plan.optimizer_steps_per_epoch,
                     "Global optimizer step budget mismatch.")
            validation = run_validation()
            history["epochs"].append({
                "epoch": epoch_index + 1, "sampler_order_sha256": sampler.get_order_sha256(),
                "train": train, "validation": validation,
            })
            _base_status(base_model, base_sha)
            opt.verify_model_isolation(model, base_model, strict=True)
            _verify_dataset(train_dataset, identity["train_dataset_sha256"], plan.train_samples)
            _verify_dataset(validation_dataset, identity["validation_dataset_sha256"], plan.validation_samples)
            if checkpoint_callback is not None or progress_callback is not None:
                callback_rng = _capture_rng(device)
                try:
                    if checkpoint_callback is not None:
                        checkpoint_callback(_checkpoint_payload(
                            model, optimizer, scheduler, plan, identity, history, device
                        ))
                    if progress_callback is not None:
                        progress_callback(deepcopy(history["epochs"][-1]))
                finally:
                    _restore_rng(callback_rng, device)
        guard_unchanged()
        _require(scheduler.completed_steps == plan.total_optimizer_steps, "Training step budget mismatch.")
        model.eval()
        final_checkpoint = _checkpoint_payload(model, optimizer, scheduler, plan, identity, history, device)
        return {
            "status": "COMPLETED", "authorization": gate, "training_model": model,
            "optimizer": optimizer, "scheduler": scheduler, "history": history,
            "final_validation": deepcopy(history["epochs"][-1]["validation"]),
            "completed_epochs": plan.epochs,
            "optimizer_updates": scheduler.completed_steps,
            "pretrained_parameter_updates": 0, "checkpoint_state": final_checkpoint,
        }
    finally:
        if model is not None:
            model.zero_grad(set_to_none=True)
        _restore_rng(original_rng, device)
        _base_status(base_model, base_sha)


def run_configuration_tests(strict=True):
    """Run pure Python checks without importing PyTorch or creating models."""
    from dataclasses import replace

    test = TrainingPlan(1, 4, 4, 950, 50, 60, 3)
    full = TrainingPlan(3, 8, 8, 95000, 5000, 4455, 223)
    approvals = {key: True for key in _REQUIRED_TRUE}
    approvals["allow_contamination_policy_override"] = False
    checks = {
        "test_plan_valid": validate_training_plan(test)["passed"],
        "test_micro_batches": test.train_micro_batches_per_epoch == 238,
        "test_validation_batches": test.validation_micro_batches_per_epoch == 13,
        "test_partial_accumulation": test.train_micro_batches_per_epoch % 4 == 2,
        "full_plan_valid": validate_training_plan(full)["passed"],
        "full_epoch_updates": full.optimizer_steps_per_epoch == 1485,
        "bad_step_budget_rejected": not validate_training_plan(replace(test, total_optimizer_steps=59), False)["passed"],
        "bad_precision_rejected": not validate_training_plan(replace(test, precision="fp16"), False)["passed"],
        "bad_workers_rejected": not validate_training_plan(replace(test, num_workers=1), False)["passed"],
        "cpu_blocked": not evaluate_training_authorization(approvals, "cpu")["authorized"],
        "missing_authorization_blocked": not evaluate_training_authorization({}, "cuda")["authorized"],
        "override_blocked": not evaluate_training_authorization(
            dict(approvals, allow_contamination_policy_override=True), "cuda")["authorized"],
        "disabled_requirement_blocked": not evaluate_training_authorization(
            dict(approvals, require_contamination_verification=False), "cuda")["authorized"],
        "non_boolean_approval_blocked": not evaluate_training_authorization(
            dict(approvals, fine_tuning_requested=1), "cuda")["authorized"],
    }
    for key in _REQUIRED_TRUE:
        checks["missing_" + key + "_blocked"] = not evaluate_training_authorization(
            {k: v for k, v in approvals.items() if k != key}, "cuda"
        )["authorized"]
        checks["false_" + key + "_blocked"] = not evaluate_training_authorization(
            dict(approvals, **{key: False}), "cuda"
        )["authorized"]
    try:
        execute_fine_tuning(base_model=None, train_dataset=None, validation_dataset=None,
                            plan=test, authorization={}, device="cuda", source_identity={})
    except PermissionError:
        checks["production_gate_before_model_access"] = True
    else:
        checks["production_gate_before_model_access"] = False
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
    exception = dict(approvals, authorization_mode="approved_procedural_exception",
                     benchmark_contamination_verified=False, procedural_exception_evidence=evidence)
    valid = evaluate_training_authorization(exception, "cpu")
    checks["exception_policy_valid_without_cuda"] = all(v for k, v in valid["checks"].items()
        if k not in ("cuda_device_requested", "actual_cuda_available"))
    checks["exception_cpu_blocked"] = not valid["authorized"]
    checks["exception_not_contamination_verified"] = valid["benchmark_contamination_verified"] is False
    for key in evidence:
        mutated = deepcopy(exception)
        del mutated["procedural_exception_evidence"][key]
        result = evaluate_training_authorization(mutated, "cpu")
        checks["exception_missing_" + key] = any(not v for k, v in result["checks"].items()
            if k not in ("cuda_device_requested", "actual_cuda_available"))
    for key, value in (("approved", 1), ("eligible", False), ("exact_matches", 1),
                       ("near_duplicate_matches", 0), ("allow_contamination_free_claims", True),
                       ("reference_downloads_performed", True), ("llm_generated_examples_used", True)):
        mutated = deepcopy(exception)
        mutated["procedural_exception_evidence"][key] = value
        result = evaluate_training_authorization(mutated, "cpu")
        checks["exception_invalid_" + key] = any(not v for k, v in result["checks"].items()
            if k not in ("cuda_device_requested", "actual_cuda_available"))
    checks["detected_contamination_rejected"] = not evaluate_training_authorization(
        dict(exception, detected_contamination=True), "cpu")["checks"]["no_detected_contamination"]
    report = _report(checks)
    if strict:
        _require(report["passed"], "Configuration self-tests failed.")
    return report


def run_self_tests(seed=42, strict=True):
    """Exercise the production training engine exclusively on tiny synthetic models."""
    import torch
    from ..checkpoint import compute_model_state_sha256
    from . import optimization as opt

    checks = dict(run_configuration_tests()["checks"])
    device = torch.device("cpu")
    rng = _capture_rng(device)
    try:
        _seed(seed, device)
        base = opt.SyntheticCausalModel().eval().requires_grad_(False)
        base_sha = compute_model_state_sha256(base)
        ids, labels = opt.build_loss_test_data()
        batches = [
            {"input_ids": ids[i:i+1].clone(), "labels": labels[i:i+1].clone(),
             "labels_shifted": False,
             "supervised_tokens": int((labels[i:i+1, 1:] != IGNORE_INDEX).sum())}
            for i in range(len(ids))
        ]
        plan = TrainingPlan(2, 1, 2, 3, 3, 4, 1, seed=seed,
                            vocab_size=16, max_sequence_length=8, pad_to_multiple_of=1)
        validate_training_plan(plan)
        identity = {"synthetic_only": True}
        def new_components():
            model = _create_training_model(base, device)
            optimizer, scheduler = _create_optimization(model, base, plan)
            return model, optimizer, scheduler

        def epoch(model, optimizer, scheduler):
            result = _train_epoch(model, batches, optimizer, scheduler, device, plan,
                                  before_update=lambda: None, validate=False)
            val = _evaluate(model, batches, device, plan, validate=False)
            return {"train": result, "validation": val}

        accumulated, _, _ = new_components()
        combined, _, _ = new_components()
        accumulated.train()
        combined.train()
        for batch in batches:
            result = _loss(accumulated, batch, device, plan, validate=False)
            opt.compute_accumulation_loss(
                result["loss_sum"], batch["supervised_tokens"], 8
            ).backward()
        full_loss = torch.nn.functional.cross_entropy(
            combined(ids)[:, :-1, :].reshape(-1, plan.vocab_size),
            labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX, reduction="mean",
        )
        full_loss.backward()
        checks["token_weighted_gradient_equivalence"] = all(
            torch.allclose(a.grad, b.grad, atol=1e-6, rtol=1e-5)
            for a, b in zip(accumulated.parameters(), combined.parameters())
        )

        model, optimizer, scheduler = new_components()
        baseline = _evaluate(model, batches, device, plan, validate=False)
        history = {"baseline_validation": baseline, "epochs": []}
        first = epoch(model, optimizer, scheduler)
        first["epoch"] = 1
        history["epochs"].append(first)
        checkpoint = _checkpoint_payload(model, optimizer, scheduler, plan, identity, history, device)
        checks["baseline_token_weighted"] = baseline["supervised_tokens"] == 8
        checks["first_epoch_updates"] = first["train"]["optimizer_updates"] == 2
        checks["partial_group_processed"] = [u["micro_batches"] for u in first["train"]["updates"]] == [2, 1]
        checks["unequal_token_groups_accounted"] = [u["supervised_tokens"] for u in first["train"]["updates"]] == [6, 2]
        checks["clone_updated"] = compute_model_state_sha256(model) != base_sha
        checks["base_unchanged"] = compute_model_state_sha256(base) == base_sha
        checks["base_frozen"] = all(not p.requires_grad and p.grad is None for p in base.parameters())
        checks["weight_tying_preserved"] = _parameter_aliases(base) == _parameter_aliases(model)
        second = epoch(model, optimizer, scheduler)
        final_sha = compute_model_state_sha256(model)
        checks["checkpoint_snapshot_independent"] = checkpoint["model_state_sha256"] != final_sha
        resumed, resumed_opt, resumed_sched = new_components()
        completed, restored_history = _restore_checkpoint(
            checkpoint, resumed, resumed_opt, resumed_sched, plan, identity, device
        )
        checks["resume_position"] = completed == 1 and resumed_sched.completed_steps == 2
        checks["resume_history"] = restored_history == history
        replay = epoch(resumed, resumed_opt, resumed_sched)
        checks["resume_model_exact"] = compute_model_state_sha256(resumed) == final_sha
        checks["resume_metrics_exact"] = replay == second
        checks["resume_scheduler_exact"] = resumed_sched.state_dict() == scheduler.state_dict()
        checks["all_updates_completed"] = resumed_sched.completed_steps == 4
        checks["gradient_cleanup"] = all(p.grad is None for p in resumed.parameters())

        blocked, blocked_opt, blocked_sched = new_components()
        blocked_sha = compute_model_state_sha256(blocked)
        def deny():
            raise PermissionError("Synthetic authorization denial.")
        try:
            _train_epoch(blocked, batches, blocked_opt, blocked_sched, device, plan,
                         before_update=deny, validate=False)
        except PermissionError:
            checks["denial_blocks_optimizer_update"] = (
                compute_model_state_sha256(blocked) == blocked_sha
                and blocked_sched.completed_steps == 0
                and len(blocked_opt.state) == 0
                and all(p.grad is None for p in blocked.parameters())
            )
        else:
            checks["denial_blocks_optimizer_update"] = False

        bad = dict(checkpoint, identity={"synthetic_only": False})
        try:
            _restore_checkpoint(bad, blocked, blocked_opt, blocked_sched, plan, identity, device)
        except RuntimeError:
            checks["resume_identity_mismatch_rejected"] = True
        else:
            checks["resume_identity_mismatch_rejected"] = False
        _base_status(base, base_sha)
    finally:
        _restore_rng(rng, device)
    restored_rng = _capture_rng(device)
    checks["python_rng_preserved"] = restored_rng["python"] == rng["python"]
    checks["numpy_rng_preserved"] = restored_rng["numpy"] == rng["numpy"]
    checks["torch_rng_preserved"] = torch.equal(restored_rng["torch_cpu"], rng["torch_cpu"])
    report = _report(checks)
    report["synthetic_only"] = True
    report["pretrained_parameter_updates"] = 0
    if strict:
        _require(report["passed"], "Training self-tests failed: " + ", ".join(report["failed_checks"]))
    return report


def get_module_metadata():
    return {
        "module_version": MODULE_VERSION,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "precision": "fp32",
        "loss_supervision": "response_only",
        "accumulation": "supervised_token_weighted",
        "resume_granularity": "completed_epoch",
        "mandatory_contamination_verification": False,
        "default_contamination_verification_required": True,
        "scoped_procedural_exception_supported": True,
        "contamination_override_supported": False,
        "synthetic_self_tests_isolated": True,
    }


# References --> ChatGPT
