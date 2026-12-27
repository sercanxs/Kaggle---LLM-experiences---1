"""
Optimization utilities for procedural reasoning fine-tuning.

This module implements AdamW parameter grouping, deterministic
linear warmup and cosine decay, causal response-only loss,
token-weighted gradient accumulation, gradient clipping,
and optimization integrity verification.

Module self-tests use isolated synthetic models.

The original pretrained model must never be passed directly
to the fine-tuning optimizer.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. MODULE CONFIGURATION
# ============================================================

MODULE_VERSION = "1.0.0"

IGNORE_INDEX = -100

DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_MIN_LEARNING_RATE = 2e-6

DEFAULT_WEIGHT_DECAY = 0.01

DEFAULT_BETAS = (0.9, 0.999)
DEFAULT_EPSILON = 1e-8

DEFAULT_MAX_GRAD_NORM = 1.0

DEFAULT_SEED = 42


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_optimization_configuration(
    learning_rate,
    min_learning_rate,
    weight_decay,
    betas,
    epsilon,
    max_grad_norm,
    total_steps,
    warmup_steps,
    strict=True,
):
    """Validate numerical optimization hyperparameters."""

    checks = {
        "learning_rate_valid": (
            math.isfinite(learning_rate)
            and learning_rate > 0
        ),

        "minimum_learning_rate_valid": (
            math.isfinite(min_learning_rate)
            and 0 <= min_learning_rate <= learning_rate
        ),

        "weight_decay_valid": (
            math.isfinite(weight_decay)
            and weight_decay >= 0
        ),

        "adam_betas_valid": (
            len(betas) == 2
            and all(
                math.isfinite(beta)
                and 0 <= beta < 1
                for beta in betas
            )
        ),

        "adam_epsilon_valid": (
            math.isfinite(epsilon)
            and epsilon > 0
        ),

        "gradient_clipping_valid": (
            math.isfinite(max_grad_norm)
            and max_grad_norm > 0
        ),

        "total_steps_valid": (
            type(total_steps) is int
            and total_steps > 0
        ),

        "warmup_steps_valid": (
            type(warmup_steps) is int
            and type(total_steps) is int
            and 0 <= warmup_steps < total_steps
        ),
    }

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    report = {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": failed_checks,
        "passed": not failed_checks,
    }

    if strict and not report["passed"]:

        raise ValueError(
            "Invalid optimization configuration: "
            + ", ".join(failed_checks)
        )

    return report


# ============================================================
# 3. BASE MODEL PROTECTION
# ============================================================

def verify_model_isolation(
    training_model,
    protected_base_model,
    strict=True,
):
    """Verify independent parameter and buffer storage."""

    if not isinstance(training_model, nn.Module):

        raise TypeError(
            "Training model must be a PyTorch module."
        )

    if not isinstance(protected_base_model, nn.Module):

        raise TypeError(
            "Protected model must be a PyTorch module."
        )

    training_parameters = list(
        training_model.parameters()
    )

    protected_parameters = list(
        protected_base_model.parameters()
    )

    training_parameter_ids = {
        id(parameter)
        for parameter in training_parameters
    }

    protected_parameter_ids = {
        id(parameter)
        for parameter in protected_parameters
    }

    def collect_storage_addresses(module):

        tensors = (
            list(module.parameters())
            + list(module.buffers())
        )

        return {
            (
                str(tensor.device),
                tensor.untyped_storage().data_ptr(),
            )
            for tensor in tensors
            if tensor.numel() > 0
        }

    training_storage = collect_storage_addresses(
        training_model
    )

    protected_storage = collect_storage_addresses(
        protected_base_model
    )

    checks = {
        "different_model_instances": (
            training_model is not protected_base_model
        ),

        "training_parameters_present": (
            bool(training_parameters)
        ),

        "protected_parameters_present": (
            bool(protected_parameters)
        ),

        "parameter_objects_disjoint": (
            not training_parameter_ids.intersection(
                protected_parameter_ids
            )
        ),

        "tensor_storage_disjoint": (
            not training_storage.intersection(
                protected_storage
            )
        ),

        "protected_model_frozen": all(
            not parameter.requires_grad
            for parameter in protected_parameters
        ),

        "protected_model_gradients_absent": all(
            parameter.grad is None
            for parameter in protected_parameters
        ),

        "protected_model_evaluation_mode": (
            not protected_base_model.training
        ),
    }

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    report = {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": failed_checks,
        "passed": not failed_checks,
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "Base model isolation failed: "
            + ", ".join(failed_checks)
        )

    return report


# ============================================================
# 4. ADAMW PARAMETER GROUPS
# ============================================================

def build_parameter_groups(
    model,
    weight_decay=DEFAULT_WEIGHT_DECAY,
):
    """
    Separate weight-decayed and non-decayed parameters.

    Matrix-valued parameters receive weight decay.
    Biases and one-dimensional parameters do not.

    Tied parameters are included exactly once.
    """

    if (
        not math.isfinite(weight_decay)
        or weight_decay < 0
    ):

        raise ValueError(
            "Weight decay must be finite and nonnegative."
        )

    decay_parameters = []
    no_decay_parameters = []

    decay_names = []
    no_decay_names = []

    frozen_names = []

    observed_parameter_ids = set()

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            frozen_names.append(name)

            continue

        parameter_id = id(parameter)

        if parameter_id in observed_parameter_ids:

            continue

        observed_parameter_ids.add(
            parameter_id
        )

        if (
            parameter.ndim < 2
            or name.endswith(".bias")
            or name == "bias"
        ):

            no_decay_parameters.append(
                parameter
            )

            no_decay_names.append(name)

        else:

            decay_parameters.append(
                parameter
            )

            decay_names.append(name)

    if not observed_parameter_ids:

        raise ValueError(
            "No trainable parameters were found."
        )

    parameter_groups = []

    if decay_parameters:

        parameter_groups.append({
            "params": decay_parameters,
            "weight_decay": float(weight_decay),
            "group_name": "decay",
        })

    if no_decay_parameters:

        parameter_groups.append({
            "params": no_decay_parameters,
            "weight_decay": 0.0,
            "group_name": "no_decay",
        })

    grouped_parameters = [
        parameter
        for group in parameter_groups
        for parameter in group["params"]
    ]

    grouped_parameter_ids = [
        id(parameter)
        for parameter in grouped_parameters
    ]

    expected_trainable_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    decay_parameter_count = sum(
        parameter.numel()
        for parameter in decay_parameters
    )

    no_decay_parameter_count = sum(
        parameter.numel()
        for parameter in no_decay_parameters
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    checks = {
        "trainable_parameters_present": (
            trainable_parameter_count > 0
        ),

        "all_trainable_parameters_grouped": (
            set(grouped_parameter_ids)
            == expected_trainable_ids
        ),

        "duplicate_parameters_absent": (
            len(grouped_parameter_ids)
            == len(set(grouped_parameter_ids))
        ),

        "frozen_parameters_excluded": all(
            parameter.requires_grad
            for parameter in grouped_parameters
        ),

        "parameter_count_preserved": (
            decay_parameter_count
            + no_decay_parameter_count
            == trainable_parameter_count
        ),

        "decay_parameter_dimensions_valid": all(
            parameter.ndim >= 2
            for parameter in decay_parameters
        ),

        "decay_groups_disjoint": (
            not {
                id(parameter)
                for parameter in decay_parameters
            }.intersection({
                id(parameter)
                for parameter in no_decay_parameters
            })
        ),
    }

    if not all(checks.values()):

        raise RuntimeError(
            "Optimizer parameter grouping failed."
        )

    report = {
        "decay_parameter_names": decay_names,
        "no_decay_parameter_names": no_decay_names,
        "frozen_parameter_names": frozen_names,

        "decay_parameter_tensors": len(
            decay_parameters
        ),

        "no_decay_parameter_tensors": len(
            no_decay_parameters
        ),

        "decay_parameter_count": (
            decay_parameter_count
        ),

        "no_decay_parameter_count": (
            no_decay_parameter_count
        ),

        "trainable_parameter_count": (
            trainable_parameter_count
        ),

        "weight_decay": float(weight_decay),

        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    return parameter_groups, report


# ============================================================
# 5. ADAMW OPTIMIZER CONSTRUCTION
# ============================================================

def create_optimizer(
    training_model,
    protected_base_model,
    learning_rate=DEFAULT_LEARNING_RATE,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    betas=DEFAULT_BETAS,
    epsilon=DEFAULT_EPSILON,
):
    """Create AdamW for an isolated trainable model."""

    isolation_report = verify_model_isolation(
        training_model=training_model,
        protected_base_model=protected_base_model,
        strict=True,
    )

    if (
        not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):

        raise ValueError(
            "Invalid optimizer learning rate."
        )

    if (
        len(betas) != 2
        or not all(
            math.isfinite(beta)
            and 0 <= beta < 1
            for beta in betas
        )
    ):

        raise ValueError(
            "Invalid AdamW beta configuration."
        )

    if (
        not math.isfinite(epsilon)
        or epsilon <= 0
    ):

        raise ValueError(
            "Invalid AdamW epsilon."
        )

    parameter_groups, grouping_report = (
        build_parameter_groups(
            model=training_model,
            weight_decay=weight_decay,
        )
    )

    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=learning_rate,
        betas=tuple(betas),
        eps=epsilon,
        foreach=False,
        fused=False,
        amsgrad=False,
        maximize=False,
    )

    optimizer_parameter_ids = [
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    protected_parameter_ids = {
        id(parameter)
        for parameter in protected_base_model.parameters()
    }

    expected_parameter_ids = {
        id(parameter)
        for parameter in training_model.parameters()
        if parameter.requires_grad
    }

    checks = {
        "optimizer_type_correct": (
            isinstance(
                optimizer,
                torch.optim.AdamW,
            )
        ),

        "model_isolation_verified": (
            isolation_report["passed"]
        ),

        "parameter_grouping_verified": (
            grouping_report["passed"]
        ),

        "all_trainable_parameters_registered": (
            set(optimizer_parameter_ids)
            == expected_parameter_ids
        ),

        "protected_parameters_excluded": (
            not set(optimizer_parameter_ids)
            .intersection(protected_parameter_ids)
        ),

        "optimizer_parameters_unique": (
            len(optimizer_parameter_ids)
            == len(set(optimizer_parameter_ids))
        ),

        "learning_rate_correct": all(
            group["lr"] == learning_rate
            for group in optimizer.param_groups
        ),

        "weight_decay_groups_correct": all(
            group["weight_decay"]
            == (
                weight_decay
                if group["group_name"] == "decay"
                else 0.0
            )
            for group in optimizer.param_groups
        ),

        "optimizer_state_initially_empty": (
            len(optimizer.state) == 0
        ),

        "foreach_disabled": all(
            group["foreach"] is False
            for group in optimizer.param_groups
        ),

        "fused_optimizer_disabled": all(
            group["fused"] is False
            for group in optimizer.param_groups
        ),
    }

    if not all(checks.values()):

        raise RuntimeError(
            "Optimizer construction verification failed."
        )

    report = {
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "betas": list(betas),
        "epsilon": epsilon,

        "parameter_grouping": grouping_report,
        "model_isolation": isolation_report,

        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),

        "parameter_updates": 0,
    }

    return optimizer, report


# ============================================================
# 6. LEARNING RATE CALCULATION
# ============================================================

def calculate_learning_rate(
    update_step,
    total_steps,
    warmup_steps,
    learning_rate=DEFAULT_LEARNING_RATE,
    min_learning_rate=DEFAULT_MIN_LEARNING_RATE,
):
    """
    Calculate the learning rate for a one-based update index.

    The first optimizer update uses update_step=1.

    Warmup reaches the peak learning rate at warmup_steps.
    Cosine decay reaches the minimum at total_steps.
    """

    if (
        type(total_steps) is not int
        or total_steps <= 0
    ):

        raise ValueError(
            "Invalid total optimizer steps."
        )

    if (
        type(warmup_steps) is not int
        or not 0 <= warmup_steps < total_steps
    ):

        raise ValueError(
            "Invalid warmup steps."
        )

    if (
        type(update_step) is not int
        or not 1 <= update_step <= total_steps
    ):

        raise ValueError(
            "Update step is outside the schedule."
        )

    if (
        not math.isfinite(learning_rate)
        or learning_rate <= 0
        or not math.isfinite(min_learning_rate)
        or not 0 <= min_learning_rate <= learning_rate
    ):

        raise ValueError(
            "Invalid learning rate bounds."
        )

    if (
        warmup_steps > 0
        and update_step <= warmup_steps
    ):

        return float(
            learning_rate
            * update_step
            / warmup_steps
        )

    if warmup_steps > 0:

        progress = (
            update_step - warmup_steps
        ) / (
            total_steps - warmup_steps
        )

    elif total_steps > 1:

        progress = (
            update_step - 1
        ) / (
            total_steps - 1
        )

    else:

        # A single-update schedule uses the peak rate.

        return float(learning_rate)

    progress = min(
        1.0,
        max(0.0, progress),
    )

    cosine_factor = 0.5 * (
        1.0 + math.cos(
            math.pi * progress
        )
    )

    return float(
        min_learning_rate
        + (
            learning_rate
            - min_learning_rate
        ) * cosine_factor
    )


# ============================================================
# 7. COMPLETE SCHEDULE VERIFICATION
# ============================================================

def build_learning_rate_schedule(
    total_steps,
    warmup_steps,
    learning_rate=DEFAULT_LEARNING_RATE,
    min_learning_rate=DEFAULT_MIN_LEARNING_RATE,
):
    """Construct and verify every planned learning rate."""

    schedule = [
        calculate_learning_rate(
            update_step=step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            min_learning_rate=min_learning_rate,
        )
        for step in range(
            1,
            total_steps + 1,
        )
    ]

    peak_index = (
        warmup_steps - 1
        if warmup_steps > 0
        else 0
    )

    checks = {
        "schedule_length_correct": (
            len(schedule) == total_steps
        ),

        "learning_rates_finite": all(
            math.isfinite(value)
            for value in schedule
        ),

        "learning_rates_nonnegative": all(
            value >= 0
            for value in schedule
        ),

        "peak_learning_rate_correct": (
            math.isclose(
                schedule[peak_index],
                learning_rate,
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ),

        "maximum_learning_rate_respected": all(
            value <= learning_rate + 1e-15
            for value in schedule
        ),

        "warmup_monotonic": all(
            schedule[index]
            <= schedule[index + 1]
            for index in range(peak_index)
        ),

        "cosine_decay_monotonic": all(
            schedule[index]
            >= schedule[index + 1]
            for index in range(
                peak_index,
                len(schedule) - 1,
            )
        ),

        "decay_minimum_respected": all(
            value >= min_learning_rate - 1e-15
            for value in schedule[peak_index:]
        ),

        "final_learning_rate_correct": (
            math.isclose(
                schedule[-1],
                (
                    min_learning_rate
                    if total_steps > 1
                    else learning_rate
                ),
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ),
    }

    if not all(checks.values()):

        raise RuntimeError(
            "Learning rate schedule verification failed."
        )

    report = {
        "scheduler": "linear_warmup_cosine_decay",
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "decay_steps": (
            total_steps - warmup_steps
        ),

        "peak_learning_rate": learning_rate,
        "minimum_learning_rate": min_learning_rate,

        "first_update_learning_rate": schedule[0],
        "last_update_learning_rate": schedule[-1],

        "learning_rates": schedule,

        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    return schedule, report


# ============================================================
# 8. SUCCESSFUL-UPDATE LEARNING RATE SCHEDULER
# ============================================================

class WarmupCosineScheduler:
    """
    Explicit successful-update learning rate scheduler.

    The next update learning rate is installed before
    the corresponding optimizer update.

    The scheduler advances only after a successful
    optimizer update has been completed.
    """

    def __init__(
        self,
        optimizer,
        total_steps,
        warmup_steps,
        learning_rate=DEFAULT_LEARNING_RATE,
        min_learning_rate=DEFAULT_MIN_LEARNING_RATE,
    ):

        self.optimizer = optimizer

        self.total_steps = total_steps
        self.warmup_steps = warmup_steps

        self.learning_rate = learning_rate

        self.min_learning_rate = (
            min_learning_rate
        )

        schedule, report = (
            build_learning_rate_schedule(
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                learning_rate=learning_rate,
                min_learning_rate=min_learning_rate,
            )
        )

        self.schedule = tuple(schedule)

        self.schedule_report = report

        self.completed_steps = 0

        self._apply_current_learning_rate()

    def _apply_current_learning_rate(self):

        schedule_index = min(
            self.completed_steps,
            self.total_steps - 1,
        )

        learning_rate = self.schedule[
            schedule_index
        ]

        for group in self.optimizer.param_groups:

            group["lr"] = learning_rate

    def get_last_lr(self):
        """Return the currently installed learning rates."""

        return [
            group["lr"]
            for group in self.optimizer.param_groups
        ]

    def get_next_update_lr(self):
        """Return the rate for the next permitted update."""

        if self.completed_steps >= self.total_steps:

            raise RuntimeError(
                "The optimization schedule is complete."
            )

        return self.schedule[
            self.completed_steps
        ]

    def step(self):
        """
        Advance after a successful optimizer update.

        Do not call this method after a skipped update.
        """

        if self.completed_steps >= self.total_steps:

            raise RuntimeError(
                "Scheduler step budget exceeded."
            )

        self.completed_steps += 1

        self._apply_current_learning_rate()

    def state_dict(self):
        """Return serializable scheduler state."""

        return {
            "module_version": MODULE_VERSION,

            "scheduler": (
                "linear_warmup_cosine_decay"
            ),

            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,

            "learning_rate": self.learning_rate,

            "min_learning_rate": (
                self.min_learning_rate
            ),

            "completed_steps": (
                self.completed_steps
            ),
        }

    def load_state_dict(self, state):
        """Restore a compatible scheduler state."""

        expected_state = self.state_dict()

        for key in (
            "module_version",
            "scheduler",
            "total_steps",
            "warmup_steps",
            "learning_rate",
            "min_learning_rate",
        ):

            if state.get(key) != expected_state[key]:

                raise ValueError(
                    f"Scheduler state mismatch: {key}"
                )

        completed_steps = state.get(
            "completed_steps"
        )

        if (
            type(completed_steps) is not int
            or not 0 <= completed_steps <= self.total_steps
        ):

            raise ValueError(
                "Invalid restored scheduler step."
            )

        self.completed_steps = completed_steps

        self._apply_current_learning_rate()


def create_scheduler(
    optimizer,
    total_steps,
    warmup_steps,
    learning_rate=DEFAULT_LEARNING_RATE,
    min_learning_rate=DEFAULT_MIN_LEARNING_RATE,
):
    """Construct a verified warmup-cosine scheduler."""

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        min_learning_rate=min_learning_rate,
    )

    report = deepcopy(
        scheduler.schedule_report
    )

    report["completed_steps"] = (
        scheduler.completed_steps
    )

    report["installed_learning_rates"] = (
        scheduler.get_last_lr()
    )

    report["parameter_updates"] = 0

    return scheduler, report


# ============================================================
# 9. CAUSAL LABEL SHIFTING
# ============================================================

def prepare_causal_loss_inputs(
    logits,
    labels,
    ignore_index=IGNORE_INDEX,
    labels_shifted=False,
):
    """
    Align next-token predictions with unshifted labels.

    Logits at position t predict the token at t+1.
    """

    if labels_shifted is not False:

        raise ValueError(
            "Pre-shifted labels are not supported."
        )

    if logits.ndim != 3:

        raise ValueError(
            "Logits must have shape [B, T, V]."
        )

    if labels.ndim != 2:

        raise ValueError(
            "Labels must have shape [B, T]."
        )

    if logits.shape[:2] != labels.shape:

        raise ValueError(
            "Logit and label dimensions do not match."
        )

    if (
        logits.shape[0] <= 0
        or logits.shape[1] < 2
        or logits.shape[2] <= 1
    ):

        raise ValueError(
            "Invalid causal loss dimensions."
        )

    if labels.dtype != torch.long:

        raise TypeError(
            "Labels must use torch.long."
        )

    if not logits.is_floating_point():

        raise TypeError(
            "Logits must be floating-point tensors."
        )

    if logits.device != labels.device:

        raise ValueError(
            "Logits and labels must share a device."
        )

    if ignore_index != IGNORE_INDEX:

        raise ValueError(
            "Unexpected loss ignore index."
        )

    if not labels[:, 0].eq(ignore_index).all().item():

        raise ValueError(
            "The first label must be ignored."
        )

    shifted_logits = logits[:, :-1, :]

    shifted_labels = labels[:, 1:]

    supervised_mask = shifted_labels.ne(
        ignore_index
    )

    supervised_token_count = int(
        supervised_mask.sum().item()
    )

    if supervised_token_count <= 0:

        raise ValueError(
            "No supervised causal targets were found."
        )

    supervised_labels = shifted_labels[
        supervised_mask
    ]

    vocabulary_size = logits.shape[-1]

    if not (
        (supervised_labels >= 0)
        & (supervised_labels < vocabulary_size)
    ).all().item():

        raise ValueError(
            "Supervised labels exceed vocabulary bounds."
        )

    original_supervised_count = int(
        labels.ne(ignore_index).sum().item()
    )

    if (
        supervised_token_count
        != original_supervised_count
    ):

        raise RuntimeError(
            "Causal shifting removed supervised targets."
        )

    return (
        shifted_logits,
        shifted_labels,
        supervised_token_count,
    )


# ============================================================
# 10. RESPONSE-ONLY CROSS-ENTROPY LOSS
# ============================================================

def compute_response_only_loss(
    logits,
    labels,
    ignore_index=IGNORE_INDEX,
    labels_shifted=False,
    check_finite=True,
):
    """
    Compute summed and mean causal cross-entropy.

    Only supervised response targets contribute to loss.

    Returned loss tensors retain their autograd graphs.
    """

    (
        shifted_logits,
        shifted_labels,
        supervised_token_count,
    ) = prepare_causal_loss_inputs(
        logits=logits,
        labels=labels,
        ignore_index=ignore_index,
        labels_shifted=labels_shifted,
    )

    supervised_mask = shifted_labels.ne(
        ignore_index
    )

    # Select only supervised prediction positions.

    selected_logits = shifted_logits[
        supervised_mask
    ].float()

    selected_labels = shifted_labels[
        supervised_mask
    ]

    if check_finite:

        if not torch.isfinite(
            selected_logits
        ).all().item():

            raise FloatingPointError(
                "Non-finite supervised logits detected."
            )

    loss_sum = F.cross_entropy(
        selected_logits,
        selected_labels,
        reduction="sum",
    )

    loss_mean = (
        loss_sum
        / supervised_token_count
    )

    if check_finite:

        if not (
            torch.isfinite(loss_sum).item()
            and torch.isfinite(loss_mean).item()
        ):

            raise FloatingPointError(
                "Non-finite response loss detected."
            )

    return {
        "loss_sum": loss_sum,
        "loss_mean": loss_mean,

        "supervised_tokens": (
            supervised_token_count
        ),

        "ignored_targets": (
            shifted_labels.numel()
            - supervised_token_count
        ),

        "causal_shift_applied": True,
        "loss_reduction": "sum_and_token_mean",
    }


# ============================================================
# 11. SUPERVISED TOKEN ACCOUNTING
# ============================================================

def count_supervised_tokens(
    labels,
    ignore_index=IGNORE_INDEX,
):
    """Count valid next-token targets after causal shifting."""

    if ignore_index != IGNORE_INDEX:

        raise ValueError(
            "Unexpected loss ignore index."
        )

    if (
        labels.ndim != 2
        or labels.shape[0] <= 0
        or labels.shape[1] < 2
    ):

        raise ValueError(
            "Invalid label dimensions."
        )

    if labels.dtype != torch.long:

        raise TypeError(
            "Labels must use torch.long."
        )

    if not labels[:, 0].eq(
        ignore_index
    ).all().item():

        raise ValueError(
            "The first label must be ignored."
        )

    return int(
        labels[:, 1:]
        .ne(ignore_index)
        .sum()
        .item()
    )


def calculate_group_supervised_tokens(
    micro_batches,
    ignore_index=IGNORE_INDEX,
):
    """Count supervised targets across an accumulation group."""

    if not micro_batches:

        raise ValueError(
            "Accumulation group cannot be empty."
        )

    total_supervised_tokens = 0

    per_batch_supervised_tokens = []

    for batch in micro_batches:

        if batch["labels_shifted"] is not False:

            raise ValueError(
                "Pre-shifted labels are not supported."
            )

        token_count = count_supervised_tokens(
            labels=batch["labels"],
            ignore_index=ignore_index,
        )

        if token_count <= 0:

            raise ValueError(
                "Micro batch has no supervised targets."
            )

        if token_count != batch["supervised_tokens"]:

            raise RuntimeError(
                "Micro batch token accounting mismatch."
            )

        per_batch_supervised_tokens.append(
            token_count
        )

        total_supervised_tokens += token_count

    return {
        "micro_batches": len(micro_batches),

        "per_batch_supervised_tokens": (
            per_batch_supervised_tokens
        ),

        "total_supervised_tokens": (
            total_supervised_tokens
        ),
    }


# ============================================================
# 12. TOKEN-WEIGHTED GRADIENT ACCUMULATION
# ============================================================

def compute_accumulation_loss(
    loss_sum,
    micro_batch_supervised_tokens,
    group_supervised_tokens,
):
    """
    Normalize summed micro-batch loss by group token count.

    The caller must backpropagate each normalized loss
    exactly once and update only after the entire group.
    """

    if (
        type(micro_batch_supervised_tokens) is not int
        or micro_batch_supervised_tokens <= 0
    ):

        raise ValueError(
            "Invalid micro-batch supervision count."
        )

    if (
        type(group_supervised_tokens) is not int
        or group_supervised_tokens <= 0
    ):

        raise ValueError(
            "Invalid accumulation group token count."
        )

    if (
        micro_batch_supervised_tokens
        > group_supervised_tokens
    ):

        raise ValueError(
            "Micro-batch tokens exceed group tokens."
        )

    if (
        not isinstance(loss_sum, torch.Tensor)
        or loss_sum.ndim != 0
    ):

        raise ValueError(
            "Summed loss must be a scalar tensor."
        )

    if not torch.isfinite(loss_sum).item():

        raise FloatingPointError(
            "Non-finite accumulation loss."
        )

    return (
        loss_sum
        / group_supervised_tokens
    )


# ============================================================
# 13. GRADIENT INTEGRITY VERIFICATION
# ============================================================

def inspect_gradients(model):
    """Inspect trainable parameter gradients."""

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    gradient_tensors = 0

    missing_gradients = []

    nonfinite_gradients = []

    sparse_gradients = []

    squared_norm = 0.0

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue

        if parameter.grad is None:

            missing_gradients.append(name)

            continue

        gradient = parameter.grad.detach()

        gradient_tensors += 1

        if gradient.layout != torch.strided:

            sparse_gradients.append(name)

            continue

        if not torch.isfinite(
            gradient
        ).all().item():

            nonfinite_gradients.append(name)

            continue

        gradient_norm = float(
            torch.linalg.vector_norm(
                gradient,
                ord=2,
                dtype=torch.float64,
            ).item()
        )

        squared_norm += gradient_norm ** 2

    gradient_norm = math.sqrt(
        squared_norm
    )

    checks = {
        "trainable_parameters_present": (
            bool(trainable_parameters)
        ),

        "gradient_tensors_present": (
            gradient_tensors > 0
        ),

        "missing_gradients_absent": (
            not missing_gradients
        ),

        "nonfinite_gradients_absent": (
            not nonfinite_gradients
        ),

        "sparse_gradients_absent": (
            not sparse_gradients
        ),

        "gradient_norm_finite": (
            math.isfinite(gradient_norm)
        ),
    }

    report = {
        "trainable_parameter_tensors": len(
            trainable_parameters
        ),

        "gradient_tensors": gradient_tensors,

        "missing_gradients": missing_gradients,

        "nonfinite_gradients": (
            nonfinite_gradients
        ),

        "sparse_gradients": sparse_gradients,

        "gradient_norm": (
            gradient_norm
            if (
                not nonfinite_gradients
                and not sparse_gradients
                and math.isfinite(gradient_norm)
            )
            else None
        ),

        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    return report


# ============================================================
# 14. SAFE GRADIENT CLIPPING
# ============================================================

def clip_gradients(
    model,
    max_grad_norm=DEFAULT_MAX_GRAD_NORM,
):
    """
    Verify and clip accumulated gradients.

    This function never performs an optimizer update.
    """

    if (
        not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):

        raise ValueError(
            "Invalid gradient clipping threshold."
        )

    before_report = inspect_gradients(
        model
    )

    if not before_report["passed"]:

        return {
            "passed": False,
            "safe_to_update": False,
            "clipping_performed": False,
            "gradient_norm_before": (
                before_report["gradient_norm"]
            ),
            "gradient_norm_after": None,
            "before": before_report,
            "after": None,
            "parameter_updates": 0,
        }

    parameters = [
        parameter
        for parameter in model.parameters()
        if (
            parameter.requires_grad
            and parameter.grad is not None
        )
    ]

    torch.nn.utils.clip_grad_norm_(
        parameters,
        max_norm=max_grad_norm,
        norm_type=2.0,
        error_if_nonfinite=True,
        foreach=False,
    )

    after_report = inspect_gradients(
        model
    )

    norm_after = after_report[
        "gradient_norm"
    ]

    tolerance = max(
        1e-6,
        max_grad_norm * 1e-5,
    )

    checks = {
        "pre_clipping_gradients_valid": (
            before_report["passed"]
        ),

        "post_clipping_gradients_valid": (
            after_report["passed"]
        ),

        "clipping_threshold_respected": (
            norm_after is not None
            and norm_after
            <= max_grad_norm + tolerance
        ),

        "gradient_norm_not_increased": (
            norm_after is not None
            and norm_after
            <= (
                before_report["gradient_norm"]
                + tolerance
            )
        ),
    }

    return {
        "passed": all(checks.values()),

        "safe_to_update": all(
            checks.values()
        ),

        "clipping_performed": True,

        "clipping_required": (
            before_report["gradient_norm"]
            > max_grad_norm
        ),

        "max_grad_norm": max_grad_norm,

        "gradient_norm_before": (
            before_report["gradient_norm"]
        ),

        "gradient_norm_after": norm_after,

        "before": before_report,
        "after": after_report,

        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),

        "parameter_updates": 0,
    }


# ============================================================
# 15. MODEL PARAMETER FINITENESS
# ============================================================

def verify_parameter_finiteness(
    model,
    strict=True,
):
    """Verify that every model parameter is finite."""

    nonfinite_parameters = []

    parameter_tensors = 0

    parameter_count = 0

    for name, parameter in model.named_parameters():

        parameter_tensors += 1

        parameter_count += parameter.numel()

        if not torch.isfinite(
            parameter.detach()
        ).all().item():

            nonfinite_parameters.append(
                name
            )

    passed = (
        parameter_tensors > 0
        and not nonfinite_parameters
    )

    report = {
        "parameter_tensors": parameter_tensors,
        "parameter_count": parameter_count,

        "nonfinite_parameters": (
            nonfinite_parameters
        ),

        "passed": passed,
    }

    if strict and not passed:

        raise FloatingPointError(
            "Non-finite or missing model parameters."
        )

    return report


# ============================================================
# 16. SYNTHETIC CAUSAL MODEL
# ============================================================

class SyntheticCausalModel(nn.Module):
    """Small tied-weight model for isolated unit tests."""

    def __init__(
        self,
        vocab_size=16,
        hidden_size=8,
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.projection = nn.Linear(
            hidden_size,
            hidden_size,
        )

        self.normalization = nn.LayerNorm(
            hidden_size
        )

        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
            bias=False,
        )

        self.lm_head.weight = (
            self.embedding.weight
        )

    def forward(self, input_ids):

        hidden_states = self.embedding(
            input_ids
        )

        hidden_states = self.projection(
            hidden_states
        )

        hidden_states = torch.tanh(
            hidden_states
        )

        hidden_states = self.normalization(
            hidden_states
        )

        return self.lm_head(
            hidden_states
        )


# ============================================================
# 17. SYNTHETIC LOSS TEST DATA
# ============================================================

def build_loss_test_data():
    """Create deterministic token-level loss test cases."""

    input_ids = torch.tensor(
        [
            [1, 4, 5, 6, 2, 0],
            [1, 7, 8, 9, 10, 2],
            [1, 4, 8, 2, 0, 0],
        ],
        dtype=torch.long,
    )

    labels = torch.tensor(
        [
            [-100, -100, -100, 6, 2, -100],
            [-100, -100, 8, 9, 10, 2],
            [-100, -100, 8, 2, -100, -100],
        ],
        dtype=torch.long,
    )

    return input_ids, labels


# ============================================================
# 18. INDEPENDENT LOSS REFERENCE
# ============================================================

def compute_reference_loss(
    logits,
    labels,
    ignore_index=IGNORE_INDEX,
):
    """
    Compute causal cross-entropy using explicit positions.

    This implementation is intentionally independent of
    the vectorized production loss implementation.
    """

    losses = []

    for batch_index in range(
        labels.shape[0]
    ):

        for target_index in range(
            1,
            labels.shape[1],
        ):

            target_id = int(
                labels[
                    batch_index,
                    target_index,
                ].item()
            )

            if target_id == ignore_index:

                continue

            prediction = logits[
                batch_index,
                target_index - 1,
                :,
            ].float()

            token_loss = (
                torch.logsumexp(
                    prediction,
                    dim=0,
                )
                - prediction[target_id]
            )

            losses.append(token_loss)

    if not losses:

        raise ValueError(
            "No supervised reference targets."
        )

    loss_sum = torch.stack(
        losses
    ).sum()

    return {
        "loss_sum": loss_sum,

        "loss_mean": (
            loss_sum / len(losses)
        ),

        "supervised_tokens": len(losses),
    }


# ============================================================
# 19. MODULE SELF-TESTS
# ============================================================

def run_self_tests(
    seed=DEFAULT_SEED,
    strict=True,
):
    """
    Verify optimization behavior using synthetic models.

    The global CPU RNG state is restored automatically.
    No external model or dataset is accessed.
    """

    rng_before = torch.get_rng_state().clone()

    checks = {}

    synthetic_optimizer_updates = 0

    def expect_exception(
        function,
        expected_exception,
    ):

        try:

            function()

        except expected_exception:

            return True

        return False

    with torch.random.fork_rng(
        devices=[]
    ):

        torch.random.default_generator.manual_seed(
            seed
        )

        # ----------------------------------------------------
        # A. Configuration tests
        # ----------------------------------------------------

        configuration_report = (
            validate_optimization_configuration(
                learning_rate=2e-5,
                min_learning_rate=2e-6,
                weight_decay=0.01,
                betas=(0.9, 0.999),
                epsilon=1e-8,
                max_grad_norm=1.0,
                total_steps=60,
                warmup_steps=3,
                strict=True,
            )
        )

        checks["configuration_valid"] = (
            configuration_report["passed"]
        )

        checks["invalid_schedule_rejected"] = (
            expect_exception(
                lambda: build_learning_rate_schedule(
                    total_steps=3,
                    warmup_steps=3,
                ),
                ValueError,
            )
        )

        checks["invalid_learning_rate_rejected"] = (
            expect_exception(
                lambda: calculate_learning_rate(
                    update_step=1,
                    total_steps=60,
                    warmup_steps=3,
                    learning_rate=-1.0,
                ),
                ValueError,
            )
        )

        # ----------------------------------------------------
        # B. Model isolation and optimizer tests
        # ----------------------------------------------------

        base_model = SyntheticCausalModel()

        base_model.eval()

        base_model.requires_grad_(False)

        base_state_before = {
            name: tensor.detach().clone()
            for name, tensor in (
                base_model.state_dict().items()
            )
        }

        training_model = deepcopy(
            base_model
        )

        training_model.requires_grad_(True)

        training_model.train()

        isolation_report = (
            verify_model_isolation(
                training_model,
                base_model,
                strict=True,
            )
        )

        checks["independent_model_storage"] = (
            isolation_report["passed"]
        )

        checks["protected_model_rejected"] = (
            expect_exception(
                lambda: create_optimizer(
                    training_model=base_model,
                    protected_base_model=base_model,
                ),
                RuntimeError,
            )
        )

        shared_storage_model = deepcopy(
            training_model
        )

        shared_storage_model.embedding.weight = (
            base_model.embedding.weight
        )

        checks["shared_storage_rejected"] = (
            expect_exception(
                lambda: verify_model_isolation(
                    shared_storage_model,
                    base_model,
                ),
                RuntimeError,
            )
        )

        optimizer, optimizer_report = (
            create_optimizer(
                training_model=training_model,
                protected_base_model=base_model,
            )
        )

        checks["optimizer_construction_valid"] = (
            optimizer_report["passed"]
        )

        checks["optimizer_initial_state_empty"] = (
            len(optimizer.state) == 0
        )

        checks["tied_weights_preserved"] = (
            training_model.embedding.weight
            is training_model.lm_head.weight
        )

        grouped_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]

        checks["tied_parameters_registered_once"] = (
            sum(
                parameter
                is training_model.embedding.weight
                for parameter in grouped_parameters
            ) == 1
        )

        checks["optimizer_parameter_count_correct"] = (
            sum(
                parameter.numel()
                for parameter in grouped_parameters
            )
            == sum(
                parameter.numel()
                for parameter in training_model.parameters()
                if parameter.requires_grad
            )
        )

        checks["weight_decay_groups_correct"] = all(
            group["weight_decay"]
            == (
                0.01
                if group["group_name"] == "decay"
                else 0.0
            )
            for group in optimizer.param_groups
        )

        # ----------------------------------------------------
        # C. Learning rate schedule tests
        # ----------------------------------------------------

        schedule, schedule_report = (
            build_learning_rate_schedule(
                total_steps=60,
                warmup_steps=3,
            )
        )

        checks["schedule_integrity_verified"] = (
            schedule_report["passed"]
        )

        checks["schedule_has_60_updates"] = (
            len(schedule) == 60
        )

        checks["first_warmup_rate_correct"] = (
            math.isclose(
                schedule[0],
                2e-5 / 3,
                rel_tol=1e-12,
            )
        )

        checks["warmup_peak_correct"] = (
            math.isclose(
                schedule[2],
                2e-5,
                rel_tol=1e-12,
            )
        )

        checks["final_learning_rate_correct"] = (
            math.isclose(
                schedule[-1],
                2e-6,
                rel_tol=1e-12,
            )
        )

        no_warmup_schedule, _ = (
            build_learning_rate_schedule(
                total_steps=10,
                warmup_steps=0,
            )
        )

        checks["zero_warmup_supported"] = (
            math.isclose(
                no_warmup_schedule[0],
                2e-5,
            )
            and math.isclose(
                no_warmup_schedule[-1],
                2e-6,
            )
        )

        single_update_schedule, _ = (
            build_learning_rate_schedule(
                total_steps=1,
                warmup_steps=0,
            )
        )

        checks["single_update_supported"] = (
            single_update_schedule == [2e-5]
        )

        scheduler, scheduler_report = (
            create_scheduler(
                optimizer=optimizer,
                total_steps=60,
                warmup_steps=3,
            )
        )

        checks["scheduler_initial_step_zero"] = (
            scheduler.completed_steps == 0
        )

        checks["first_update_rate_installed"] = all(
            math.isclose(
                rate,
                schedule[0],
                rel_tol=1e-12,
            )
            for rate in scheduler.get_last_lr()
        )

        # ----------------------------------------------------
        # D. Causal loss verification
        # ----------------------------------------------------

        input_ids, labels = (
            build_loss_test_data()
        )

        labels_before = labels.clone()

        logits = training_model(
            input_ids
        )

        loss_report = (
            compute_response_only_loss(
                logits,
                labels,
            )
        )

        reference_report = (
            compute_reference_loss(
                logits,
                labels,
            )
        )

        checks["supervised_token_count_correct"] = (
            loss_report["supervised_tokens"]
            == reference_report["supervised_tokens"]
            == 8
        )

        checks["causal_loss_matches_reference"] = bool(
            torch.allclose(
                loss_report["loss_sum"],
                reference_report["loss_sum"],
                atol=1e-5,
                rtol=1e-5,
            )
        )

        checks["mean_loss_matches_reference"] = bool(
            torch.allclose(
                loss_report["loss_mean"],
                reference_report["loss_mean"],
                atol=1e-6,
                rtol=1e-5,
            )
        )

        checks["loss_labels_preserved"] = bool(
            torch.equal(
                labels,
                labels_before,
            )
        )

        checks["causal_shift_applied"] = (
            loss_report["causal_shift_applied"]
        )

        checks["pre_shifted_labels_rejected"] = (
            expect_exception(
                lambda: compute_response_only_loss(
                    logits,
                    labels,
                    labels_shifted=True,
                ),
                ValueError,
            )
        )

        checks["empty_supervision_rejected"] = (
            expect_exception(
                lambda: compute_response_only_loss(
                    logits,
                    torch.full_like(
                        labels,
                        IGNORE_INDEX,
                    ),
                ),
                ValueError,
            )
        )

        invalid_labels = labels.clone()

        invalid_labels[0, 3] = 999

        checks["invalid_target_rejected"] = (
            expect_exception(
                lambda: compute_response_only_loss(
                    logits,
                    invalid_labels,
                ),
                ValueError,
            )
        )

        # ----------------------------------------------------
        # E. Ignored prediction invariance
        # ----------------------------------------------------

        modified_logits = (
            logits.detach().clone()
        )

        ignored_prediction_mask = (
            labels[:, 1:].eq(
                IGNORE_INDEX
            )
        )

        modified_logits[
            :, :-1, :
        ][ignored_prediction_mask] += 100.0

        modified_logits[:, -1, :] -= 100.0

        modified_loss = (
            compute_response_only_loss(
                modified_logits,
                labels,
            )
        )

        checks["ignored_predictions_do_not_affect_loss"] = bool(
            torch.allclose(
                loss_report["loss_sum"].detach(),
                modified_loss["loss_sum"],
                atol=1e-6,
                rtol=1e-6,
            )
        )

        gradient_test_logits = (
            logits.detach()
            .clone()
            .requires_grad_(True)
        )

        gradient_test_loss = (
            compute_response_only_loss(
                gradient_test_logits,
                labels,
            )
        )

        gradient_test_loss[
            "loss_mean"
        ].backward()

        ignored_prediction_gradients = (
            gradient_test_logits.grad[
                :, :-1, :
            ][ignored_prediction_mask]
        )

        checks["ignored_prediction_gradients_zero"] = bool(
            ignored_prediction_gradients
            .eq(0)
            .all()
            .item()
        )

        checks["last_logit_gradients_zero"] = bool(
            gradient_test_logits.grad[
                :, -1, :
            ].eq(0).all().item()
        )

        nonfinite_logits = (
            logits.detach().clone()
        )

        nonfinite_logits[0, 2, 0] = (
            float("nan")
        )

        checks["nonfinite_supervised_logits_rejected"] = (
            expect_exception(
                lambda: compute_response_only_loss(
                    nonfinite_logits,
                    labels,
                ),
                FloatingPointError,
            )
        )

        # ----------------------------------------------------
        # F. Token-weighted accumulation equivalence
        # ----------------------------------------------------

        full_batch_model = deepcopy(
            training_model
        )

        accumulated_model = deepcopy(
            training_model
        )

        full_batch_model.zero_grad(
            set_to_none=True
        )

        accumulated_model.zero_grad(
            set_to_none=True
        )

        full_batch_loss = (
            compute_response_only_loss(
                full_batch_model(input_ids),
                labels,
            )
        )

        full_batch_loss[
            "loss_mean"
        ].backward()

        micro_batches = [
            {
                "input_ids": input_ids[:1],
                "labels": labels[:1],
                "labels_shifted": False,
                "supervised_tokens": 2,
            },
            {
                "input_ids": input_ids[1:],
                "labels": labels[1:],
                "labels_shifted": False,
                "supervised_tokens": 6,
            },
        ]

        group_report = (
            calculate_group_supervised_tokens(
                micro_batches
            )
        )

        checks["group_supervised_tokens_correct"] = (
            group_report["total_supervised_tokens"]
            == 8
        )

        checks["unequal_micro_batch_tokens_preserved"] = (
            group_report[
                "per_batch_supervised_tokens"
            ] == [2, 6]
        )

        accumulated_loss_value = 0.0

        for batch in micro_batches:

            micro_batch_loss = (
                compute_response_only_loss(
                    accumulated_model(
                        batch["input_ids"]
                    ),
                    batch["labels"],
                )
            )

            normalized_loss = (
                compute_accumulation_loss(
                    loss_sum=(
                        micro_batch_loss["loss_sum"]
                    ),
                    micro_batch_supervised_tokens=(
                        micro_batch_loss[
                            "supervised_tokens"
                        ]
                    ),
                    group_supervised_tokens=(
                        group_report[
                            "total_supervised_tokens"
                        ]
                    ),
                )
            )

            accumulated_loss_value += float(
                normalized_loss.detach().item()
            )

            normalized_loss.backward()

        checks["accumulated_loss_matches_full_batch"] = (
            math.isclose(
                accumulated_loss_value,
                full_batch_loss[
                    "loss_mean"
                ].detach().item(),
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
        )

        full_batch_parameters = dict(
            full_batch_model.named_parameters()
        )

        accumulated_parameters = dict(
            accumulated_model.named_parameters()
        )

        maximum_gradient_difference = 0.0

        gradient_equivalence = True

        for name, parameter in (
            full_batch_parameters.items()
        ):

            reference_gradient = parameter.grad

            accumulated_gradient = (
                accumulated_parameters[name].grad
            )

            if (
                reference_gradient is None
                or accumulated_gradient is None
            ):

                gradient_equivalence = False

                continue

            difference = float(
                (
                    reference_gradient
                    - accumulated_gradient
                ).abs().max().item()
            )

            maximum_gradient_difference = max(
                maximum_gradient_difference,
                difference,
            )

            if not torch.allclose(
                reference_gradient,
                accumulated_gradient,
                atol=1e-6,
                rtol=1e-5,
            ):

                gradient_equivalence = False

        checks["accumulated_gradients_match_full_batch"] = (
            gradient_equivalence
        )

        checks["invalid_group_token_count_rejected"] = (
            expect_exception(
                lambda: compute_accumulation_loss(
                    loss_sum=loss_report["loss_sum"],
                    micro_batch_supervised_tokens=8,
                    group_supervised_tokens=4,
                ),
                ValueError,
            )
        )

        corrupted_batch = deepcopy(
            micro_batches[0]
        )

        corrupted_batch[
            "supervised_tokens"
        ] = 999

        checks["incorrect_batch_token_count_rejected"] = (
            expect_exception(
                lambda: calculate_group_supervised_tokens(
                    [corrupted_batch]
                ),
                RuntimeError,
            )
        )

        # ----------------------------------------------------
        # G. Gradient clipping and non-finite detection
        # ----------------------------------------------------

        gradient_report = inspect_gradients(
            accumulated_model
        )

        checks["finite_gradients_verified"] = (
            gradient_report["passed"]
        )

        for parameter in (
            accumulated_model.parameters()
        ):

            if parameter.grad is not None:

                parameter.grad.mul_(1000.0)

        clipping_report = clip_gradients(
            accumulated_model,
            max_grad_norm=1.0,
        )

        checks["gradient_clipping_verified"] = (
            clipping_report["passed"]
            and clipping_report["safe_to_update"]
        )

        checks["gradient_clipping_required"] = (
            clipping_report["clipping_required"]
        )

        checks["gradient_norm_within_limit"] = (
            clipping_report[
                "gradient_norm_after"
            ] <= 1.00001
        )

        corrupted_model = deepcopy(
            accumulated_model
        )

        corrupted_model.zero_grad(
            set_to_none=True
        )

        for parameter in (
            corrupted_model.parameters()
        ):

            if parameter.requires_grad:

                parameter.grad = (
                    torch.ones_like(parameter)
                )

        first_parameter = next(
            corrupted_model.parameters()
        )

        first_parameter.grad.view(-1)[0] = (
            float("nan")
        )

        corrupted_gradient_report = (
            clip_gradients(
                corrupted_model
            )
        )

        checks["nonfinite_gradient_detected"] = (
            not corrupted_gradient_report[
                "passed"
            ]
        )

        checks["nonfinite_update_blocked"] = (
            not corrupted_gradient_report[
                "safe_to_update"
            ]
            and not corrupted_gradient_report[
                "clipping_performed"
            ]
        )

        checks["missing_gradients_detected"] = (
            not inspect_gradients(
                training_model
            )["passed"]
        )

        # ----------------------------------------------------
        # H. Isolated synthetic optimizer update
        # ----------------------------------------------------

        training_state_before = {
            name: tensor.detach().clone()
            for name, tensor in (
                training_model.state_dict().items()
            )
        }

        optimizer.zero_grad(
            set_to_none=True
        )

        synthetic_loss = (
            compute_response_only_loss(
                training_model(input_ids),
                labels,
            )
        )

        synthetic_loss[
            "loss_mean"
        ].backward()

        synthetic_clipping_report = (
            clip_gradients(
                training_model
            )
        )

        if not synthetic_clipping_report[
            "safe_to_update"
        ]:

            raise RuntimeError(
                "Synthetic update safety check failed."
            )

        first_update_lr = (
            scheduler.get_next_update_lr()
        )

        optimizer.step()

        synthetic_optimizer_updates += 1

        scheduler.step()

        optimizer.zero_grad(
            set_to_none=True
        )

        checks["synthetic_optimizer_updated_parameters"] = any(
            not torch.equal(
                tensor,
                training_state_before[name],
            )
            for name, tensor in (
                training_model.state_dict().items()
            )
        )

        checks["synthetic_optimizer_state_created"] = (
            len(optimizer.state) > 0
        )

        checks["first_update_learning_rate_correct"] = (
            math.isclose(
                first_update_lr,
                schedule[0],
                rel_tol=1e-12,
            )
        )

        checks["scheduler_advanced_once"] = (
            scheduler.completed_steps == 1
        )

        checks["next_update_rate_correct"] = all(
            math.isclose(
                rate,
                schedule[1],
                rel_tol=1e-12,
            )
            for rate in scheduler.get_last_lr()
        )

        checks["gradients_cleared_after_update"] = all(
            parameter.grad is None
            for parameter in training_model.parameters()
        )

        checks["updated_parameters_finite"] = (
            verify_parameter_finiteness(
                training_model
            )["passed"]
        )

        # ----------------------------------------------------
        # I. Scheduler state restoration
        # ----------------------------------------------------

        scheduler_state = deepcopy(
            scheduler.state_dict()
        )

        restored_model = deepcopy(
            training_model
        )

        restored_optimizer, _ = (
            create_optimizer(
                training_model=restored_model,
                protected_base_model=base_model,
            )
        )

        restored_optimizer.load_state_dict(
            deepcopy(
                optimizer.state_dict()
            )
        )

        restored_scheduler, _ = (
            create_scheduler(
                optimizer=restored_optimizer,
                total_steps=60,
                warmup_steps=3,
            )
        )

        restored_scheduler.load_state_dict(
            scheduler_state
        )

        checks["scheduler_state_restored"] = (
            restored_scheduler.state_dict()
            == scheduler_state
        )

        checks["restored_learning_rate_correct"] = (
            restored_scheduler.get_last_lr()
            == scheduler.get_last_lr()
        )

        checks["restored_optimizer_state_present"] = (
            len(restored_optimizer.state)
            == len(optimizer.state)
        )

        invalid_scheduler_state = deepcopy(
            scheduler_state
        )

        invalid_scheduler_state[
            "total_steps"
        ] = 999

        checks["incompatible_scheduler_state_rejected"] = (
            expect_exception(
                lambda: restored_scheduler.load_state_dict(
                    invalid_scheduler_state
                ),
                ValueError,
            )
        )

        # Verify the complete scheduler transition sequence
        # without additional optimizer updates.

        transition_rates = []

        for _ in range(
            restored_scheduler.completed_steps,
            restored_scheduler.total_steps,
        ):

            transition_rates.append(
                restored_scheduler.get_next_update_lr()
            )

            restored_scheduler.step()

        checks["remaining_schedule_transitions_correct"] = (
            transition_rates == schedule[1:]
        )

        checks["scheduler_completion_verified"] = (
            restored_scheduler.completed_steps
            == restored_scheduler.total_steps
        )

        checks["scheduler_overrun_rejected"] = (
            expect_exception(
                restored_scheduler.step,
                RuntimeError,
            )
        )

        checks["completed_schedule_update_blocked"] = (
            expect_exception(
                restored_scheduler.get_next_update_lr,
                RuntimeError,
            )
        )

        # ----------------------------------------------------
        # J. Protected synthetic base model preservation
        # ----------------------------------------------------

        checks["protected_model_weights_preserved"] = all(
            torch.equal(
                tensor,
                base_state_before[name],
            )
            for name, tensor in (
                base_model.state_dict().items()
            )
        )

        checks["protected_model_frozen"] = all(
            not parameter.requires_grad
            for parameter in base_model.parameters()
        )

        checks["protected_model_gradients_absent"] = all(
            parameter.grad is None
            for parameter in base_model.parameters()
        )

        checks["protected_model_evaluation_mode"] = (
            not base_model.training
        )

        checks["exactly_one_synthetic_update"] = (
            synthetic_optimizer_updates == 1
        )

    # --------------------------------------------------------
    # K. Global random state preservation
    # --------------------------------------------------------

    checks["global_cpu_rng_preserved"] = bool(
        torch.equal(
            rng_before,
            torch.get_rng_state(),
        )
    )

    failed_tests = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    report = {
        "module_version": MODULE_VERSION,
        "seed": seed,

        "checks": checks,
        "total_tests": len(checks),
        "passed_tests": sum(checks.values()),
        "failed_tests": failed_tests,
        "passed": not failed_tests,

        "configuration_checks": (
            configuration_report["total_checks"]
        ),

        "parameter_grouping_checks": (
            optimizer_report[
                "parameter_grouping"
            ]["total_checks"]
        ),

        "optimizer_checks": (
            optimizer_report["total_checks"]
        ),

        "scheduler_checks": (
            scheduler_report["total_checks"]
        ),

        "reference_loss": float(
            reference_report[
                "loss_mean"
            ].detach().item()
        ),

        "vectorized_loss": float(
            loss_report[
                "loss_mean"
            ].detach().item()
        ),

        "maximum_gradient_difference": (
            maximum_gradient_difference
        ),

        "synthetic_optimizer_updates": (
            synthetic_optimizer_updates
        ),

        "pretrained_model_parameter_updates": 0,

        "external_model_accessed": False,
        "external_dataset_accessed": False,

        "training_ready": False,
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "Optimization self-tests failed: "
            + ", ".join(failed_tests)
        )

    return report


# ============================================================
# 20. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return optimization implementation metadata."""

    return {
        "module_version": MODULE_VERSION,

        "framework": "PyTorch",

        "optimizer": "AdamW",

        "scheduler": (
            "linear_warmup_cosine_decay"
        ),

        "default_learning_rate": (
            DEFAULT_LEARNING_RATE
        ),

        "default_min_learning_rate": (
            DEFAULT_MIN_LEARNING_RATE
        ),

        "default_weight_decay": (
            DEFAULT_WEIGHT_DECAY
        ),

        "default_betas": list(
            DEFAULT_BETAS
        ),

        "default_epsilon": DEFAULT_EPSILON,

        "default_max_grad_norm": (
            DEFAULT_MAX_GRAD_NORM
        ),

        "ignore_index": IGNORE_INDEX,

        "loss_function": "cross_entropy",

        "loss_precision": "float32",

        "loss_supervision": "response_only",

        "causal_label_shift": True,

        "labels_pre_shifted": False,

        "token_weighted_gradient_accumulation": True,

        "incomplete_accumulation_groups_supported": True,

        "weight_decay_matrix_parameters": True,

        "weight_decay_biases": False,

        "weight_decay_one_dimensional_parameters": False,

        "tied_parameter_deduplication": True,

        "gradient_clipping": True,

        "nonfinite_gradient_detection": True,

        "missing_gradient_detection": True,

        "parameter_finiteness_verification": True,

        "protected_model_isolation_required": True,

        "scheduler_advances_on_successful_updates": True,

        "scheduler_state_restoration_supported": True,

        "optimizer_foreach": False,

        "optimizer_fused": False,

        "synthetic_self_tests": True,

        "benchmark_contamination_verified": False,

        "training_ready": False,
    }


# References --> ChatGPT