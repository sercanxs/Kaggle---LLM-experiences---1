"""
Deterministic PyTorch dataset and DataLoader utilities
for procedural reasoning fine-tuning.

This module provides dynamic right padding, response-only
loss supervision, deterministic epoch-level sampling,
batch integrity verification, and token accounting.

No model parameters are modified by this module.
"""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math

import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
    Sampler,
)

from .tokenization import validate_training_sample


# ============================================================
# 1. MODULE CONFIGURATION
# ============================================================

MODULE_VERSION = "1.0.0"

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

IGNORE_INDEX = -100

DEFAULT_VOCAB_SIZE = 32_000
DEFAULT_MAX_SEQUENCE_LENGTH = 512
DEFAULT_PADDING_MULTIPLE = 8
DEFAULT_SEED = 42


# ============================================================
# 2. FINGERPRINT UTILITIES
# ============================================================

def canonical_json(data):
    """Serialize JSON-compatible data deterministically."""

    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def calculate_object_sha256(data):
    """Calculate the SHA-256 digest of a JSON object."""

    return hashlib.sha256(
        canonical_json(data).encode("utf-8")
    ).hexdigest()


def calculate_dataset_sha256(records):
    """Calculate an ordered canonical JSONL digest."""

    digest = hashlib.sha256()

    for record in records:

        digest.update(
            canonical_json(record).encode("utf-8")
        )

        digest.update(b"\n")

    return digest.hexdigest()


def derive_epoch_seed(seed, epoch):
    """Derive a deterministic seed for a specific epoch."""

    if type(seed) is not int or seed < 0:
        raise ValueError(
            "Seed must be a nonnegative integer."
        )

    if type(epoch) is not int or epoch < 0:
        raise ValueError(
            "Epoch must be a nonnegative integer."
        )

    digest = calculate_object_sha256({
        "seed": seed,
        "epoch": epoch,
        "purpose": "reasoning_epoch_sampling",
    })

    return int(digest[:16], 16) % (2**63)


# ============================================================
# 3. PYTORCH REASONING DATASET
# ============================================================

class ReasoningDataset(Dataset):
    """Immutable-copy dataset for tokenized reasoning samples."""

    def __init__(
        self,
        records,
        expected_dataset_sha256=None,
        vocab_size=DEFAULT_VOCAB_SIZE,
        max_sequence_length=DEFAULT_MAX_SEQUENCE_LENGTH,
        validate_records=True,
    ):

        if not isinstance(records, list):
            raise TypeError(
                "Records must be provided as a list."
            )

        if not records:
            raise ValueError(
                "Dataset must contain at least one record."
            )

        self.vocab_size = vocab_size

        self.max_sequence_length = max_sequence_length

        source_sha256 = calculate_dataset_sha256(
            records
        )

        if (
            expected_dataset_sha256 is not None
            and source_sha256 != expected_dataset_sha256
        ):
            raise ValueError(
                "Source dataset fingerprint mismatch."
            )

        self._records = deepcopy(records)

        self.dataset_sha256 = calculate_dataset_sha256(
            self._records
        )

        if self.dataset_sha256 != source_sha256:
            raise RuntimeError(
                "Dataset copy fingerprint mismatch."
            )

        record_ids = [
            record["record_id"]
            for record in self._records
        ]

        if len(record_ids) != len(set(record_ids)):
            raise ValueError(
                "Duplicate record identifiers detected."
            )

        self.record_ids = tuple(record_ids)

        self.validation_checks_total = 0
        self.validation_checks_passed = 0

        if validate_records:

            for record in self._records:

                report = validate_training_sample(
                    record,
                    vocab_size=self.vocab_size,
                    max_sequence_length=(
                        self.max_sequence_length
                    ),
                    strict=True,
                )

                self.validation_checks_total += (
                    report["total_checks"]
                )

                self.validation_checks_passed += (
                    report["passed_checks"]
                )

        self.records_validated = bool(
            validate_records
        )

        self.active_tokens = sum(
            record["sequence_length"]
            for record in self._records
        )

        self.supervised_tokens = sum(
            record["supervised_token_count"]
            for record in self._records
        )

        self.ignored_active_tokens = (
            self.active_tokens
            - self.supervised_tokens
        )

        self.category_counts = dict(
            Counter(
                record["category"]
                for record in self._records
            )
        )

        self.difficulty_counts = dict(
            Counter(
                record["difficulty"]
                for record in self._records
            )
        )

        self.minimum_sequence_length = min(
            record["sequence_length"]
            for record in self._records
        )

        self.maximum_sequence_length = max(
            record["sequence_length"]
            for record in self._records
        )

        self.mean_sequence_length = (
            self.active_tokens / len(self._records)
        )

        if calculate_dataset_sha256(records) != source_sha256:
            raise RuntimeError(
                "Original dataset was modified."
            )

    def __len__(self):

        return len(self._records)

    def __getitem__(self, index):

        if type(index) is not int:
            raise TypeError(
                "Dataset index must be an integer."
            )

        if not 0 <= index < len(self):
            raise IndexError(
                "Dataset index out of range."
            )

        return deepcopy(
            self._records[index]
        )

    def verify_integrity(self):

        return (
            calculate_dataset_sha256(self._records)
            == self.dataset_sha256
        )

    def get_metadata(self):

        return {
            "records": len(self),
            "dataset_sha256": self.dataset_sha256,
            "records_validated": self.records_validated,
            "validation_checks_total": (
                self.validation_checks_total
            ),
            "validation_checks_passed": (
                self.validation_checks_passed
            ),
            "active_tokens": self.active_tokens,
            "supervised_tokens": self.supervised_tokens,
            "ignored_active_tokens": (
                self.ignored_active_tokens
            ),
            "category_counts": dict(
                self.category_counts
            ),
            "difficulty_counts": dict(
                self.difficulty_counts
            ),
            "minimum_sequence_length": (
                self.minimum_sequence_length
            ),
            "maximum_sequence_length": (
                self.maximum_sequence_length
            ),
            "mean_sequence_length": (
                self.mean_sequence_length
            ),
            "source_integrity_verified": (
                self.verify_integrity()
            ),
        }


# ============================================================
# 4. DETERMINISTIC EPOCH SAMPLER
# ============================================================

class DeterministicEpochSampler(Sampler):
    """Generate reproducible epoch-specific sample orders."""

    def __init__(
        self,
        dataset,
        seed=DEFAULT_SEED,
        shuffle=True,
    ):

        if len(dataset) <= 0:
            raise ValueError(
                "Sampler requires a nonempty dataset."
            )

        if type(seed) is not int or seed < 0:
            raise ValueError(
                "Seed must be a nonnegative integer."
            )

        if type(shuffle) is not bool:
            raise TypeError(
                "Shuffle must be a boolean."
            )

        self.dataset = dataset
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch):

        if type(epoch) is not int or epoch < 0:
            raise ValueError(
                "Epoch must be a nonnegative integer."
            )

        self.epoch = epoch

    def get_indices(self):

        if not self.shuffle:

            return list(
                range(len(self.dataset))
            )

        generator = torch.Generator(
            device="cpu"
        )

        generator.manual_seed(
            derive_epoch_seed(
                self.seed,
                self.epoch,
            )
        )

        return torch.randperm(
            len(self.dataset),
            generator=generator,
        ).tolist()

    def __iter__(self):

        return iter(
            self.get_indices()
        )

    def __len__(self):

        return len(self.dataset)

    def get_order_sha256(self):

        return calculate_object_sha256(
            self.get_indices()
        )


# ============================================================
# 5. DYNAMIC PADDING COLLATOR
# ============================================================

class DynamicPaddingCollator:
    """Construct dynamically right-padded reasoning batches."""

    def __init__(
        self,
        pad_id=PAD_ID,
        ignore_index=IGNORE_INDEX,
        max_sequence_length=DEFAULT_MAX_SEQUENCE_LENGTH,
        pad_to_multiple_of=DEFAULT_PADDING_MULTIPLE,
    ):

        if pad_id != PAD_ID:
            raise ValueError(
                "Unexpected padding token identifier."
            )

        if ignore_index != IGNORE_INDEX:
            raise ValueError(
                "Unexpected loss ignore index."
            )

        if (
            type(max_sequence_length) is not int
            or max_sequence_length <= 0
        ):
            raise ValueError(
                "Invalid maximum sequence length."
            )

        if (
            type(pad_to_multiple_of) is not int
            or pad_to_multiple_of <= 0
        ):
            raise ValueError(
                "Invalid padding multiple."
            )

        if (
            max_sequence_length
            % pad_to_multiple_of != 0
        ):
            raise ValueError(
                "Context length must be divisible "
                "by the padding multiple."
            )

        self.pad_id = pad_id

        self.ignore_index = ignore_index

        self.max_sequence_length = (
            max_sequence_length
        )

        self.pad_to_multiple_of = (
            pad_to_multiple_of
        )

    def __call__(self, records):

        if not records:
            raise ValueError(
                "Cannot collate an empty batch."
            )

        batch_size = len(records)

        sequence_lengths = [
            record["sequence_length"]
            for record in records
        ]

        maximum_active_length = max(
            sequence_lengths
        )

        padded_length = (
            math.ceil(
                maximum_active_length
                / self.pad_to_multiple_of
            )
            * self.pad_to_multiple_of
        )

        if padded_length > self.max_sequence_length:
            raise ValueError(
                "Batch exceeds the maximum context length."
            )

        input_ids = torch.full(
            (batch_size, padded_length),
            fill_value=self.pad_id,
            dtype=torch.long,
        )

        labels = torch.full(
            (batch_size, padded_length),
            fill_value=self.ignore_index,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (batch_size, padded_length),
            dtype=torch.long,
        )

        prompt_lengths = []
        supervised_token_counts = []

        record_ids = []
        categories = []
        difficulties = []
        families = []
        template_ids = []

        for row_index, record in enumerate(records):

            active_length = record["sequence_length"]

            if not 2 <= active_length <= padded_length:
                raise ValueError(
                    "Invalid active sequence length."
                )

            source_ids = record["input_ids"]
            source_labels = record["labels"]
            source_mask = record["attention_mask"]

            if not (
                len(source_ids)
                == len(source_labels)
                == len(source_mask)
            ):
                raise ValueError(
                    "Source sequence dimensions differ."
                )

            if active_length > len(source_ids):
                raise ValueError(
                    "Active length exceeds source length."
                )

            if source_mask[:active_length] != (
                [1] * active_length
            ):
                raise ValueError(
                    "Invalid source attention mask."
                )

            if any(source_mask[active_length:]):
                raise ValueError(
                    "Non-right-padded source detected."
                )

            if any(
                token_id != self.pad_id
                for token_id in source_ids[active_length:]
            ):
                raise ValueError(
                    "Invalid source padding tokens."
                )

            if any(
                label != self.ignore_index
                for label in source_labels[active_length:]
            ):
                raise ValueError(
                    "Source padding labels are supervised."
                )

            if record["labels_shifted"] is not False:
                raise ValueError(
                    "Pre-shifted labels are not supported."
                )

            input_ids[
                row_index, :active_length
            ] = torch.tensor(
                source_ids[:active_length],
                dtype=torch.long,
            )

            labels[
                row_index, :active_length
            ] = torch.tensor(
                source_labels[:active_length],
                dtype=torch.long,
            )

            attention_mask[
                row_index, :active_length
            ] = 1

            prompt_lengths.append(
                record["prompt_length"]
            )

            supervised_token_counts.append(
                record["supervised_token_count"]
            )

            record_ids.append(
                record["record_id"]
            )

            categories.append(
                record["category"]
            )

            difficulties.append(
                record["difficulty"]
            )

            families.append(
                record["family"]
            )

            template_ids.append(
                record["template_id"]
            )

        active_tokens = int(
            attention_mask.sum().item()
        )

        supervised_tokens = int(
            labels.ne(self.ignore_index).sum().item()
        )

        allocated_tokens = (
            batch_size * padded_length
        )

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "record_ids": record_ids,
            "categories": categories,
            "difficulties": difficulties,
            "families": families,
            "template_ids": template_ids,
            "sequence_lengths": torch.tensor(
                sequence_lengths,
                dtype=torch.long,
            ),
            "prompt_lengths": torch.tensor(
                prompt_lengths,
                dtype=torch.long,
            ),
            "supervised_token_counts": torch.tensor(
                supervised_token_counts,
                dtype=torch.long,
            ),
            "batch_size": batch_size,
            "padded_sequence_length": padded_length,
            "active_tokens": active_tokens,
            "supervised_tokens": supervised_tokens,
            "ignored_active_tokens": (
                active_tokens - supervised_tokens
            ),
            "padding_tokens": (
                allocated_tokens - active_tokens
            ),
            "allocated_tokens": allocated_tokens,
            "labels_shifted": False,
        }


# ============================================================
# 6. BATCH INTEGRITY VERIFICATION
# ============================================================

def validate_batch(
    batch,
    vocab_size=DEFAULT_VOCAB_SIZE,
    max_sequence_length=DEFAULT_MAX_SEQUENCE_LENGTH,
    pad_to_multiple_of=DEFAULT_PADDING_MULTIPLE,
    strict=True,
):
    """Verify tensor dimensions, padding, and supervision."""

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    batch_size = batch["batch_size"]

    padded_length = batch[
        "padded_sequence_length"
    ]

    expected_shape = (
        batch_size,
        padded_length,
    )

    sequence_lengths = batch[
        "sequence_lengths"
    ]

    prompt_lengths = batch[
        "prompt_lengths"
    ]

    supervised_token_counts = batch[
        "supervised_token_counts"
    ]

    positions = torch.arange(
        padded_length,
        device=input_ids.device,
    ).unsqueeze(0)

    expected_attention = (
        positions
        < sequence_lengths.unsqueeze(1)
    )

    expected_supervision = (
        expected_attention
        & (
            positions
            >= prompt_lengths.unsqueeze(1)
        )
    )

    active_mask = attention_mask.bool()

    padding_mask = ~active_mask

    supervised_mask = labels.ne(
        IGNORE_INDEX
    )

    actual_active_tokens = int(
        active_mask.sum().item()
    )

    actual_supervised_tokens = int(
        supervised_mask.sum().item()
    )

    actual_padding_tokens = int(
        padding_mask.sum().item()
    )

    row_indices = torch.arange(
        batch_size,
        device=input_ids.device,
    )

    final_active_indices = (
        sequence_lengths - 1
    )

    active_final_tokens = input_ids[
        row_indices,
        final_active_indices,
    ]

    final_active_labels = labels[
        row_indices,
        final_active_indices,
    ]

    checks = {
        "batch_nonempty": (
            batch_size > 0
        ),

        "input_shape_correct": (
            tuple(input_ids.shape)
            == expected_shape
        ),

        "label_shape_correct": (
            tuple(labels.shape)
            == expected_shape
        ),

        "attention_shape_correct": (
            tuple(attention_mask.shape)
            == expected_shape
        ),

        "tensor_dtypes_correct": (
            input_ids.dtype == torch.long
            and labels.dtype == torch.long
            and attention_mask.dtype == torch.long
        ),

        "tensor_devices_consistent": (
            input_ids.device
            == labels.device
            == attention_mask.device
            == sequence_lengths.device
            == prompt_lengths.device
            == supervised_token_counts.device
        ),

        "context_limit_respected": (
            0 < padded_length
            <= max_sequence_length
        ),

        "padding_multiple_respected": (
            padded_length
            % pad_to_multiple_of == 0
        ),

        "dynamic_padding_minimal": (
            padded_length
            == math.ceil(
                int(sequence_lengths.max().item())
                / pad_to_multiple_of
            ) * pad_to_multiple_of
        ),

        "input_ids_within_vocabulary": bool(
            (
                (input_ids >= 0)
                & (input_ids < vocab_size)
            ).all().item()
        ),

        "labels_within_vocabulary_or_ignored": bool(
            (
                (labels == IGNORE_INDEX)
                | (
                    (labels >= 0)
                    & (labels < vocab_size)
                )
            ).all().item()
        ),

        "attention_mask_binary": bool(
            (
                (attention_mask == 0)
                | (attention_mask == 1)
            ).all().item()
        ),

        "right_padding_correct": bool(
            torch.equal(
                active_mask,
                expected_attention,
            )
        ),

        "padding_input_ids_correct": bool(
            input_ids[padding_mask]
            .eq(PAD_ID)
            .all()
            .item()
        ),

        "padding_labels_ignored": bool(
            labels[padding_mask]
            .eq(IGNORE_INDEX)
            .all()
            .item()
        ),

        "active_padding_tokens_absent": bool(
            input_ids[active_mask]
            .ne(PAD_ID)
            .all()
            .item()
        ),

        "active_unknown_tokens_absent": bool(
            input_ids[active_mask]
            .ne(UNK_ID)
            .all()
            .item()
        ),

        "bos_positions_correct": bool(
            input_ids[:, 0]
            .eq(BOS_ID)
            .all()
            .item()
        ),

        "bos_occurrences_correct": bool(
            (
                input_ids.eq(BOS_ID)
                & active_mask
            ).sum(dim=1).eq(1).all().item()
        ),

        "eos_positions_correct": bool(
            active_final_tokens
            .eq(EOS_ID)
            .all()
            .item()
        ),

        "eos_occurrences_correct": bool(
            (
                input_ids.eq(EOS_ID)
                & active_mask
            ).sum(dim=1).eq(1).all().item()
        ),

        "eos_labels_supervised": bool(
            final_active_labels
            .eq(EOS_ID)
            .all()
            .item()
        ),

        "prompt_lengths_valid": bool(
            (
                (prompt_lengths >= 1)
                & (
                    prompt_lengths
                    < sequence_lengths
                )
            ).all().item()
        ),

        "response_only_mask_correct": bool(
            torch.equal(
                supervised_mask,
                expected_supervision,
            )
        ),

        "supervised_labels_match_input_ids": bool(
            torch.equal(
                labels[supervised_mask],
                input_ids[supervised_mask],
            )
        ),

        "active_token_accounting_correct": (
            actual_active_tokens
            == batch["active_tokens"]
            == int(sequence_lengths.sum().item())
        ),

        "supervised_token_accounting_correct": (
            actual_supervised_tokens
            == batch["supervised_tokens"]
            == int(
                supervised_token_counts.sum().item()
            )
        ),

        "per_record_supervision_correct": bool(
            torch.equal(
                supervised_mask.sum(dim=1),
                supervised_token_counts,
            )
        ),

        "padding_token_accounting_correct": (
            actual_padding_tokens
            == batch["padding_tokens"]
        ),

        "ignored_active_token_accounting_correct": (
            actual_active_tokens
            - actual_supervised_tokens
            == batch["ignored_active_tokens"]
        ),

        "allocated_token_accounting_correct": (
            actual_active_tokens
            + actual_padding_tokens
            == batch["allocated_tokens"]
            == batch_size * padded_length
        ),

        "record_ids_unique": (
            len(batch["record_ids"])
            == len(set(batch["record_ids"]))
            == batch_size
        ),

        "metadata_lengths_correct": all(
            len(batch[key]) == batch_size
            for key in (
                "categories",
                "difficulties",
                "families",
                "template_ids",
                "sequence_lengths",
                "prompt_lengths",
                "supervised_token_counts",
            )
        ),

        "supervised_tokens_positive": (
            actual_supervised_tokens > 0
        ),

        "labels_not_pre_shifted": (
            batch["labels_shifted"] is False
        ),

        "causal_shift_preserves_supervision": (
            int(
                labels[:, 1:]
                .ne(IGNORE_INDEX)
                .sum()
                .item()
            )
            == actual_supervised_tokens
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
        "batch_size": batch_size,
        "padded_sequence_length": padded_length,
        "active_tokens": actual_active_tokens,
        "supervised_tokens": actual_supervised_tokens,
        "padding_tokens": actual_padding_tokens,
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "Batch integrity verification failed: "
            + ", ".join(failed_checks)
        )

    return report


# ============================================================
# 7. DATALOADER CONSTRUCTION
# ============================================================

def create_dataloader(
    dataset,
    batch_size,
    shuffle,
    seed=DEFAULT_SEED,
    epoch=0,
    num_workers=0,
    pin_memory=False,
    pad_to_multiple_of=DEFAULT_PADDING_MULTIPLE,
):
    """Create a reproducible DataLoader and epoch sampler."""

    if not isinstance(
        dataset,
        ReasoningDataset,
    ):
        raise TypeError(
            "Expected a ReasoningDataset instance."
        )

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(
            "Batch size must be a positive integer."
        )

    if num_workers != 0:
        raise ValueError(
            "This configuration requires num_workers=0."
        )

    sampler = DeterministicEpochSampler(
        dataset=dataset,
        seed=seed,
        shuffle=shuffle,
    )

    sampler.set_epoch(epoch)

    collator = DynamicPaddingCollator(
        pad_id=PAD_ID,
        ignore_index=IGNORE_INDEX,
        max_sequence_length=(
            dataset.max_sequence_length
        ),
        pad_to_multiple_of=pad_to_multiple_of,
    )

    loader_generator = torch.Generator(
        device="cpu"
    )

    loader_generator.manual_seed(
        derive_epoch_seed(seed, epoch)
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
        collate_fn=collator,
        generator=loader_generator,
    )

    expected_batches = math.ceil(
        len(dataset) / batch_size
    )

    if len(dataloader) != expected_batches:
        raise RuntimeError(
            "Unexpected DataLoader batch count."
        )

    return dataloader, sampler


# ============================================================
# 8. COMPLETE DATALOADER AUDIT
# ============================================================

def audit_dataloader(
    dataloader,
    strict=True,
):
    """Verify every batch and account for every sample."""

    dataset = dataloader.dataset

    source_sha256_before = (
        dataset.dataset_sha256
    )

    if not dataset.verify_integrity():
        raise RuntimeError(
            "Dataset integrity failed before audit."
        )

    expected_record_order = [
        dataset.record_ids[index]
        for index in dataloader.sampler.get_indices()
    ]

    observed_record_ids = []

    batch_sizes = []
    padded_sequence_lengths = []

    batch_checks_total = 0
    batch_checks_passed = 0

    failed_batches = []

    active_tokens = 0
    supervised_tokens = 0
    padding_tokens = 0
    allocated_tokens = 0

    batch_fingerprints = []

    for batch_index, batch in enumerate(dataloader):

        batch_report = validate_batch(
            batch=batch,
            vocab_size=dataset.vocab_size,
            max_sequence_length=(
                dataset.max_sequence_length
            ),
            pad_to_multiple_of=(
                dataloader.collate_fn.pad_to_multiple_of
            ),
            strict=False,
        )

        batch_checks_total += (
            batch_report["total_checks"]
        )

        batch_checks_passed += (
            batch_report["passed_checks"]
        )

        if not batch_report["passed"]:

            failed_batches.append({
                "batch_index": batch_index,
                "failed_checks": (
                    batch_report["failed_checks"]
                ),
            })

        observed_record_ids.extend(
            batch["record_ids"]
        )

        batch_sizes.append(
            batch["batch_size"]
        )

        padded_sequence_lengths.append(
            batch["padded_sequence_length"]
        )

        active_tokens += batch[
            "active_tokens"
        ]

        supervised_tokens += batch[
            "supervised_tokens"
        ]

        padding_tokens += batch[
            "padding_tokens"
        ]

        allocated_tokens += batch[
            "allocated_tokens"
        ]

        batch_fingerprints.append(
            calculate_object_sha256({
                "record_ids": batch["record_ids"],
                "input_ids": (
                    batch["input_ids"].tolist()
                ),
                "labels": (
                    batch["labels"].tolist()
                ),
                "attention_mask": (
                    batch["attention_mask"].tolist()
                ),
            })
        )

    static_padding_tokens = (
        len(dataset)
        * dataset.max_sequence_length
    )

    expected_final_batch_size = (
        len(dataset) % dataloader.batch_size
        or dataloader.batch_size
    )

    checks = {
        "all_batch_checks_passed": (
            not failed_batches
            and batch_checks_total
            == batch_checks_passed
        ),

        "batch_count_correct": (
            len(batch_sizes)
            == len(dataloader)
        ),

        "all_records_observed": (
            len(observed_record_ids)
            == len(dataset)
        ),

        "record_ids_unique": (
            len(observed_record_ids)
            == len(set(observed_record_ids))
        ),

        "record_membership_correct": (
            set(observed_record_ids)
            == set(dataset.record_ids)
        ),

        "record_order_correct": (
            observed_record_ids
            == expected_record_order
        ),

        "active_token_count_correct": (
            active_tokens
            == dataset.active_tokens
        ),

        "supervised_token_count_correct": (
            supervised_tokens
            == dataset.supervised_tokens
        ),

        "ignored_token_count_correct": (
            active_tokens - supervised_tokens
            == dataset.ignored_active_tokens
        ),

        "allocated_token_count_correct": (
            active_tokens + padding_tokens
            == allocated_tokens
        ),

        "incomplete_final_batch_preserved": (
            bool(batch_sizes)
            and batch_sizes[-1]
            == expected_final_batch_size
        ),

        "batch_size_limit_respected": all(
            0 < size <= dataloader.batch_size
            for size in batch_sizes
        ),

        "dynamic_padding_within_static_budget": (
            allocated_tokens
            <= static_padding_tokens
        ),

        "dataset_integrity_preserved": (
            dataset.verify_integrity()
            and dataset.dataset_sha256
            == source_sha256_before
        ),

        "drop_last_disabled": (
            dataloader.drop_last is False
        ),
    }

    report = {
        "module_version": MODULE_VERSION,
        "dataset_sha256": dataset.dataset_sha256,
        "records": len(observed_record_ids),
        "batches": len(batch_sizes),
        "batch_sizes": batch_sizes,
        "final_batch_size": (
            batch_sizes[-1]
            if batch_sizes
            else None
        ),
        "record_order_sha256": (
            calculate_object_sha256(
                observed_record_ids
            )
        ),
        "batch_sequence_sha256": (
            calculate_object_sha256(
                batch_fingerprints
            )
        ),
        "batch_fingerprints": batch_fingerprints,
        "active_tokens": active_tokens,
        "supervised_tokens": supervised_tokens,
        "ignored_active_tokens": (
            active_tokens - supervised_tokens
        ),
        "padding_tokens": padding_tokens,
        "allocated_tokens": allocated_tokens,
        "static_padding_token_budget": (
            static_padding_tokens
        ),
        "avoided_token_positions": (
            static_padding_tokens
            - allocated_tokens
        ),
        "dynamic_padding_savings_ratio": (
            1
            - allocated_tokens
            / static_padding_tokens
        ),
        "padding_ratio": (
            padding_tokens / allocated_tokens
            if allocated_tokens
            else 0.0
        ),
        "minimum_padded_length": min(
            padded_sequence_lengths
        ),
        "maximum_padded_length": max(
            padded_sequence_lengths
        ),
        "mean_padded_length": (
            sum(padded_sequence_lengths)
            / len(padded_sequence_lengths)
        ),
        "batch_checks_total": batch_checks_total,
        "batch_checks_passed": batch_checks_passed,
        "failed_batches": failed_batches,
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
        "training_ready": False,
        "parameter_updates": 0,
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "DataLoader audit failed."
        )

    return report


# ============================================================
# 9. DATALOADER REPRODUCIBILITY
# ============================================================

def verify_dataloader_reproducibility(
    dataset,
    batch_size,
    shuffle,
    seed=DEFAULT_SEED,
    epoch=0,
    pad_to_multiple_of=DEFAULT_PADDING_MULTIPLE,
    strict=True,
):
    """Compare independently constructed DataLoaders."""

    global_rng_before = (
        torch.get_rng_state().clone()
    )

    first_loader, first_sampler = (
        create_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            pad_to_multiple_of=pad_to_multiple_of,
        )
    )

    second_loader, second_sampler = (
        create_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            pad_to_multiple_of=pad_to_multiple_of,
        )
    )

    first_report = audit_dataloader(
        first_loader,
        strict=True,
    )

    second_report = audit_dataloader(
        second_loader,
        strict=True,
    )

    checks = {
        "independent_loader_instances": (
            first_loader is not second_loader
        ),

        "independent_sampler_instances": (
            first_sampler is not second_sampler
        ),

        "sample_order_reproducible": (
            first_report["record_order_sha256"]
            == second_report["record_order_sha256"]
        ),

        "batch_contents_reproducible": (
            first_report["batch_sequence_sha256"]
            == second_report["batch_sequence_sha256"]
        ),

        "batch_sizes_reproducible": (
            first_report["batch_sizes"]
            == second_report["batch_sizes"]
        ),

        "token_accounting_reproducible": all(
            first_report[key]
            == second_report[key]
            for key in (
                "active_tokens",
                "supervised_tokens",
                "padding_tokens",
                "allocated_tokens",
            )
        ),

        "both_loader_audits_passed": (
            first_report["passed"]
            and second_report["passed"]
        ),

        "global_torch_rng_preserved": bool(
            torch.equal(
                global_rng_before,
                torch.get_rng_state(),
            )
        ),

        "source_dataset_preserved": (
            dataset.verify_integrity()
        ),
    }

    report = {
        "seed": seed,
        "epoch": epoch,
        "shuffle": shuffle,
        "batch_size": batch_size,
        "first_order_sha256": (
            first_report["record_order_sha256"]
        ),
        "second_order_sha256": (
            second_report["record_order_sha256"]
        ),
        "first_batch_sequence_sha256": (
            first_report["batch_sequence_sha256"]
        ),
        "second_batch_sequence_sha256": (
            second_report["batch_sequence_sha256"]
        ),
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "DataLoader reproducibility verification failed."
        )

    return report


# ============================================================
# 10. SYNTHETIC TEST RECORDS
# ============================================================

def build_test_records():
    """Construct isolated synthetic token-level test records."""

    records = []

    for index in range(11):

        prompt_length = 3 + index % 3

        response_length = 5 + index

        prompt_ids = (
            [BOS_ID]
            + [100 + index] * (prompt_length - 1)
        )

        response_ids = (
            [200 + index] * (response_length - 1)
            + [EOS_ID]
        )

        input_ids = (
            prompt_ids + response_ids
        )

        labels = (
            [IGNORE_INDEX] * prompt_length
            + response_ids
        )

        record = {
            "record_id": calculate_object_sha256({
                "synthetic_test_record": index
            }),
            "category": "mathematical_reasoning",
            "family": "arithmetic",
            "difficulty": "easy",
            "template_id": "synthetic_test",
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": (
                [1] * len(input_ids)
            ),
            "sequence_length": len(input_ids),
            "prompt_length": prompt_length,
            "response_length": response_length,
            "padding_length": 0,
            "question_token_count": (
                prompt_length - 1
            ),
            "reasoning_token_count": (
                response_length - 2
            ),
            "answer_token_count": 1,
            "supervised_token_count": response_length,
            "ignored_token_count": prompt_length,
            "labels_shifted": False,
        }

        records.append(record)

    return records


# ============================================================
# 11. MODULE SELF-TESTS
# ============================================================

def run_self_tests(strict=True):
    """Test dataset, sampler, collator, and loader behavior."""

    rng_before = torch.get_rng_state().clone()

    records = build_test_records()

    original_records = deepcopy(records)

    source_sha256 = calculate_dataset_sha256(
        records
    )

    dataset = ReasoningDataset(
        records=records,
        expected_dataset_sha256=source_sha256,
        validate_records=True,
    )

    returned_record = dataset[0]

    returned_record["input_ids"][0] = 999

    copy_isolation_verified = (
        dataset[0]["input_ids"][0] == BOS_ID
    )

    collator = DynamicPaddingCollator()

    batch = collator([
        dataset[0],
        dataset[1],
        dataset[2],
    ])

    batch_report = validate_batch(
        batch,
        strict=True,
    )

    corrupted_batch = deepcopy(batch)

    corrupted_batch["labels"][0, 0] = BOS_ID

    corruption_report = validate_batch(
        corrupted_batch,
        strict=False,
    )

    first_sampler = DeterministicEpochSampler(
        dataset,
        seed=42,
        shuffle=True,
    )

    second_sampler = DeterministicEpochSampler(
        dataset,
        seed=42,
        shuffle=True,
    )

    first_order = first_sampler.get_indices()

    second_order = second_sampler.get_indices()

    first_sampler.set_epoch(1)

    next_epoch_order = (
        first_sampler.get_indices()
    )

    first_sampler.set_epoch(0)

    restored_epoch_order = (
        first_sampler.get_indices()
    )

    train_loader, train_sampler = (
        create_dataloader(
            dataset=dataset,
            batch_size=4,
            shuffle=True,
            seed=42,
        )
    )

    validation_loader, validation_sampler = (
        create_dataloader(
            dataset=dataset,
            batch_size=4,
            shuffle=False,
            seed=42,
        )
    )

    train_report = audit_dataloader(
        train_loader,
        strict=True,
    )

    validation_report = audit_dataloader(
        validation_loader,
        strict=True,
    )

    reproducibility_report = (
        verify_dataloader_reproducibility(
            dataset=dataset,
            batch_size=4,
            shuffle=True,
            seed=42,
            strict=True,
        )
    )

    invalid_hash_rejected = False

    try:

        ReasoningDataset(
            records=records,
            expected_dataset_sha256="0" * 64,
        )

    except ValueError:

        invalid_hash_rejected = True

    empty_dataset_rejected = False

    try:

        ReasoningDataset(
            records=[]
        )

    except ValueError:

        empty_dataset_rejected = True

    duplicate_records_rejected = False

    try:

        ReasoningDataset(
            records=[
                deepcopy(records[0]),
                deepcopy(records[0]),
            ]
        )

    except ValueError:

        duplicate_records_rejected = True

    invalid_padding_multiple_rejected = False

    try:

        DynamicPaddingCollator(
            pad_to_multiple_of=7
        )

    except ValueError:

        invalid_padding_multiple_rejected = True

    empty_batch_rejected = False

    try:

        collator([])

    except ValueError:

        empty_batch_rejected = True

    invalid_epoch_rejected = False

    try:

        train_sampler.set_epoch(-1)

    except ValueError:

        invalid_epoch_rejected = True

    checks = {
        "dataset_length_correct": (
            len(dataset) == 11
        ),

        "dataset_fingerprint_correct": (
            dataset.dataset_sha256
            == source_sha256
        ),

        "dataset_records_validated": (
            dataset.records_validated
            and dataset.validation_checks_total
            == dataset.validation_checks_passed
        ),

        "dataset_copy_isolated": (
            copy_isolation_verified
        ),

        "collator_batch_size_correct": (
            batch["batch_size"] == 3
        ),

        "collator_padding_multiple_correct": (
            batch["padded_sequence_length"]
            % DEFAULT_PADDING_MULTIPLE == 0
        ),

        "batch_integrity_verified": (
            batch_report["passed"]
        ),

        "supervision_corruption_detected": (
            not corruption_report["passed"]
        ),

        "sampler_reproducible": (
            first_order == second_order
        ),

        "sampler_complete_permutation": (
            sorted(first_order)
            == list(range(len(dataset)))
        ),

        "epoch_specific_order_verified": (
            first_order != next_epoch_order
        ),

        "epoch_order_restoration_verified": (
            first_order == restored_epoch_order
        ),

        "validation_order_sequential": (
            validation_sampler.get_indices()
            == list(range(len(dataset)))
        ),

        "training_loader_audit_passed": (
            train_report["passed"]
        ),

        "validation_loader_audit_passed": (
            validation_report["passed"]
        ),

        "batch_count_correct": (
            train_report["batches"] == 3
            and validation_report["batches"] == 3
        ),

        "incomplete_batch_preserved": (
            train_report["batch_sizes"]
            == [4, 4, 3]
        ),

        "active_token_accounting_correct": (
            train_report["active_tokens"]
            == dataset.active_tokens
        ),

        "supervised_token_accounting_correct": (
            train_report["supervised_tokens"]
            == dataset.supervised_tokens
        ),

        "dynamic_padding_reduces_allocation": (
            train_report["allocated_tokens"]
            < train_report[
                "static_padding_token_budget"
            ]
        ),

        "dataloader_reproducibility_verified": (
            reproducibility_report["passed"]
        ),

        "invalid_hash_rejected": (
            invalid_hash_rejected
        ),

        "empty_dataset_rejected": (
            empty_dataset_rejected
        ),

        "duplicate_records_rejected": (
            duplicate_records_rejected
        ),

        "invalid_padding_multiple_rejected": (
            invalid_padding_multiple_rejected
        ),

        "empty_batch_rejected": (
            empty_batch_rejected
        ),

        "invalid_epoch_rejected": (
            invalid_epoch_rejected
        ),

        "original_records_preserved": (
            records == original_records
            and calculate_dataset_sha256(records)
            == source_sha256
        ),

        "internal_dataset_preserved": (
            dataset.verify_integrity()
        ),

        "global_torch_rng_preserved": bool(
            torch.equal(
                rng_before,
                torch.get_rng_state(),
            )
        ),

        "training_readiness_not_claimed": (
            not train_report["training_ready"]
            and not validation_report["training_ready"]
        ),
    }

    failed_tests = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    report = {
        "module_version": MODULE_VERSION,
        "checks": checks,
        "total_tests": len(checks),
        "passed_tests": sum(checks.values()),
        "failed_tests": failed_tests,
        "passed": not failed_tests,
        "synthetic_records": len(records),
        "batch_integrity_checks": (
            batch_report["total_checks"]
        ),
        "reproducibility_checks": (
            reproducibility_report["total_checks"]
        ),
        "parameter_updates": 0,
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "DataLoader module self-tests failed: "
            + ", ".join(failed_tests)
        )

    return report


# ============================================================
# 12. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return the DataLoader module configuration."""

    return {
        "module_version": MODULE_VERSION,
        "framework": "PyTorch",
        "dataset_type": "map_style",
        "dataset_copy_isolation": True,
        "dataset_fingerprint_verification": True,
        "deterministic_epoch_sampling": True,
        "validation_sequential_sampling": True,
        "dynamic_padding": True,
        "padding_side": "right",
        "pad_token_id": PAD_ID,
        "bos_token_id": BOS_ID,
        "eos_token_id": EOS_ID,
        "unk_token_id": UNK_ID,
        "ignore_index": IGNORE_INDEX,
        "default_vocab_size": DEFAULT_VOCAB_SIZE,
        "default_max_sequence_length": (
            DEFAULT_MAX_SEQUENCE_LENGTH
        ),
        "default_padding_multiple": (
            DEFAULT_PADDING_MULTIPLE
        ),
        "drop_last": False,
        "num_workers": 0,
        "response_only_supervision": True,
        "labels_pre_shifted": False,
        "global_rng_isolation": True,
        "complete_batch_audit_supported": True,
        "dataloader_reproducibility_supported": True,
        "model_parameter_updates": False,
        "benchmark_contamination_verified": False,
        "training_ready": False,
    }


# References --> ChatGPT