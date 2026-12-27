"""Tokenization and response-only training sample construction."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import statistics


MODULE_VERSION = "1.0.0"

IGNORE_INDEX = -100

QUESTION_PREFIX = "Question:\n"
REASONING_PREFIX = "\n\nReasoning:\n"
ANSWER_PREFIX = "\n\nAnswer:\n"

REQUIRED_SPECIAL_TOKENS = {
    "[PAD]": 0,
    "[BOS]": 1,
    "[EOS]": 2,
    "[UNK]": 3,
}


# ============================================================
# 1. CANONICAL SERIALIZATION
# ============================================================

def canonical_json(data):
    """Serialize data deterministically."""

    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def calculate_dataset_sha256(records):
    """Calculate an ordered canonical JSONL fingerprint."""

    digest = hashlib.sha256()

    for record in records:
        digest.update(
            canonical_json(record).encode("utf-8")
        )
        digest.update(b"\n")

    return digest.hexdigest()


# ============================================================
# 2. TOKENIZER CONFIGURATION
# ============================================================

def verify_tokenizer_configuration(
    tokenizer,
    expected_vocab_size=32_000,
):
    """Verify the existing tokenizer without modifying it."""

    actual_special_tokens = {
        token: tokenizer.token_to_id(token)
        for token in REQUIRED_SPECIAL_TOKENS
    }

    checks = {
        "vocabulary_size_correct": (
            tokenizer.get_vocab_size()
            == expected_vocab_size
        ),
        "special_token_ids_correct": (
            actual_special_tokens
            == REQUIRED_SPECIAL_TOKENS
        ),
        "automatic_truncation_disabled": (
            tokenizer.truncation is None
        ),
        "automatic_padding_disabled": (
            tokenizer.padding is None
        ),
    }

    return {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": actual_special_tokens,
    }


# ============================================================
# 3. TEXT ENCODING
# ============================================================

def encode_text(tokenizer, text):
    """Encode text without automatically adding special tokens."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return tokenizer.encode(
        text,
        add_special_tokens=False,
    ).ids


def validate_source_record(record):
    """Verify required source record fields."""

    required_fields = (
        "record_id",
        "category",
        "family",
        "difficulty",
        "template_id",
        "question",
        "reasoning",
        "answer",
    )

    if not isinstance(record, dict):
        raise TypeError("Record must be a dictionary.")

    for field in required_fields:

        if field not in record:
            raise ValueError(
                f"Missing required field: {field}"
            )

        if not isinstance(record[field], str):
            raise TypeError(
                f"Invalid field type: {field}"
            )

        if not record[field].strip():
            raise ValueError(
                f"Empty required field: {field}"
            )

    for field in ("question", "reasoning", "answer"):

        for special_token in REQUIRED_SPECIAL_TOKENS:

            if special_token in record[field]:
                raise ValueError(
                    f"Embedded special token in {field}: "
                    f"{special_token}"
                )


# ============================================================
# 4. TRAINING SAMPLE CONSTRUCTION
# ============================================================

def build_training_sample(
    record,
    tokenizer,
    max_sequence_length=512,
    min_question_tokens=3,
    min_reasoning_tokens=3,
    min_answer_tokens=1,
    pad_to_max_length=False,
):
    """Construct a response-only causal language modeling sample."""

    validate_source_record(record)

    if max_sequence_length < 1:
        raise ValueError(
            "Maximum sequence length must be positive."
        )

    pad_id = REQUIRED_SPECIAL_TOKENS["[PAD]"]
    bos_id = REQUIRED_SPECIAL_TOKENS["[BOS]"]
    eos_id = REQUIRED_SPECIAL_TOKENS["[EOS]"]
    unk_id = REQUIRED_SPECIAL_TOKENS["[UNK]"]

    question_ids = encode_text(
        tokenizer,
        record["question"],
    )

    reasoning_ids = encode_text(
        tokenizer,
        record["reasoning"],
    )

    answer_ids = encode_text(
        tokenizer,
        record["answer"],
    )

    if len(question_ids) < min_question_tokens:
        raise ValueError("QUESTION_TOO_SHORT")

    if len(reasoning_ids) < min_reasoning_tokens:
        raise ValueError("REASONING_TOO_SHORT")

    if len(answer_ids) < min_answer_tokens:
        raise ValueError("ANSWER_TOO_SHORT")

    prompt_text = (
        QUESTION_PREFIX
        + record["question"]
    )

    response_text = (
        REASONING_PREFIX
        + record["reasoning"]
        + ANSWER_PREFIX
        + record["answer"]
    )

    prompt_ids = encode_text(
        tokenizer,
        prompt_text,
    )

    response_ids = encode_text(
        tokenizer,
        response_text,
    )

    full_text = prompt_text + response_text

    full_text_ids = encode_text(
        tokenizer,
        full_text,
    )

    if full_text_ids != prompt_ids + response_ids:
        raise ValueError(
            "TOKENIZATION_BOUNDARY_MISMATCH"
        )

    forbidden_content_ids = {
        pad_id,
        bos_id,
        eos_id,
        unk_id,
    }

    if any(
        token_id in forbidden_content_ids
        for token_id in full_text_ids
    ):
        raise ValueError(
            "UNEXPECTED_SPECIAL_TOKEN"
        )

    input_ids = (
        [bos_id]
        + prompt_ids
        + response_ids
        + [eos_id]
    )

    sequence_length = len(input_ids)

    if sequence_length > max_sequence_length:
        raise ValueError("SEQUENCE_TOO_LONG")

    prompt_length = 1 + len(prompt_ids)

    response_length = len(response_ids) + 1

    labels = (
        [IGNORE_INDEX] * prompt_length
        + response_ids
        + [eos_id]
    )

    attention_mask = [1] * sequence_length

    padding_length = 0

    if pad_to_max_length:

        padding_length = (
            max_sequence_length
            - sequence_length
        )

        input_ids += [pad_id] * padding_length

        labels += [IGNORE_INDEX] * padding_length

        attention_mask += [0] * padding_length

    return {
        "record_id": record["record_id"],
        "category": record["category"],
        "family": record["family"],
        "difficulty": record["difficulty"],
        "template_id": record["template_id"],
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "sequence_length": sequence_length,
        "prompt_length": prompt_length,
        "response_length": response_length,
        "padding_length": padding_length,
        "question_token_count": len(question_ids),
        "reasoning_token_count": len(reasoning_ids),
        "answer_token_count": len(answer_ids),
        "supervised_token_count": response_length,
        "ignored_token_count": (
            prompt_length + padding_length
        ),
        "labels_shifted": False,
    }


# ============================================================
# 5. SAMPLE INTEGRITY VALIDATION
# ============================================================

def validate_training_sample(
    sample,
    vocab_size=32_000,
    max_sequence_length=512,
    strict=True,
):
    """Validate causal language modeling sample integrity."""

    input_ids = sample["input_ids"]
    labels = sample["labels"]
    attention_mask = sample["attention_mask"]

    sequence_length = sample["sequence_length"]
    prompt_length = sample["prompt_length"]
    response_length = sample["response_length"]
    padding_length = sample["padding_length"]

    pad_id = REQUIRED_SPECIAL_TOKENS["[PAD]"]
    bos_id = REQUIRED_SPECIAL_TOKENS["[BOS]"]
    eos_id = REQUIRED_SPECIAL_TOKENS["[EOS]"]
    unk_id = REQUIRED_SPECIAL_TOKENS["[UNK]"]

    checks = {
        "nonempty_sample": (
            len(input_ids) > 0
        ),
        "tensor_lengths_equal": (
            len(input_ids)
            == len(labels)
            == len(attention_mask)
        ),
        "maximum_length_respected": (
            len(input_ids) <= max_sequence_length
        ),
        "sequence_length_valid": (
            2 <= sequence_length <= len(input_ids)
        ),
        "prompt_length_valid": (
            1 < prompt_length < sequence_length
        ),
        "response_length_valid": (
            response_length >= 2
        ),
        "length_accounting_correct": (
            prompt_length + response_length
            == sequence_length
        ),
        "padding_accounting_correct": (
            sequence_length + padding_length
            == len(input_ids)
        ),
        "input_token_ids_valid": all(
            type(token_id) is int
            and 0 <= token_id < vocab_size
            for token_id in input_ids
        ),
        "label_ids_valid": all(
            type(label) is int
            and (
                label == IGNORE_INDEX
                or 0 <= label < vocab_size
            )
            for label in labels
        ),
        "bos_position_correct": (
            bool(input_ids)
            and input_ids[0] == bos_id
        ),
        "eos_position_correct": (
            0 < sequence_length <= len(input_ids)
            and input_ids[sequence_length - 1]
            == eos_id
        ),
        "single_bos_token": (
            input_ids.count(bos_id) == 1
        ),
        "single_eos_token": (
            input_ids.count(eos_id) == 1
        ),
        "unknown_tokens_absent": (
            unk_id not in input_ids
        ),
        "active_padding_absent": (
            pad_id not in input_ids[:sequence_length]
        ),
        "prompt_labels_masked": all(
            label == IGNORE_INDEX
            for label in labels[:prompt_length]
        ),
        "response_labels_supervised": (
            labels[prompt_length:sequence_length]
            == input_ids[prompt_length:sequence_length]
        ),
        "eos_label_supervised": (
            0 < sequence_length <= len(labels)
            and labels[sequence_length - 1]
            == eos_id
        ),
        "right_padding_correct": all(
            token_id == pad_id
            for token_id in input_ids[sequence_length:]
        ),
        "padding_labels_masked": all(
            label == IGNORE_INDEX
            for label in labels[sequence_length:]
        ),
        "attention_mask_correct": (
            attention_mask
            == [1] * sequence_length
            + [0] * padding_length
        ),
        "supervised_token_count_correct": (
            sum(
                label != IGNORE_INDEX
                for label in labels
            )
            == sample["supervised_token_count"]
            == response_length
        ),
        "ignored_token_count_correct": (
            labels.count(IGNORE_INDEX)
            == sample["ignored_token_count"]
            == prompt_length + padding_length
        ),
        "labels_not_pre_shifted": (
            sample["labels_shifted"] is False
        ),
        "causal_shift_preserves_response_targets": (
            labels[1:].count(IGNORE_INDEX)
            == labels.count(IGNORE_INDEX) - 1
            and sum(
                label != IGNORE_INDEX
                for label in labels[1:]
            ) == response_length
        ),
    }

    report = {
        "record_id": sample["record_id"],
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": [
            name
            for name, passed in checks.items()
            if not passed
        ],
        "passed": all(checks.values()),
    }

    if strict and not report["passed"]:
        raise ValueError(
            f"Sample integrity failed: "
            f"{report['failed_checks']}"
        )

    return report


# ============================================================
# 6. DATASET STATISTICS
# ============================================================

def calculate_length_statistics(values):
    """Calculate descriptive token length statistics."""

    if not values:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "standard_deviation": None,
        }

    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "standard_deviation": (
            statistics.pstdev(values)
        ),
    }


def calculate_sample_statistics(samples):
    """Summarize tokenized training samples."""

    sequence_lengths = [
        sample["sequence_length"]
        for sample in samples
    ]

    prompt_lengths = [
        sample["prompt_length"]
        for sample in samples
    ]

    response_lengths = [
        sample["response_length"]
        for sample in samples
    ]

    total_active_tokens = sum(sequence_lengths)

    total_supervised_tokens = sum(
        response_lengths
    )

    total_padding_tokens = sum(
        sample["padding_length"]
        for sample in samples
    )

    return {
        "total_samples": len(samples),
        "category_counts": dict(
            Counter(
                sample["category"]
                for sample in samples
            )
        ),
        "difficulty_counts": dict(
            Counter(
                sample["difficulty"]
                for sample in samples
            )
        ),
        "sequence_length_statistics": (
            calculate_length_statistics(
                sequence_lengths
            )
        ),
        "prompt_length_statistics": (
            calculate_length_statistics(
                prompt_lengths
            )
        ),
        "response_length_statistics": (
            calculate_length_statistics(
                response_lengths
            )
        ),
        "total_active_tokens": total_active_tokens,
        "total_supervised_tokens": (
            total_supervised_tokens
        ),
        "total_padding_tokens": total_padding_tokens,
        "supervised_token_ratio": (
            total_supervised_tokens
            / total_active_tokens
            if total_active_tokens
            else 0.0
        ),
    }


# ============================================================
# 7. DATASET TOKENIZATION
# ============================================================

def tokenize_dataset(
    records,
    tokenizer,
    expected_dataset_sha256=None,
    expected_vocab_size=32_000,
    max_sequence_length=512,
    min_question_tokens=3,
    min_reasoning_tokens=3,
    min_answer_tokens=1,
    pad_to_max_length=False,
):
    """Tokenize records without modifying the source dataset."""

    if not isinstance(records, list):
        raise TypeError(
            "Records must be provided as a list."
        )

    if not records:
        raise ValueError(
            "Source dataset must not be empty."
        )

    tokenizer_report = (
        verify_tokenizer_configuration(
            tokenizer,
            expected_vocab_size,
        )
    )

    if not tokenizer_report["passed"]:
        raise ValueError(
            "Tokenizer configuration verification failed."
        )

    tokenizer_state_before = hashlib.sha256(
        tokenizer.to_str().encode("utf-8")
    ).hexdigest()

    source_sha256_before = (
        calculate_dataset_sha256(records)
    )

    if (
        expected_dataset_sha256 is not None
        and source_sha256_before
        != expected_dataset_sha256
    ):
        raise ValueError(
            "Source dataset fingerprint mismatch."
        )

    samples = []
    rejections = []

    rejection_counts = Counter()

    total_sample_checks = 0
    passed_sample_checks = 0

    accepted_source_indices = []

    for source_index, record in enumerate(records):

        try:
            sample = build_training_sample(
                record=record,
                tokenizer=tokenizer,
                max_sequence_length=(
                    max_sequence_length
                ),
                min_question_tokens=(
                    min_question_tokens
                ),
                min_reasoning_tokens=(
                    min_reasoning_tokens
                ),
                min_answer_tokens=(
                    min_answer_tokens
                ),
                pad_to_max_length=(
                    pad_to_max_length
                ),
            )

        except (ValueError, TypeError) as error:

            reason = str(error)

            rejection_counts[reason] += 1

            rejections.append({
                "source_index": source_index,
                "reason": reason,
                "record": deepcopy(record),
            })

            continue

        validation_report = (
            validate_training_sample(
                sample,
                vocab_size=expected_vocab_size,
                max_sequence_length=(
                    max_sequence_length
                ),
                strict=True,
            )
        )

        total_sample_checks += (
            validation_report["total_checks"]
        )

        passed_sample_checks += (
            validation_report["passed_checks"]
        )

        samples.append(sample)

        accepted_source_indices.append(
            source_index
        )

    source_sha256_after = (
        calculate_dataset_sha256(records)
    )

    tokenizer_state_after = hashlib.sha256(
        tokenizer.to_str().encode("utf-8")
    ).hexdigest()

    rejected_source_indices = [
        rejection["source_index"]
        for rejection in rejections
    ]

    accounted_indices = (
        accepted_source_indices
        + rejected_source_indices
    )

    checks = {
        "tokenizer_configuration_verified": (
            tokenizer_report["passed"]
        ),
        "tokenizer_state_preserved": (
            tokenizer_state_before
            == tokenizer_state_after
        ),
        "original_dataset_preserved": (
            source_sha256_before
            == source_sha256_after
        ),
        "source_digest_verified_if_supplied": (
            expected_dataset_sha256 is None
            or source_sha256_before
            == expected_dataset_sha256
        ),
        "record_accounting_correct": (
            len(samples) + len(rejections)
            == len(records)
        ),
        "source_index_partition_correct": (
            sorted(accounted_indices)
            == list(range(len(records)))
        ),
        "nonempty_tokenized_dataset": (
            len(samples) > 0
        ),
        "all_sample_checks_passed": (
            total_sample_checks
            == passed_sample_checks
        ),
        "record_ids_preserved": all(
            sample["record_id"]
            == records[source_index]["record_id"]
            for sample, source_index in zip(
                samples,
                accepted_source_indices,
            )
        ),
        "record_ids_unique": (
            len({
                sample["record_id"]
                for sample in samples
            }) == len(samples)
        ),
        "rejected_records_preserved": all(
            rejection["record"]
            == records[rejection["source_index"]]
            for rejection in rejections
        ),
        "no_sequence_truncation": all(
            sample["sequence_length"]
            <= max_sequence_length
            for sample in samples
        ),
    }

    report = {
        "module_version": MODULE_VERSION,
        "source_records": len(records),
        "accepted_records": len(samples),
        "rejected_records": len(rejections),
        "accepted_source_indices": (
            accepted_source_indices
        ),
        "rejected_source_indices": (
            rejected_source_indices
        ),
        "rejection_counts": dict(
            rejection_counts
        ),
        "source_dataset_sha256": (
            source_sha256_before
        ),
        "tokenized_dataset_sha256": (
            calculate_dataset_sha256(samples)
        ),
        "tokenizer_configuration": (
            tokenizer_report
        ),
        "tokenizer_state_preserved": (
            tokenizer_state_before
            == tokenizer_state_after
        ),
        "sample_checks_total": (
            total_sample_checks
        ),
        "sample_checks_passed": (
            passed_sample_checks
        ),
        "statistics": (
            calculate_sample_statistics(samples)
        ),
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": [
            name
            for name, passed in checks.items()
            if not passed
        ],
        "passed": all(checks.values()),
        "token_length_verified": (
            all(checks.values())
        ),
        "response_only_supervision_verified": (
            bool(samples)
            and total_sample_checks
            == passed_sample_checks
        ),
        "truncation_policy": "reject_overlength",
        "padding_side": "right",
        "pad_to_max_length": pad_to_max_length,
        "labels_shifted": False,
        "benchmark_contamination_verified": False,
        "train_validation_split_created": False,
        "training_ready": False,
    }

    return samples, rejections, report


# ============================================================
# 8. MODULE SELF-TESTS
# ============================================================

def run_self_tests(tokenizer, strict=True):
    """Run deterministic tests using the existing tokenizer."""

    record = {
        "record_id": "tokenization_self_test_001",
        "category": "mathematical_reasoning",
        "family": "arithmetic",
        "difficulty": "easy",
        "template_id": "arithmetic_easy_001",
        "question": "What is the sum of 12 and 8?",
        "reasoning": (
            "1. Add 12 and 8.\n"
            "2. The result is 20."
        ),
        "answer": "20",
    }

    original_record = deepcopy(record)

    sample = build_training_sample(
        record,
        tokenizer,
    )

    repeated_sample = build_training_sample(
        record,
        tokenizer,
    )

    padded_sample = build_training_sample(
        record,
        tokenizer,
        pad_to_max_length=True,
    )

    sample_report = validate_training_sample(
        sample,
        strict=False,
    )

    padded_report = validate_training_sample(
        padded_sample,
        strict=False,
    )

    mutated_sample = deepcopy(sample)

    mutated_sample["labels"][0] = (
        REQUIRED_SPECIAL_TOKENS["[BOS]"]
    )

    mutation_report = validate_training_sample(
        mutated_sample,
        strict=False,
    )

    overlength_rejected = False

    try:
        build_training_sample(
            record,
            tokenizer,
            max_sequence_length=4,
        )
    except ValueError as error:
        overlength_rejected = (
            str(error) == "SEQUENCE_TOO_LONG"
        )

    embedded_special_token_rejected = False

    invalid_record = deepcopy(record)

    invalid_record["question"] += " [EOS]"

    try:
        build_training_sample(
            invalid_record,
            tokenizer,
        )
    except ValueError:
        embedded_special_token_rejected = True

    records = [deepcopy(record)]

    expected_digest = (
        calculate_dataset_sha256(records)
    )

    samples, rejections, dataset_report = (
        tokenize_dataset(
            records,
            tokenizer,
            expected_dataset_sha256=expected_digest,
        )
    )

    invalid_digest_rejected = False

    try:
        tokenize_dataset(
            records,
            tokenizer,
            expected_dataset_sha256="0" * 64,
        )
    except ValueError as error:
        invalid_digest_rejected = (
            str(error)
            == "Source dataset fingerprint mismatch."
        )

    checks = {
        "tokenizer_configuration_valid": (
            verify_tokenizer_configuration(
                tokenizer
            )["passed"]
        ),
        "unpadded_sample_valid": (
            sample_report["passed"]
        ),
        "padded_sample_valid": (
            padded_report["passed"]
        ),
        "fixed_padding_length_correct": (
            len(padded_sample["input_ids"]) == 512
        ),
        "deterministic_sample_construction": (
            sample == repeated_sample
        ),
        "original_record_preserved": (
            record == original_record
        ),
        "invalid_prompt_label_rejected": (
            not mutation_report["passed"]
        ),
        "overlength_sample_rejected": (
            overlength_rejected
        ),
        "embedded_special_token_rejected": (
            embedded_special_token_rejected
        ),
        "dataset_tokenization_valid": (
            dataset_report["passed"]
        ),
        "dataset_record_accounting_correct": (
            len(samples) == 1
            and len(rejections) == 0
        ),
        "dataset_fingerprint_verified": (
            dataset_report["source_dataset_sha256"]
            == expected_digest
        ),
        "invalid_dataset_digest_rejected": (
            invalid_digest_rejected
        ),
        "tokenizer_state_preserved": (
            dataset_report[
                "tokenizer_state_preserved"
            ]
        ),
        "training_readiness_not_claimed": (
            dataset_report["training_ready"]
            is False
        ),
    }

    report = {
        "module_version": MODULE_VERSION,
        "checks": checks,
        "total_tests": len(checks),
        "passed_tests": sum(checks.values()),
        "failed_tests": [
            name
            for name, passed in checks.items()
            if not passed
        ],
        "passed": all(checks.values()),
    }

    if strict and not report["passed"]:
        raise RuntimeError(
            f"Tokenization self-tests failed: "
            f"{report['failed_tests']}"
        )

    return report


# ============================================================
# 9. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return tokenization module configuration."""

    return {
        "module_version": MODULE_VERSION,
        "ignore_index": IGNORE_INDEX,
        "required_special_tokens": dict(
            REQUIRED_SPECIAL_TOKENS
        ),
        "question_prefix": QUESTION_PREFIX,
        "reasoning_prefix": REASONING_PREFIX,
        "answer_prefix": ANSWER_PREFIX,
        "loss_supervision": "response_only",
        "truncation_policy": "reject_overlength",
        "padding_side": "right",
        "dynamic_padding_supported": True,
        "tokenizer_modification_allowed": False,
        "labels_pre_shifted": False,
        "benchmark_contamination_verified": False,
    }


# References --> ChatGPT