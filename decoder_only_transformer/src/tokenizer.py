
"""
Tokenizer loading, integrity verification, and tokenization analysis.

This module provides environment-independent utilities for validating
pretrained tokenizers in decoder-only Transformer research experiments.

Source artifacts are treated as immutable. Verification results are
returned as JSON-serializable dictionaries for downstream reporting.
"""

from __future__ import annotations

import hashlib
import json
import math

from pathlib import Path
from collections import Counter
from importlib.metadata import version
from typing import Any, Mapping, Sequence

from tokenizers import Tokenizer


# ============================================================
# MODULE CONFIGURATION
# ============================================================

MODULE_VERSION = "1.0.0"

DEFAULT_HASH_CHUNK_SIZE = 1024 * 1024

DEFAULT_SPECIAL_TOKENS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
}

DEFAULT_TEST_CASES = {
    "plain_english": (
        "The quick brown fox jumps over the lazy dog."
    ),
    "multiple_spaces": (
        "One  two   three."
    ),
    "leading_trailing_spaces": (
        "  Leading and trailing spaces.  "
    ),
    "multiline_text": (
        "First line.\nSecond line.\nThird line."
    ),
    "tabs_and_whitespace": (
        "Column A\tColumn B\n"
    ),
    "integer_arithmetic": (
        "What is 125 + 375? The answer is 500."
    ),
    "multiplication": (
        "24 * 16 = 384"
    ),
    "division": (
        "144 / 12 = 12"
    ),
    "decimal_arithmetic": (
        "3.14 + 2.71 = 5.85"
    ),
    "negative_numbers": (
        "-15 + 8 = -7"
    ),
    "fractions": (
        "1/2 + 1/4 = 3/4"
    ),
    "algebra": (
        "Solve for x: 2x + 5 = 17."
    ),
    "mathematical_symbols": (
        "x² + y² = z²; π ≈ 3.14159; √16 = 4"
    ),
    "reasoning_steps": (
        "Question: A box contains 12 apples. "
        "Three apples are removed.\n"
        "Step 1: Identify the initial quantity: 12.\n"
        "Step 2: Subtract 3 from 12.\n"
        "Answer: 9."
    ),
    "structured_reasoning": (
        "Question: What is 8 times 7?\n"
        "Reasoning: Multiply 8 by 7.\n"
        "Final answer: 56."
    ),
    "multiple_choice": (
        "Question: Which number is prime?\n"
        "A. 4\nB. 6\nC. 7\nD. 8\nAnswer: C"
    ),
    "python_code": (
        "def add(a, b):\n"
        "    return a + b\n"
    ),
    "unicode_text": (
        "Café, naïve, résumé, İstanbul."
    ),
    "multilingual_text": (
        "Hello, Merhaba, こんにちは, مرحبا."
    ),
    "emoji_text": (
        "Calculation complete: 42 ✓ 🚀"
    ),
    "empty_string": "",
    "single_space": " ",
    "single_character": "A",
    "repeated_characters": "aaaaaaaaaaaaaaaa",
}


# ============================================================
# 1. FILE FINGERPRINTING
# ============================================================

def calculate_file_sha256(
    file_path: str | Path,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> str:
    """Calculate a file's SHA-256 fingerprint."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    digest = hashlib.sha256()

    with file_path.open("rb") as file:

        while True:

            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def validate_sha256_digest(digest: str) -> None:
    """Validate the format of a SHA-256 reference digest."""

    if not isinstance(digest, str):
        raise TypeError("SHA-256 digest must be a string.")

    if len(digest) != 64:
        raise ValueError("SHA-256 digest must contain 64 characters.")

    if any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("Invalid SHA-256 hexadecimal digest.")


def fingerprint_file(file_path: str | Path) -> dict[str, Any]:
    """Fingerprint a file and check its stability during hashing."""

    file_path = Path(file_path).resolve(strict=True)

    before = file_path.stat()

    digest = calculate_file_sha256(file_path)

    after = file_path.stat()

    stable = (
        before.st_size == after.st_size
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_ino == after.st_ino
        and before.st_dev == after.st_dev
    )

    if not stable:
        raise RuntimeError(
            f"Source file changed during hashing: {file_path}"
        )

    return {
        "path": str(file_path),
        "size_bytes": after.st_size,
        "sha256": digest,
        "modified_time_ns": after.st_mtime_ns,
    }


# ============================================================
# 2. TOKENIZER LOADING
# ============================================================

def load_tokenizer(
    tokenizer_path: str | Path,
    expected_sha256: str | None = None,
) -> Tokenizer:
    """Load a tokenizer after optional file identity verification."""

    tokenizer_path = Path(tokenizer_path).resolve(strict=True)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

    if expected_sha256 is not None:

        validate_sha256_digest(expected_sha256)

        actual_sha256 = calculate_file_sha256(tokenizer_path)

        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                "Tokenizer SHA-256 verification failed. "
                f"Expected: {expected_sha256}; "
                f"Actual: {actual_sha256}"
            )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    if not isinstance(tokenizer, Tokenizer):
        raise TypeError("Unexpected tokenizer object type.")

    return tokenizer


# ============================================================
# 3. TOKENIZER CONFIGURATION INSPECTION
# ============================================================

def inspect_tokenizer_configuration(
    tokenizer: Tokenizer,
) -> dict[str, Any]:
    """Inspect serialized tokenizer configuration."""

    configuration = json.loads(tokenizer.to_str())

    model = configuration.get("model") or {}

    normalizer = configuration.get("normalizer")

    pre_tokenizer = configuration.get("pre_tokenizer")

    decoder = configuration.get("decoder")

    post_processor = configuration.get("post_processor")

    return {
        "model_type": model.get("type"),
        "model_unknown_token": model.get("unk_token"),
        "model_dropout": model.get("dropout"),
        "byte_fallback": model.get("byte_fallback"),
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "decoder": decoder,
        "post_processor": post_processor,
        "padding": configuration.get("padding"),
        "truncation": configuration.get("truncation"),
        "added_token_count": len(
            configuration.get("added_tokens", [])
        ),
        "vocab_size_without_added_tokens": (
            tokenizer.get_vocab_size(with_added_tokens=False)
        ),
        "vocab_size_with_added_tokens": (
            tokenizer.get_vocab_size(with_added_tokens=True)
        ),
    }


# ============================================================
# 4. VOCABULARY INTEGRITY
# ============================================================

def verify_vocabulary(
    tokenizer: Tokenizer,
    expected_vocab_size: int,
) -> dict[str, Any]:
    """Verify vocabulary size, token IDs, and bidirectional mapping."""

    if expected_vocab_size <= 0:
        raise ValueError("Expected vocabulary size must be positive.")

    vocabulary = tokenizer.get_vocab(with_added_tokens=True)

    vocabulary_size = len(vocabulary)

    token_ids = list(vocabulary.values())

    unique_ids = set(token_ids)

    expected_ids = set(range(expected_vocab_size))

    duplicate_id_count = len(token_ids) - len(unique_ids)

    missing_ids = sorted(expected_ids - unique_ids)

    unexpected_ids = sorted(unique_ids - expected_ids)

    token_to_id_errors = []

    id_to_token_errors = []

    for token, token_id in vocabulary.items():

        if tokenizer.token_to_id(token) != token_id:

            token_to_id_errors.append({
                "token": token,
                "expected_id": token_id,
                "actual_id": tokenizer.token_to_id(token),
            })

        if tokenizer.id_to_token(token_id) != token:

            id_to_token_errors.append({
                "token_id": token_id,
                "expected_token": token,
                "actual_token": tokenizer.id_to_token(token_id),
            })

    checks = {
        "expected_vocabulary_size": (
            vocabulary_size == expected_vocab_size
        ),
        "reported_vocabulary_size_consistent": (
            tokenizer.get_vocab_size(with_added_tokens=True)
            == vocabulary_size
        ),
        "token_ids_unique": duplicate_id_count == 0,
        "token_ids_contiguous": unique_ids == expected_ids,
        "token_ids_non_negative": all(
            token_id >= 0 for token_id in token_ids
        ),
        "token_to_id_mapping_consistent": (
            not token_to_id_errors
        ),
        "id_to_token_mapping_consistent": (
            not id_to_token_errors
        ),
    }

    return {
        "expected_vocab_size": expected_vocab_size,
        "actual_vocab_size": vocabulary_size,
        "minimum_token_id": min(token_ids) if token_ids else None,
        "maximum_token_id": max(token_ids) if token_ids else None,
        "unique_token_ids": len(unique_ids),
        "duplicate_id_count": duplicate_id_count,
        "missing_id_count": len(missing_ids),
        "unexpected_id_count": len(unexpected_ids),
        "missing_id_examples": missing_ids[:20],
        "unexpected_id_examples": unexpected_ids[:20],
        "token_to_id_error_count": len(token_to_id_errors),
        "id_to_token_error_count": len(id_to_token_errors),
        "token_to_id_error_examples": token_to_id_errors[:20],
        "id_to_token_error_examples": id_to_token_errors[:20],
        "checks": checks,
        "passed": all(checks.values()),
    }


# ============================================================
# 5. SPECIAL TOKEN INTEGRITY
# ============================================================

def verify_special_tokens(
    tokenizer: Tokenizer,
    expected_special_tokens: Mapping[str, int],
) -> dict[str, Any]:
    """Verify special token identities and serialized registration."""

    if not expected_special_tokens:
        raise ValueError("Expected special tokens cannot be empty.")

    configuration = json.loads(tokenizer.to_str())

    registered_special_tokens = {
        entry["content"]: entry["id"]
        for entry in configuration.get("added_tokens", [])
        if entry.get("special") is True
    }

    checks = {}

    token_records = {}

    for token, expected_id in expected_special_tokens.items():

        actual_id = tokenizer.token_to_id(token)

        actual_token = tokenizer.id_to_token(expected_id)

        encoded_ids = tokenizer.encode(
            token,
            add_special_tokens=False,
        ).ids

        decoded_token = tokenizer.decode(
            [expected_id],
            skip_special_tokens=False,
        )

        decoded_without_special = tokenizer.decode(
            [expected_id],
            skip_special_tokens=True,
        )

        token_checks = {
            "token_id_match": actual_id == expected_id,
            "reverse_mapping_match": actual_token == token,
            "single_token_encoding": encoded_ids == [expected_id],
            "registered_as_special": (
                registered_special_tokens.get(token) == expected_id
            ),
            "decode_preserves_special_token": decoded_token == token,
            "skip_special_tokens_supported": (
                decoded_without_special == ""
            ),
        }

        token_records[token] = {
            "expected_id": expected_id,
            "actual_id": actual_id,
            "encoded_ids": encoded_ids,
            "decoded_token": decoded_token,
            "checks": token_checks,
            "passed": all(token_checks.values()),
        }

        for check_name, passed in token_checks.items():

            checks[f"{token}:{check_name}"] = passed

    checks["expected_special_token_ids_unique"] = (
        len(set(expected_special_tokens.values()))
        == len(expected_special_tokens)
    )

    return {
        "expected_special_tokens": dict(expected_special_tokens),
        "registered_special_tokens": registered_special_tokens,
        "token_records": token_records,
        "checks": checks,
        "passed": all(checks.values()),
    }


# ============================================================
# 6. ENCODE-DECODE ROUNDTRIP VERIFICATION
# ============================================================

def verify_roundtrip(
    tokenizer: Tokenizer,
    test_cases: Mapping[str, str],
    expected_vocab_size: int,
    unknown_token_id: int | None = None,
) -> dict[str, Any]:
    """Verify exact text reconstruction and valid encoded token IDs."""

    if not test_cases:
        raise ValueError("Roundtrip test cases cannot be empty.")

    checks = {}

    records = {}

    for case_name, original_text in test_cases.items():

        if not isinstance(original_text, str):
            raise TypeError(f"Invalid test text: {case_name}")

        encoding = tokenizer.encode(
            original_text,
            add_special_tokens=False,
        )

        token_ids = encoding.ids

        decoded_text = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
        )

        reencoded_ids = tokenizer.encode(
            decoded_text,
            add_special_tokens=False,
        ).ids

        unknown_token_count = (
            token_ids.count(unknown_token_id)
            if unknown_token_id is not None
            else None
        )

        case_checks = {
            "exact_text_reconstruction": (
                decoded_text == original_text
            ),
            "reencoding_consistency": (
                reencoded_ids == token_ids
            ),
            "token_ids_within_vocabulary": all(
                0 <= token_id < expected_vocab_size
                for token_id in token_ids
            ),
            "token_and_id_counts_consistent": (
                len(encoding.tokens) == len(token_ids)
            ),
            "empty_input_consistency": (
                bool(token_ids) if original_text else not token_ids
            ),
        }

        if unknown_token_id is not None:

            case_checks["no_unknown_tokens"] = (
                unknown_token_count == 0
            )

        records[case_name] = {
            "original_text": original_text,
            "decoded_text": decoded_text,
            "token_ids": token_ids,
            "tokens": encoding.tokens,
            "token_count": len(token_ids),
            "unknown_token_count": unknown_token_count,
            "checks": case_checks,
            "passed": all(case_checks.values()),
        }

        for check_name, passed in case_checks.items():

            checks[f"{case_name}:{check_name}"] = passed

    passed_cases = sum(
        record["passed"] for record in records.values()
    )

    return {
        "total_cases": len(records),
        "passed_cases": passed_cases,
        "failed_cases": len(records) - passed_cases,
        "records": records,
        "checks": checks,
        "passed": all(checks.values()),
    }


# ============================================================
# 7. TOKENIZATION DETERMINISM
# ============================================================

def verify_determinism(
    tokenizer: Tokenizer,
    test_cases: Mapping[str, str],
    repetitions: int = 5,
) -> dict[str, Any]:
    """Compare repeated encodings and batch encoding results."""

    if repetitions < 2:
        raise ValueError("At least two repetitions are required.")

    if not test_cases:
        raise ValueError("Determinism test cases cannot be empty.")

    def encoding_signature(encoding):
        """Return observable encoding properties."""

        return (
            tuple(encoding.ids),
            tuple(encoding.tokens),
            tuple(encoding.offsets),
            tuple(encoding.attention_mask),
            tuple(encoding.special_tokens_mask),
            tuple(encoding.type_ids),
        )

    checks = {}

    records = {}

    case_names = list(test_cases)

    texts = [test_cases[name] for name in case_names]

    batch_encodings = tokenizer.encode_batch(
        texts,
        add_special_tokens=False,
    )

    checks["batch_size_consistent"] = (
        len(batch_encodings) == len(texts)
    )

    for index, case_name in enumerate(case_names):

        text = test_cases[case_name]

        reference = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        reference_signature = encoding_signature(reference)

        repeated_signatures = [
            encoding_signature(
                tokenizer.encode(
                    text,
                    add_special_tokens=False,
                )
            )
            for _ in range(repetitions - 1)
        ]

        repeated_encoding_match = all(
            signature == reference_signature
            for signature in repeated_signatures
        )

        batch_encoding_match = (
            index < len(batch_encodings)
            and encoding_signature(batch_encodings[index])
            == reference_signature
        )

        case_checks = {
            "repeated_encoding_consistent": (
                repeated_encoding_match
            ),
            "batch_encoding_consistent": (
                batch_encoding_match
            ),
        }

        records[case_name] = {
            "repetitions": repetitions,
            "reference_token_ids": reference.ids,
            "checks": case_checks,
            "passed": all(case_checks.values()),
        }

        for check_name, passed in case_checks.items():

            checks[f"{case_name}:{check_name}"] = passed

    return {
        "total_cases": len(records),
        "repetitions_per_case": repetitions,
        "passed_cases": sum(
            record["passed"] for record in records.values()
        ),
        "records": records,
        "checks": checks,
        "passed": all(checks.values()),
    }


# ============================================================
# 8. TOKENIZATION STATISTICS
# ============================================================

def analyze_tokenization(
    tokenizer: Tokenizer,
    test_cases: Mapping[str, str],
    unknown_token_id: int | None = None,
) -> dict[str, Any]:
    """Calculate descriptive tokenization statistics."""

    records = {}

    token_frequency = Counter()

    total_characters = 0

    total_utf8_bytes = 0

    total_words = 0

    total_tokens = 0

    total_unknown_tokens = 0

    for case_name, text in test_cases.items():

        encoding = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        token_ids = encoding.ids

        character_count = len(text)

        byte_count = len(text.encode("utf-8"))

        word_count = len(text.split())

        token_count = len(token_ids)

        unknown_count = (
            token_ids.count(unknown_token_id)
            if unknown_token_id is not None
            else None
        )

        token_frequency.update(token_ids)

        total_characters += character_count

        total_utf8_bytes += byte_count

        total_words += word_count

        total_tokens += token_count

        if unknown_count is not None:

            total_unknown_tokens += unknown_count

        records[case_name] = {
            "character_count": character_count,
            "utf8_byte_count": byte_count,
            "word_count": word_count,
            "token_count": token_count,
            "unique_token_count": len(set(token_ids)),
            "unknown_token_count": unknown_count,
            "characters_per_token": (
                character_count / token_count
                if token_count else None
            ),
            "bytes_per_token": (
                byte_count / token_count
                if token_count else None
            ),
            "tokens_per_word": (
                token_count / word_count
                if word_count else None
            ),
        }

    token_entropy_bits = (
        -sum(
            (count / total_tokens)
            * math.log2(count / total_tokens)
            for count in token_frequency.values()
        )
        if total_tokens else None
    )

    return {
        "total_cases": len(test_cases),
        "total_characters": total_characters,
        "total_utf8_bytes": total_utf8_bytes,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "unique_token_ids_observed": len(token_frequency),
        "total_unknown_tokens": (
            total_unknown_tokens
            if unknown_token_id is not None
            else None
        ),
        "unknown_token_rate": (
            total_unknown_tokens / total_tokens
            if total_tokens and unknown_token_id is not None
            else None
        ),
        "mean_characters_per_token": (
            total_characters / total_tokens
            if total_tokens else None
        ),
        "mean_bytes_per_token": (
            total_utf8_bytes / total_tokens
            if total_tokens else None
        ),
        "mean_tokens_per_word": (
            total_tokens / total_words
            if total_words else None
        ),
        "observed_token_entropy_bits": token_entropy_bits,
        "records": records,
    }


# ============================================================
# 9. TOKENIZER OBJECT FINGERPRINT
# ============================================================

def calculate_tokenizer_state_sha256(
    tokenizer: Tokenizer,
) -> str:
    """Fingerprint the canonical serialized tokenizer state."""

    configuration = json.loads(tokenizer.to_str())

    canonical_json = json.dumps(
        configuration,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        canonical_json.encode("utf-8")
    ).hexdigest()


# ============================================================
# 10. COMPLETE TOKENIZER VERIFICATION PIPELINE
# ============================================================

def verify_tokenizer(
    tokenizer_path: str | Path,
    expected_sha256: str,
    expected_vocab_size: int,
    expected_special_tokens: Mapping[str, int] | None = None,
    test_cases: Mapping[str, str] | None = None,
    determinism_repetitions: int = 5,
    expected_model_type: str = "BPE",
    strict: bool = True,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Execute the complete tokenizer verification pipeline."""

    tokenizer_path = Path(tokenizer_path).resolve(strict=True)

    validate_sha256_digest(expected_sha256)

    special_tokens = dict(
        DEFAULT_SPECIAL_TOKENS
        if expected_special_tokens is None
        else expected_special_tokens
    )

    selected_test_cases = dict(
        DEFAULT_TEST_CASES
        if test_cases is None
        else test_cases
    )

    source_before = fingerprint_file(tokenizer_path)

    if source_before["sha256"] != expected_sha256:

        raise RuntimeError(
            "Tokenizer source identity verification failed."
        )

    tokenizer = load_tokenizer(
        tokenizer_path=tokenizer_path,
        expected_sha256=expected_sha256,
    )

    state_sha256_before = calculate_tokenizer_state_sha256(
        tokenizer
    )

    configuration = inspect_tokenizer_configuration(
        tokenizer
    )

    configuration_checks = {
        "expected_model_type": (
            configuration["model_type"] == expected_model_type
        ),
        "model_dropout_disabled": (
            configuration["model_dropout"] in (None, 0.0)
        ),
        "padding_disabled": (
            configuration["padding"] is None
        ),
        "truncation_disabled": (
            configuration["truncation"] is None
        ),
    }

    vocabulary_report = verify_vocabulary(
        tokenizer=tokenizer,
        expected_vocab_size=expected_vocab_size,
    )

    special_tokens_report = verify_special_tokens(
        tokenizer=tokenizer,
        expected_special_tokens=special_tokens,
    )

    unknown_token_id = special_tokens.get("<unk>")

    roundtrip_report = verify_roundtrip(
        tokenizer=tokenizer,
        test_cases=selected_test_cases,
        expected_vocab_size=expected_vocab_size,
        unknown_token_id=unknown_token_id,
    )

    determinism_report = verify_determinism(
        tokenizer=tokenizer,
        test_cases=selected_test_cases,
        repetitions=determinism_repetitions,
    )

    statistics_report = analyze_tokenization(
        tokenizer=tokenizer,
        test_cases=selected_test_cases,
        unknown_token_id=unknown_token_id,
    )

    state_sha256_after = calculate_tokenizer_state_sha256(
        tokenizer
    )

    source_after = fingerprint_file(tokenizer_path)

    source_integrity_checks = {
        "original_source_sha256_match": (
            source_before["sha256"] == expected_sha256
        ),
        "final_source_sha256_match": (
            source_after["sha256"] == expected_sha256
        ),
        "source_file_unchanged": (
            source_before == source_after
        ),
        "tokenizer_state_unchanged": (
            state_sha256_before == state_sha256_after
        ),
    }

    check_groups = {
        "source_integrity": source_integrity_checks,
        "configuration": configuration_checks,
        "vocabulary": vocabulary_report["checks"],
        "special_tokens": special_tokens_report["checks"],
        "roundtrip": roundtrip_report["checks"],
        "determinism": determinism_report["checks"],
    }

    all_checks = {
        f"{group_name}.{check_name}": bool(passed)
        for group_name, group_checks in check_groups.items()
        for check_name, passed in group_checks.items()
    }

    failed_checks = [
        name
        for name, passed in all_checks.items()
        if not passed
    ]

    verification_passed = not failed_checks

    test_suite_sha256 = hashlib.sha256(
        json.dumps(
            selected_test_cases,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    report = {
        "schema_version": "1.0.0",
        "module_version": MODULE_VERSION,
        "tokenizers_version": version("tokenizers"),
        "expected_source_sha256": expected_sha256,
        "source_before": source_before,
        "source_after": source_after,
        "tokenizer_state_sha256_before": state_sha256_before,
        "tokenizer_state_sha256_after": state_sha256_after,
        "expected_vocab_size": expected_vocab_size,
        "expected_special_tokens": special_tokens,
        "test_suite_sha256": test_suite_sha256,
        "test_cases": selected_test_cases,
        "configuration": configuration,
        "configuration_checks": configuration_checks,
        "vocabulary": vocabulary_report,
        "special_tokens": special_tokens_report,
        "roundtrip": roundtrip_report,
        "determinism": determinism_report,
        "statistics": statistics_report,
        "source_integrity_checks": source_integrity_checks,
        "checks": all_checks,
        "summary": {
            "total_checks": len(all_checks),
            "passed_checks": sum(all_checks.values()),
            "failed_checks": len(failed_checks),
            "failed_check_names": failed_checks,
            "verification_passed": verification_passed,
            "source_file_modified": source_before != source_after,
            "tokenizer_state_modified": (
                state_sha256_before != state_sha256_after
            ),
            "parameter_updates": 0,
        },
    }

    # Ensure the complete report is JSON-serializable.
    json.dumps(report, ensure_ascii=False, allow_nan=False)

    if strict and not verification_passed:

        raise RuntimeError(
            "Tokenizer integrity verification failed: "
            + ", ".join(failed_checks)
        )

    return tokenizer, report


# ============================================================
# 11. PUBLIC MODULE INTERFACE
# ============================================================

__all__ = [
    "MODULE_VERSION",
    "DEFAULT_SPECIAL_TOKENS",
    "DEFAULT_TEST_CASES",
    "calculate_file_sha256",
    "validate_sha256_digest",
    "fingerprint_file",
    "load_tokenizer",
    "inspect_tokenizer_configuration",
    "verify_vocabulary",
    "verify_special_tokens",
    "verify_roundtrip",
    "verify_determinism",
    "analyze_tokenization",
    "calculate_tokenizer_state_sha256",
    "verify_tokenizer",
]


# References --> ChatGPT
