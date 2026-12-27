"""Non-destructive quality auditing of enriched procedural reasoning records."""

import hashlib
import json
import re
import unicodedata

from collections import Counter
from copy import deepcopy

from . import DATASET_NAME
from . import validation


MODULE_VERSION = "1.0.0"
SUPPORTED_SCHEMA_VERSION = "1.0.0"

CORE_FIELDS = (
    "category",
    "family",
    "difficulty",
    "template_id",
    "question",
    "reasoning",
    "answer",
    "parameters",
)

ENRICHMENT_FIELDS = (
    "record_id",
    "dataset_name",
    "schema_version",
    "fingerprints",
    "provenance",
    "verification",
)

TEXT_FIELDS = ("question", "reasoning", "answer")

FINGERPRINT_FIELDS = (
    "question_sha256",
    "normalized_question_sha256",
    "parameter_sha256",
    "record_sha256",
)

DECLARED_PASSED_FLAGS = (
    "schema_verified",
    "content_integrity_verified",
    "independent_answer_verified",
    "exact_duplicate_check_passed",
    "normalized_duplicate_check_passed",
    "parameter_duplicate_check_passed",
)

DECLARED_PENDING_FLAGS = (
    "reasoning_semantics_verified",
    "question_parameter_alignment_verified",
    "structural_near_duplicate_verified",
    "benchmark_contamination_verified",
    "token_length_verified",
)

VALIDATION_CHECKS = (
    "schema_valid",
    "content_valid",
    "answer_recomputed",
    "answer_matches",
    "validation_deterministic",
    "record_preserved",
)

CHECK_NAMES = (
    "json_serializable",
    "required_core_fields_present",
    "required_enrichment_fields_present",
    "schema_valid",
    "nonempty_text_fields",
    "embedded_special_tokens_absent",
    "content_valid",
    "dataset_identity_valid",
    "procedural_provenance_valid",
    "declared_verification_valid",
    "question_fingerprint_matches",
    "normalized_question_fingerprint_matches",
    "parameter_fingerprint_matches",
    "record_fingerprint_matches",
    "record_id_matches",
    "independent_answer_recomputed",
    "independent_answer_matches",
    "independent_validation_deterministic",
    "independent_validator_passed",
    "record_preserved",
)


# ============================================================
# 1. CANONICAL SERIALIZATION AND FINGERPRINTS
# ============================================================

def canonical_json(data):
    """Match the generator v1.0.0 canonical JSON representation."""
    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def calculate_sha256(data):
    """Hash the UTF-8 canonical JSON representation of structured data."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def normalize_question(question):
    """Match the generator's conservative normalization exactly."""
    question = unicodedata.normalize("NFKC", question).casefold()
    return re.sub(r"\s+", " ", question).strip()


def calculate_record_fingerprints(record):
    """Independently reproduce all four generator fingerprints.

    Enrichment is deliberately excluded from the core record digest.
    """
    question = record["question"]
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    return {
        "question_sha256": calculate_sha256(question),
        "normalized_question_sha256": calculate_sha256(
            normalize_question(question)
        ),
        "parameter_sha256": calculate_sha256({
            "category": record["category"],
            "family": record["family"],
            "parameters": record["parameters"],
        }),
        "record_sha256": calculate_sha256({
            field: record[field] for field in CORE_FIELDS
        }),
    }


def calculate_dataset_sha256(records):
    """Match the generator hash of ordered, enriched JSONL records."""
    digest = hashlib.sha256()

    for record in records:
        digest.update(canonical_json(record).encode("utf-8"))
        digest.update(b"\n")

    return digest.hexdigest()


def is_sha256(value):
    """Accept only the canonical lowercase representation."""
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-f]{64}", value
    ) is not None


def _try_record_sha256(record):
    try:
        return calculate_sha256(record)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _try_dataset_sha256(records):
    try:
        return calculate_dataset_sha256(records)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


# ============================================================
# 2. ENRICHMENT AND CONTENT POLICY
# ============================================================

def _valid_dataset_identity(record):
    return (
        record.get("dataset_name") == DATASET_NAME
        and record.get("schema_version") == SUPPORTED_SCHEMA_VERSION
    )


def _valid_provenance(record):
    """Check internal source declarations, not legal authorship or rights."""
    provenance = record.get("provenance")

    if not isinstance(provenance, dict):
        return False

    required_values = {
        "generation_method": "procedural",
        "source_type": "internally_generated",
        "source_name": DATASET_NAME,
        "generation_language": "en",
    }

    if any(provenance.get(key) != value
           for key, value in required_values.items()):
        return False

    for key in (
        "external_datasets_used",
        "external_teacher_models_used",
        "external_questions_copied",
        "external_source_license_applicable",
    ):
        if provenance.get(key) is not False:
            return False

    if (
        "external_source_license" not in provenance
        or provenance["external_source_license"] is not None
    ):
        return False

    if not isinstance(provenance.get("publication_status"), str):
        return False

    seed = provenance.get("generation_seed")
    if type(seed) is not int or seed < 0:
        return False

    # Record the historical versions without requiring current git versions.
    return all(
        isinstance(provenance.get(key), str)
        and bool(provenance[key].strip())
        for key in (
            "generator_module_version",
            "category_module_version",
            "validation_module_version",
        )
    )


def _valid_declared_verification(record):
    """Check the generator's declarations without trusting them as evidence."""
    declared = record.get("verification")

    return (
        isinstance(declared, dict)
        and all(declared.get(key) is True for key in DECLARED_PASSED_FLAGS)
        and all(type(declared.get(key)) is bool for key in DECLARED_PENDING_FLAGS)
    )


# ============================================================
# 3. SINGLE-RECORD AUDIT
# ============================================================

def audit_record(record):
    """Audit a raw enriched record without changing the caller's object."""
    checks = dict.fromkeys(CHECK_NAMES, False)
    errors = []
    validation_report = None
    expected_fingerprints = None

    original_digest = _try_record_sha256(record)
    checks["json_serializable"] = original_digest is not None

    if not checks["json_serializable"]:
        errors.append("Record cannot be serialized as canonical UTF-8 JSON.")

    if not isinstance(record, dict):
        errors.append("Record must be a dictionary.")

    else:
        checks["required_core_fields_present"] = all(
            key in record for key in CORE_FIELDS
        )
        checks["required_enrichment_fields_present"] = all(
            key in record for key in ENRICHMENT_FIELDS
        )

        checks["nonempty_text_fields"] = all(
            isinstance(record.get(field), str)
            and bool(record[field].strip())
            for field in TEXT_FIELDS
        )

        if checks["nonempty_text_fields"]:
            checks["embedded_special_tokens_absent"] = all(
                token not in record[field]
                for field in TEXT_FIELDS
                for token in validation.SPECIAL_TOKENS
            )

        checks["dataset_identity_valid"] = _valid_dataset_identity(record)
        checks["procedural_provenance_valid"] = _valid_provenance(record)
        checks["declared_verification_valid"] = _valid_declared_verification(
            record
        )

        if checks["required_core_fields_present"] and checks["json_serializable"]:
            try:
                expected_fingerprints = calculate_record_fingerprints(record)
                actual = record.get("fingerprints")

                if not isinstance(actual, dict):
                    actual = {}

                for field, check in (
                    ("question_sha256", "question_fingerprint_matches"),
                    ("normalized_question_sha256", "normalized_question_fingerprint_matches"),
                    ("parameter_sha256", "parameter_fingerprint_matches"),
                    ("record_sha256", "record_fingerprint_matches"),
                ):
                    checks[check] = (
                        is_sha256(actual.get(field))
                        and actual[field] == expected_fingerprints[field]
                    )

                checks["record_id_matches"] = (
                    is_sha256(record.get("record_id"))
                    and record["record_id"] == expected_fingerprints["record_sha256"]
                    and actual.get("record_sha256") == record["record_id"]
                )
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                errors.append(f"Fingerprint calculation failed: {type(exc).__name__}: {exc}")

        # Run the actual independent validator on an isolated copy.
        # A defective solver must never silently turn a record into an accept.
        if checks["json_serializable"]:
            try:
                isolated = deepcopy(record)
                validation_report = validation.validate_example(
                    isolated, strict=False
                )
                validator_checks = validation_report.get("checks", {})
                checks["schema_valid"] = validator_checks.get("schema_valid") is True
                checks["content_valid"] = validator_checks.get("content_valid") is True
                checks["independent_answer_recomputed"] = (
                    validator_checks.get("answer_recomputed") is True
                )
                checks["independent_answer_matches"] = (
                    validator_checks.get("answer_matches") is True
                )
                checks["independent_validation_deterministic"] = (
                    validator_checks.get("validation_deterministic") is True
                )
                checks["independent_validator_passed"] = (
                    validation_report.get("passed") is True
                    and all(validator_checks.get(key) is True for key in VALIDATION_CHECKS)
                    and _try_record_sha256(isolated) == original_digest
                )
            except Exception as exc:
                errors.append(f"Independent validation failed: {type(exc).__name__}: {exc}")

    checks["record_preserved"] = (
        original_digest is not None
        and _try_record_sha256(record) == original_digest
    )

    failed_checks = [name for name, passed in checks.items() if not passed]

    identifier = record.get("record_id") if isinstance(record, dict) else None
    if not isinstance(identifier, str):
        identifier = None

    return {
        "module_version": MODULE_VERSION,
        "validator_module_version": validation.MODULE_VERSION,
        "record_id": identifier,
        "source_record_sha256": original_digest,
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "failed_checks": failed_checks,
        "errors": errors,
        "expected_fingerprints": expected_fingerprints,
        "validation_report": validation_report,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "benchmark_contamination_verified": False,
        "passed": not failed_checks and not errors,
    }


# ============================================================
# 4. NON-DESTRUCTIVE DATASET CLEANING
# ============================================================

def clean_dataset(records, expected_dataset_sha256=None, strict=False):
    """Return (accepted_records, rejected_records, report).

    Accept a list or tuple of original enriched records. Accepted records and
    rejected envelopes contain independent copies, in original relative order.
    A supplied expected digest must match before any record is processed.

    strict=True raises after a failed audit. Use the default strict=False to
    retain all rejection details. Duplicate removal, text rewriting, benchmark
    comparison, token-length filtering and splitting are not performed here.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError("Records must be a list or tuple.")

    if type(strict) is not bool:
        raise TypeError("Strict must be a boolean.")

    if expected_dataset_sha256 is not None and not is_sha256(expected_dataset_sha256):
        raise ValueError("Expected dataset SHA-256 must be a lowercase digest.")

    before_digest = _try_dataset_sha256(records)

    if expected_dataset_sha256 is not None and before_digest != expected_dataset_sha256:
        raise ValueError(
            "Raw dataset fingerprint mismatch. Cleaning blocked; "
            "check the original Cell 13 artifact."
        )

    accepted_records = []
    rejected_records = []
    accepted_indices = []
    rejection_counts = Counter()
    accepted_category_counts = Counter()
    accepted_family_counts = Counter()
    accepted_difficulty_counts = Counter()
    accepted_template_counts = Counter()
    total_checks = 0
    passed_checks = 0
    validator_checks_total = 0
    validator_checks_passed = 0
    accepted_copies_preserved = True
    rejected_copies_preserved = True

    for index, record in enumerate(records):
        audit = audit_record(record)
        total_checks += audit["total_checks"]
        passed_checks += audit["passed_checks"]
        validation_report = audit["validation_report"]

        if validation_report is not None:
            validator_checks_total += validation_report["total_checks"]
            validator_checks_passed += validation_report["passed_checks"]

        copied = deepcopy(record)
        original_hash = audit["source_record_sha256"]
        copy_hash = _try_record_sha256(copied)
        copy_preserved = original_hash is not None and copy_hash == original_hash

        if audit["passed"]:
            if not copy_preserved:
                raise RuntimeError("Accepted record copy does not match its source.")

            accepted_records.append(copied)
            accepted_indices.append(index)
            accepted_copies_preserved &= copy_preserved

            accepted_category_counts[copied["category"]] += 1
            accepted_family_counts[copied["family"]] += 1
            accepted_difficulty_counts[copied["difficulty"]] += 1
            accepted_template_counts[copied["template_id"]] += 1

        else:
            # Store every rejection, not only a truncated sample.
            rejected_records.append({
                "source_index": index,
                "record": copied,
                "rejection_reasons": list(audit["failed_checks"]),
                "audit_report": audit,
            })
            rejection_counts.update(audit["failed_checks"])
            if audit["errors"] and not audit["failed_checks"]:
                rejection_counts["audit_error"] += 1
            rejected_copies_preserved &= copy_preserved

    after_digest = _try_dataset_sha256(records)
    accepted_digest = calculate_dataset_sha256(accepted_records)
    rejected_digest = _try_dataset_sha256(
        entry["record"] for entry in rejected_records
    )

    input_count = len(records)
    accepted_count = len(accepted_records)
    rejected_count = len(rejected_records)
    original_preserved = before_digest is not None and before_digest == after_digest
    accounted = (
        accepted_count + rejected_count == input_count
        and sorted(accepted_indices + [
            entry["source_index"] for entry in rejected_records
        ]) == list(range(input_count))
    )

    integrity_checks = {
        "nonempty_input": input_count > 0,
        "record_accounting_consistent": accounted,
        "original_dataset_preserved": original_preserved,
        "accepted_copies_preserved": accepted_copies_preserved,
        "rejected_copies_preserved": rejected_copies_preserved,
        "source_digest_verified_if_supplied": (
            expected_dataset_sha256 is None
            or before_digest == expected_dataset_sha256
        ),
        "all_records_accepted": input_count > 0 and rejected_count == 0,
        "all_record_checks_passed": total_checks > 0 and passed_checks == total_checks,
        "all_independent_validation_checks_passed": (
            validator_checks_total > 0
            and validator_checks_total == validator_checks_passed
            and rejected_count == 0
        ),
    }

    # A serializable original dataset is required for the preservation claim.
    # Bad non-JSON values are retained in rejection envelopes, but must not be
    # published as JSONL without further handling by the caller.
    report = {
        "module_version": MODULE_VERSION,
        "validator_module_version": validation.MODULE_VERSION,
        "dataset_name": DATASET_NAME,
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "input_records": input_count,
        "accepted_records": accepted_count,
        "rejected_records": rejected_count,
        "acceptance_rate": accepted_count / input_count if input_count else 0.0,
        "input_dataset_sha256_before": before_digest,
        "input_dataset_sha256_after": after_digest,
        "expected_input_dataset_sha256": expected_dataset_sha256,
        "expected_input_digest_supplied": expected_dataset_sha256 is not None,
        "expected_input_digest_matches": (
            None if expected_dataset_sha256 is None
            else before_digest == expected_dataset_sha256
        ),
        "accepted_dataset_sha256": accepted_digest,
        "rejected_source_records_sha256": rejected_digest,
        "accepted_source_indices": accepted_indices,
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "accepted_category_counts": dict(sorted(accepted_category_counts.items())),
        "accepted_family_counts": dict(sorted(accepted_family_counts.items())),
        "accepted_difficulty_counts": dict(sorted(accepted_difficulty_counts.items())),
        "accepted_template_counts": dict(sorted(accepted_template_counts.items())),
        "record_checks_total": total_checks,
        "record_checks_passed": passed_checks,
        "independent_validation_checks_total": validator_checks_total,
        "independent_validation_checks_passed": validator_checks_passed,
        "checks": integrity_checks,
        "total_checks": len(integrity_checks),
        "passed_checks": sum(integrity_checks.values()),
        "failed_checks": [key for key, value in integrity_checks.items() if not value],
        "original_dataset_preserved": original_preserved,
        "text_rewriting_performed": False,
        "deduplication_performed": False,
        "structural_near_duplicate_verified": False,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "benchmark_contamination_verified": False,
        "token_length_verified": False,
        "train_validation_split_created": False,
        "training_ready": False,
        "passed": all(integrity_checks.values()),
    }

    if strict and not report["passed"]:
        raise ValueError(
            f"Dataset cleaning audit failed: {rejected_count}/{input_count} "
            f"records rejected; failed checks: {report['failed_checks']}"
        )

    return accepted_records, rejected_records, report


# ============================================================
# 5. SELF-TESTS
# ============================================================

def run_self_tests(strict=True):
    """Exercise the actual generator's enriched-record interface."""
    # Local import keeps generator orchestration out of ordinary cleaning.
    from . import generator

    checks = {}

    candidate = generator.generate_candidate(
        category="mathematical_reasoning",
        family="arithmetic",
        difficulty="easy",
        template_variant=0,
        seed=42,
    )
    reference_fingerprints = generator.DuplicateTracker().fingerprint(candidate)
    original = generator.enrich_record(candidate, reference_fingerprints, 42)
    expected_digest = generator.calculate_dataset_sha256([original])

    checks["generator_fingerprints_match"] = (
        calculate_record_fingerprints(original) == reference_fingerprints
    )
    checks["generator_dataset_digest_matches"] = (
        calculate_dataset_sha256([original]) == expected_digest
    )

    accepted, rejected, report = clean_dataset(
        [original], expected_dataset_sha256=expected_digest
    )
    checks["valid_record_accepted"] = report["passed"] and len(accepted) == 1 and not rejected
    checks["accepted_record_unchanged"] = accepted == [original]
    checks["copy_is_independent"] = (
        accepted[0] is not original
        and accepted[0]["parameters"] is not original["parameters"]
    ) if accepted else False

    mutations = (
        ("wrong_answer", "answer", "Invalid answer", "independent_answer_matches"),
        ("changed_question", "question", original["question"] + "?", "question_fingerprint_matches"),
        ("empty_reasoning", "reasoning", "", "nonempty_text_fields"),
        ("embedded_special_token", "question", original["question"] + " [EOS]", "embedded_special_tokens_absent"),
        ("wrong_record_id", "record_id", "0" * 64, "record_id_matches"),
        ("wrong_schema", "schema_version", "999.0.0", "dataset_identity_valid"),
    )

    invalid_records = []

    for name, field, value, expected_failure in mutations:
        mutant = deepcopy(original)
        mutant[field] = value
        invalid_records.append(mutant)
        result = audit_record(mutant)
        checks[name + "_rejected"] = (
            not result["passed"] and expected_failure in result["failed_checks"]
        )

    missing = deepcopy(original)
    del missing["parameters"]
    invalid_records.append(missing)
    checks["missing_required_field_rejected"] = (
        "required_core_fields_present" in audit_record(missing)["failed_checks"]
    )

    changed_source = deepcopy(original)
    changed_source["provenance"]["external_datasets_used"] = True
    invalid_records.append(changed_source)
    checks["external_provenance_rejected"] = (
        "procedural_provenance_valid" in audit_record(changed_source)["failed_checks"]
    )

    changed_fingerprint = deepcopy(original)
    changed_fingerprint["fingerprints"]["parameter_sha256"] = "0" * 64
    invalid_records.append(changed_fingerprint)
    checks["changed_parameter_fingerprint_rejected"] = (
        "parameter_fingerprint_matches" in audit_record(changed_fingerprint)["failed_checks"]
    )

    checks["non_dictionary_rejected"] = not audit_record(None)["passed"]

    mixed = [original, *invalid_records]
    baseline = calculate_dataset_sha256(mixed)
    accepted, rejected, report = clean_dataset(mixed)
    checks["all_rejections_retained"] = (
        len(accepted) == 1
        and len(rejected) == len(invalid_records)
        and [item["record"] for item in rejected] == invalid_records
        and [item["source_index"] for item in rejected] == list(range(1, len(mixed)))
    )
    checks["mixed_audit_fails"] = not report["passed"]
    checks["original_dataset_preserved"] = (
        report["original_dataset_preserved"]
        and calculate_dataset_sha256(mixed) == baseline
    )
    checks["deterministic_cleaning"] = clean_dataset(mixed) == (accepted, rejected, report)

    try:
        clean_dataset(mixed, expected_dataset_sha256="0" * 64)
    except ValueError:
        checks["incorrect_source_digest_blocked"] = True
    else:
        checks["incorrect_source_digest_blocked"] = False

    checks["empty_dataset_rejected"] = not clean_dataset([])[2]["passed"]

    try:
        clean_dataset(mixed, strict=True)
    except ValueError:
        checks["strict_rejection_raises"] = True
    else:
        checks["strict_rejection_raises"] = False

    # Cleaning must not silently implement deduplication.
    accepted, rejected, report = clean_dataset([original, deepcopy(original)])
    checks["duplicates_left_for_deduplication"] = (
        len(accepted) == 2 and not rejected and not report["deduplication_performed"]
    )

    result = {
        "module_version": MODULE_VERSION,
        "checks": checks,
        "total_tests": len(checks),
        "passed_tests": sum(checks.values()),
        "failed_tests": len(checks) - sum(checks.values()),
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "passed": all(checks.values()),
    }

    if strict and not result["passed"]:
        raise RuntimeError(f"Cleaning self-tests failed: {result['failed_checks']}")

    return result


def get_module_metadata():
    """Describe the scope and limits of non-destructive cleaning."""
    return {
        "module_version": MODULE_VERSION,
        "supported_schema_version": SUPPORTED_SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "validator_module_version": validation.MODULE_VERSION,
        "record_checks": list(CHECK_NAMES),
        "supports_independent_answer_revalidation": True,
        "supports_generator_fingerprint_verification": True,
        "supports_expected_dataset_digest": True,
        "preserves_original_records": True,
        "retains_all_rejections": True,
        "performs_text_rewriting": False,
        "performs_deduplication": False,
        "supports_semantic_reasoning_validation": False,
        "supports_question_parameter_alignment_validation": False,
        "supports_benchmark_contamination_checks": False,
        "supports_token_length_validation": False,
        "supports_dataset_splitting": False,
    }


# References --> ChatGPT
