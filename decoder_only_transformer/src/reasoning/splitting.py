"""Deterministic group-aware reasoning dataset splitting."""

from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import random


MODULE_VERSION = "1.0.0"

DEFAULT_SEED = 42
DEFAULT_VALIDATION_RATIO = 0.05

REASONING_CATEGORIES = (
    "mathematical_reasoning",
    "logical_reasoning",
    "commonsense_reasoning",
    "multi_step_reasoning",
)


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


def calculate_object_sha256(data):
    """Calculate a canonical object fingerprint."""

    return hashlib.sha256(
        canonical_json(data).encode("utf-8")
    ).hexdigest()


def derive_seed(seed, *components):
    """Derive a deterministic independent random seed."""

    digest = calculate_object_sha256(
        [seed, *components]
    )

    return int(digest[:16], 16)


# ============================================================
# 2. SOURCE DATASET VALIDATION
# ============================================================

def validate_source_dataset(
    records,
    structural_groups,
    expected_dataset_sha256=None,
):
    """Validate records and structural group membership."""

    if not isinstance(records, list):
        raise TypeError("Records must be a list.")

    if len(records) < 2:
        raise ValueError(
            "At least two records are required."
        )

    if not isinstance(structural_groups, dict):
        raise TypeError(
            "Structural groups must be a dictionary."
        )

    if not structural_groups:
        raise ValueError(
            "Structural groups must not be empty."
        )

    record_ids = []

    required_fields = (
        "record_id",
        "category",
        "family",
        "difficulty",
        "template_id",
        "input_ids",
        "labels",
        "attention_mask",
        "sequence_length",
        "prompt_length",
        "response_length",
        "supervised_token_count",
    )

    for record in records:

        if not isinstance(record, dict):
            raise TypeError(
                "Each record must be a dictionary."
            )

        for field in required_fields:

            if field not in record:
                raise ValueError(
                    f"Missing required field: {field}"
                )

        record_id = record["record_id"]

        if not isinstance(record_id, str):
            raise TypeError(
                "Record IDs must be strings."
            )

        if not record_id.strip():
            raise ValueError(
                "Record IDs must not be empty."
            )

        if record["category"] not in REASONING_CATEGORIES:
            raise ValueError(
                f"Unknown category: {record['category']}"
            )

        record_ids.append(record_id)

    grouped_record_ids = []

    for group_id, member_ids in structural_groups.items():

        if not isinstance(group_id, str):
            raise TypeError(
                "Structural group IDs must be strings."
            )

        if not group_id.strip():
            raise ValueError(
                "Structural group IDs must not be empty."
            )

        if not isinstance(member_ids, (list, tuple)):
            raise TypeError(
                "Group members must be a list or tuple."
            )

        if not member_ids:
            raise ValueError(
                f"Empty structural group: {group_id}"
            )

        grouped_record_ids.extend(member_ids)

    source_sha256 = calculate_dataset_sha256(
        records
    )

    checks = {
        "source_records_unique": (
            len(set(record_ids))
            == len(record_ids)
        ),
        "group_members_unique": (
            len(set(grouped_record_ids))
            == len(grouped_record_ids)
        ),
        "group_record_count_correct": (
            len(grouped_record_ids)
            == len(record_ids)
        ),
        "group_membership_complete": (
            set(grouped_record_ids)
            == set(record_ids)
        ),
        "source_digest_verified_if_supplied": (
            expected_dataset_sha256 is None
            or source_sha256
            == expected_dataset_sha256
        ),
        "multiple_groups_available": (
            len(structural_groups) >= 2
        ),
    }

    report = {
        "source_records": len(records),
        "structural_groups": len(structural_groups),
        "source_dataset_sha256": source_sha256,
        "structural_groups_sha256": (
            calculate_object_sha256(
                structural_groups
            )
        ),
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    if not report["passed"]:

        failed_checks = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        raise ValueError(
            f"Source dataset validation failed: "
            f"{failed_checks}"
        )

    return report


# ============================================================
# 3. STRATIFIED TARGET ALLOCATION
# ============================================================

def allocate_validation_targets(
    category_counts,
    validation_ratio=DEFAULT_VALIDATION_RATIO,
):
    """Allocate validation quotas using largest remainders."""

    ratio = Fraction(str(validation_ratio))

    if not 0 < ratio < 1:
        raise ValueError(
            "Validation ratio must be between zero and one."
        )

    if not category_counts:
        raise ValueError(
            "Category counts must not be empty."
        )

    for category, count in category_counts.items():

        if type(count) is not int or count < 1:
            raise ValueError(
                f"Invalid category count: {category}"
            )

    total_records = sum(
        category_counts.values()
    )

    target_validation_records = int(
        total_records * ratio
    )

    if not 0 < target_validation_records < total_records:
        raise ValueError(
            "Requested ratio produces an empty split."
        )

    exact_targets = {
        category: count * ratio
        for category, count in category_counts.items()
    }

    validation_targets = {
        category: int(value)
        for category, value in exact_targets.items()
    }

    remaining_records = (
        target_validation_records
        - sum(validation_targets.values())
    )

    ranked_categories = sorted(
        category_counts,
        key=lambda category: (
            -(
                exact_targets[category]
                - validation_targets[category]
            ),
            category,
        ),
    )

    for category in ranked_categories[
        :remaining_records
    ]:
        validation_targets[category] += 1

    train_targets = {
        category: (
            category_counts[category]
            - validation_targets[category]
        )
        for category in category_counts
    }

    assert sum(validation_targets.values()) == (
        target_validation_records
    )

    return {
        "total_records": total_records,
        "target_train_records": (
            total_records - target_validation_records
        ),
        "target_validation_records": (
            target_validation_records
        ),
        "train_category_targets": train_targets,
        "validation_category_targets": (
            validation_targets
        ),
        "validation_ratio": float(ratio),
        "allocation_method": "largest_remainder",
        "tie_breaking": "category_name",
    }


# ============================================================
# 4. STRUCTURAL GROUP INVENTORY
# ============================================================

def build_group_inventory(
    records,
    structural_groups,
):
    """Build deterministic group metadata."""

    record_lookup = {
        record["record_id"]: record
        for record in records
    }

    inventory = []

    for group_id in sorted(structural_groups):

        member_ids = sorted(
            structural_groups[group_id]
        )

        category_counts = Counter(
            record_lookup[record_id]["category"]
            for record_id in member_ids
        )

        difficulty_counts = Counter(
            record_lookup[record_id]["difficulty"]
            for record_id in member_ids
        )

        family_counts = Counter(
            record_lookup[record_id]["family"]
            for record_id in member_ids
        )

        inventory.append({
            "group_id": group_id,
            "record_ids": member_ids,
            "size": len(member_ids),
            "category_counts": dict(
                category_counts
            ),
            "difficulty_counts": dict(
                difficulty_counts
            ),
            "family_counts": dict(
                family_counts
            ),
        })

    return inventory


# ============================================================
# 5. EXACT GROUP SUBSET SELECTION
# ============================================================

def select_exact_group_subset(
    groups,
    target_records,
    seed=DEFAULT_SEED,
):
    """Select complete groups with an exact record total."""

    if target_records < 0:
        raise ValueError(
            "Target records must be nonnegative."
        )

    if target_records == 0:
        return []

    ordered_groups = sorted(
        groups,
        key=lambda group: group["group_id"],
    )

    rng = random.Random(seed)

    rng.shuffle(ordered_groups)

    reachable = 1

    bitmask = (
        (1 << (target_records + 1)) - 1
    )

    predecessors = {}

    for group in ordered_groups:

        size = group["size"]

        if size <= 0:
            raise ValueError(
                "Group size must be positive."
            )

        if size > target_records:
            continue

        shifted = (
            reachable << size
        ) & bitmask

        new_states = shifted & ~reachable

        pending_states = new_states

        while pending_states:

            lowest_bit = (
                pending_states
                & -pending_states
            )

            total = (
                lowest_bit.bit_length() - 1
            )

            predecessors[total] = (
                total - size,
                group["group_id"],
            )

            pending_states ^= lowest_bit

        reachable |= shifted

        if reachable & (1 << target_records):
            break

    if not reachable & (1 << target_records):
        return None

    selected_group_ids = []

    current_total = target_records

    while current_total:

        previous_total, group_id = (
            predecessors[current_total]
        )

        selected_group_ids.append(group_id)

        current_total = previous_total

    assert len(set(selected_group_ids)) == (
        len(selected_group_ids)
    )

    return sorted(selected_group_ids)


# ============================================================
# 6. GROUP-AWARE STRATIFIED SELECTION
# ============================================================

def select_validation_groups(
    group_inventory,
    validation_category_targets,
    seed=DEFAULT_SEED,
):
    """Select complete validation groups by category."""

    category_groups = defaultdict(list)

    mixed_category_groups = []

    for group in group_inventory:

        categories = list(
            group["category_counts"]
        )

        if len(categories) == 1:

            category_groups[
                categories[0]
            ].append(group)

        else:

            mixed_category_groups.append(
                group
            )

    selected_group_ids = []

    category_selection_reports = {}

    for category in sorted(
        validation_category_targets
    ):

        target_records = (
            validation_category_targets[category]
        )

        available_groups = (
            category_groups[category]
        )

        category_seed = derive_seed(
            seed,
            "validation_selection",
            category,
        )

        selected = select_exact_group_subset(
            groups=available_groups,
            target_records=target_records,
            seed=category_seed,
        )

        if selected is None:

            raise RuntimeError(
                "Exact category quota could not be "
                "satisfied without splitting structural "
                f"groups: {category}, "
                f"target={target_records}"
            )

        selected_group_ids.extend(selected)

        selected_ids = set(selected)

        selected_records = sum(
            group["size"]
            for group in available_groups
            if group["group_id"] in selected_ids
        )

        category_selection_reports[category] = {
            "target_records": target_records,
            "selected_records": selected_records,
            "available_groups": len(
                available_groups
            ),
            "selected_groups": len(selected),
            "exact_target_satisfied": (
                selected_records == target_records
            ),
        }

    return {
        "validation_group_ids": sorted(
            selected_group_ids
        ),
        "category_selection_reports": (
            category_selection_reports
        ),
        "mixed_category_group_count": len(
            mixed_category_groups
        ),
        "mixed_category_group_policy": (
            "retain_in_training"
        ),
        "selection_method": (
            "seeded_exact_subset_sum_by_category"
        ),
    }


# ============================================================
# 7. SPLIT STATISTICS
# ============================================================

def calculate_split_statistics(records):
    """Calculate sample and token distribution statistics."""

    category_counts = Counter()
    difficulty_counts = Counter()
    family_counts = Counter()
    template_counts = Counter()

    sequence_lengths = []

    active_tokens = 0
    supervised_tokens = 0

    for record in records:

        category_counts[
            record["category"]
        ] += 1

        difficulty_counts[
            record["difficulty"]
        ] += 1

        family_counts[
            record["family"]
        ] += 1

        template_counts[
            record["template_id"]
        ] += 1

        sequence_lengths.append(
            record["sequence_length"]
        )

        active_tokens += (
            record["sequence_length"]
        )

        supervised_tokens += (
            record["supervised_token_count"]
        )

    return {
        "records": len(records),
        "category_counts": dict(
            category_counts
        ),
        "difficulty_counts": dict(
            difficulty_counts
        ),
        "family_counts": dict(
            family_counts
        ),
        "template_counts": dict(
            template_counts
        ),
        "active_tokens": active_tokens,
        "supervised_tokens": supervised_tokens,
        "ignored_active_tokens": (
            active_tokens - supervised_tokens
        ),
        "supervision_ratio": (
            supervised_tokens / active_tokens
            if active_tokens
            else 0.0
        ),
        "minimum_sequence_length": (
            min(sequence_lengths)
            if sequence_lengths
            else None
        ),
        "maximum_sequence_length": (
            max(sequence_lengths)
            if sequence_lengths
            else None
        ),
        "mean_sequence_length": (
            active_tokens / len(records)
            if records
            else None
        ),
    }


# ============================================================
# 8. GROUP-AWARE DATASET SPLITTING
# ============================================================

def split_dataset(
    records,
    structural_groups,
    validation_ratio=DEFAULT_VALIDATION_RATIO,
    seed=DEFAULT_SEED,
    expected_dataset_sha256=None,
):
    """Create deterministic, non-overlapping dataset splits."""

    source_report = validate_source_dataset(
        records=records,
        structural_groups=structural_groups,
        expected_dataset_sha256=(
            expected_dataset_sha256
        ),
    )

    source_sha256_before = (
        source_report["source_dataset_sha256"]
    )

    groups_sha256_before = (
        source_report["structural_groups_sha256"]
    )

    category_counts = Counter(
        record["category"]
        for record in records
    )

    allocation_report = (
        allocate_validation_targets(
            category_counts=category_counts,
            validation_ratio=validation_ratio,
        )
    )

    group_inventory = build_group_inventory(
        records,
        structural_groups,
    )

    selection_report = (
        select_validation_groups(
            group_inventory=group_inventory,
            validation_category_targets=(
                allocation_report[
                    "validation_category_targets"
                ]
            ),
            seed=seed,
        )
    )

    validation_group_ids = set(
        selection_report[
            "validation_group_ids"
        ]
    )

    train_group_ids = (
        set(structural_groups)
        - validation_group_ids
    )

    validation_record_ids = {
        record_id
        for group_id in validation_group_ids
        for record_id in structural_groups[group_id]
    }

    train_records = []
    validation_records = []

    train_source_indices = []
    validation_source_indices = []

    for source_index, record in enumerate(records):

        if record["record_id"] in validation_record_ids:

            validation_records.append(
                deepcopy(record)
            )

            validation_source_indices.append(
                source_index
            )

        else:

            train_records.append(
                deepcopy(record)
            )

            train_source_indices.append(
                source_index
            )

    train_ids = {
        record["record_id"]
        for record in train_records
    }

    validation_ids = {
        record["record_id"]
        for record in validation_records
    }

    source_ids = {
        record["record_id"]
        for record in records
    }

    train_statistics = (
        calculate_split_statistics(
            train_records
        )
    )

    validation_statistics = (
        calculate_split_statistics(
            validation_records
        )
    )

    source_statistics = (
        calculate_split_statistics(records)
    )

    train_category_targets = (
        allocation_report[
            "train_category_targets"
        ]
    )

    validation_category_targets = (
        allocation_report[
            "validation_category_targets"
        ]
    )

    train_category_counts = Counter(
        record["category"]
        for record in train_records
    )

    validation_category_counts = Counter(
        record["category"]
        for record in validation_records
    )

    source_sha256_after = (
        calculate_dataset_sha256(records)
    )

    groups_sha256_after = (
        calculate_object_sha256(
            structural_groups
        )
    )

    checks = {
        "source_dataset_verified": (
            source_report["passed"]
        ),
        "source_dataset_preserved": (
            source_sha256_before
            == source_sha256_after
        ),
        "structural_groups_preserved": (
            groups_sha256_before
            == groups_sha256_after
        ),
        "train_split_nonempty": (
            len(train_records) > 0
        ),
        "validation_split_nonempty": (
            len(validation_records) > 0
        ),
        "record_accounting_correct": (
            len(train_records)
            + len(validation_records)
            == len(records)
        ),
        "record_ids_disjoint": (
            not train_ids.intersection(
                validation_ids
            )
        ),
        "record_membership_complete": (
            train_ids | validation_ids
            == source_ids
        ),
        "structural_groups_disjoint": (
            not train_group_ids.intersection(
                validation_group_ids
            )
        ),
        "structural_group_membership_complete": (
            train_group_ids | validation_group_ids
            == set(structural_groups)
        ),
        "train_groups_preserved": all(
            set(structural_groups[group_id])
            <= train_ids
            for group_id in train_group_ids
        ),
        "validation_groups_preserved": all(
            set(structural_groups[group_id])
            <= validation_ids
            for group_id in validation_group_ids
        ),
        "train_target_satisfied": (
            len(train_records)
            == allocation_report[
                "target_train_records"
            ]
        ),
        "validation_target_satisfied": (
            len(validation_records)
            == allocation_report[
                "target_validation_records"
            ]
        ),
        "train_category_targets_satisfied": all(
            train_category_counts.get(category, 0)
            == target
            for category, target
            in train_category_targets.items()
        ),
        "validation_category_targets_satisfied": all(
            validation_category_counts.get(category, 0)
            == target
            for category, target
            in validation_category_targets.items()
        ),
        "train_records_preserved": all(
            record == records[source_index]
            for record, source_index in zip(
                train_records,
                train_source_indices,
            )
        ),
        "validation_records_preserved": all(
            record == records[source_index]
            for record, source_index in zip(
                validation_records,
                validation_source_indices,
            )
        ),
        "source_index_partition_complete": (
            sorted(
                train_source_indices
                + validation_source_indices
            )
            == list(range(len(records)))
        ),
        "active_token_accounting_correct": (
            train_statistics["active_tokens"]
            + validation_statistics["active_tokens"]
            == source_statistics["active_tokens"]
        ),
        "supervised_token_accounting_correct": (
            train_statistics["supervised_tokens"]
            + validation_statistics[
                "supervised_tokens"
            ]
            == source_statistics[
                "supervised_tokens"
            ]
        ),
        "train_record_ids_unique": (
            len(train_ids) == len(train_records)
        ),
        "validation_record_ids_unique": (
            len(validation_ids)
            == len(validation_records)
        ),
    }

    report = {
        "module_version": MODULE_VERSION,
        "seed": seed,
        "source_dataset_sha256": (
            source_sha256_before
        ),
        "structural_groups_sha256": (
            groups_sha256_before
        ),
        "train_dataset_sha256": (
            calculate_dataset_sha256(
                train_records
            )
        ),
        "validation_dataset_sha256": (
            calculate_dataset_sha256(
                validation_records
            )
        ),
        "source_records": len(records),
        "train_records": len(train_records),
        "validation_records": len(
            validation_records
        ),
        "train_source_indices": (
            train_source_indices
        ),
        "validation_source_indices": (
            validation_source_indices
        ),
        "train_group_ids": sorted(
            train_group_ids
        ),
        "validation_group_ids": sorted(
            validation_group_ids
        ),
        "train_group_count": len(
            train_group_ids
        ),
        "validation_group_count": len(
            validation_group_ids
        ),
        "group_overlap_count": len(
            train_group_ids.intersection(
                validation_group_ids
            )
        ),
        "record_overlap_count": len(
            train_ids.intersection(
                validation_ids
            )
        ),
        "source_statistics": (
            source_statistics
        ),
        "train_statistics": (
            train_statistics
        ),
        "validation_statistics": (
            validation_statistics
        ),
        "source_validation_report": (
            source_report
        ),
        "allocation_report": (
            allocation_report
        ),
        "selection_report": (
            selection_report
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
        "train_validation_split_created": (
            all(checks.values())
        ),
        "structural_group_overlap_verified": (
            checks["structural_groups_disjoint"]
        ),
        "structural_near_duplicate_verified": False,
        "semantic_independence_verified": False,
        "benchmark_contamination_verified": False,
        "training_ready": False,
    }

    if not report["passed"]:

        raise RuntimeError(
            f"Dataset splitting failed: "
            f"{report['failed_checks']}"
        )

    return (
        train_records,
        validation_records,
        report,
    )


# ============================================================
# 9. REPRODUCIBILITY VERIFICATION
# ============================================================

def verify_split_reproducibility(
    records,
    structural_groups,
    validation_ratio=DEFAULT_VALIDATION_RATIO,
    seed=DEFAULT_SEED,
    expected_dataset_sha256=None,
    strict=True,
):
    """Repeat splitting and verify deterministic outputs."""

    first_train, first_validation, first_report = (
        split_dataset(
            records=records,
            structural_groups=structural_groups,
            validation_ratio=validation_ratio,
            seed=seed,
            expected_dataset_sha256=(
                expected_dataset_sha256
            ),
        )
    )

    second_train, second_validation, second_report = (
        split_dataset(
            records=records,
            structural_groups=structural_groups,
            validation_ratio=validation_ratio,
            seed=seed,
            expected_dataset_sha256=(
                expected_dataset_sha256
            ),
        )
    )

    checks = {
        "train_records_reproducible": (
            first_train == second_train
        ),
        "validation_records_reproducible": (
            first_validation == second_validation
        ),
        "train_fingerprint_reproducible": (
            first_report["train_dataset_sha256"]
            == second_report["train_dataset_sha256"]
        ),
        "validation_fingerprint_reproducible": (
            first_report["validation_dataset_sha256"]
            == second_report[
                "validation_dataset_sha256"
            ]
        ),
        "train_group_assignment_reproducible": (
            first_report["train_group_ids"]
            == second_report["train_group_ids"]
        ),
        "validation_group_assignment_reproducible": (
            first_report["validation_group_ids"]
            == second_report["validation_group_ids"]
        ),
        "source_indices_reproducible": (
            first_report["train_source_indices"]
            == second_report["train_source_indices"]
            and first_report[
                "validation_source_indices"
            ]
            == second_report[
                "validation_source_indices"
            ]
        ),
        "complete_report_reproducible": (
            first_report == second_report
        ),
    }

    report = {
        "seed": seed,
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "passed": all(checks.values()),
    }

    if strict and not report["passed"]:

        raise RuntimeError(
            "Split reproducibility verification failed."
        )

    return report


# ============================================================
# 10. SELF-TEST FIXTURE
# ============================================================

def build_self_test_dataset():
    """Create a synthetic splitting test fixture."""

    records = []
    structural_groups = {}

    category_sizes = {
        "mathematical_reasoning": 40,
        "logical_reasoning": 25,
        "commonsense_reasoning": 20,
        "multi_step_reasoning": 15,
    }

    for category, count in category_sizes.items():

        for index in range(count):

            record_id = (
                f"{category}_{index:04d}"
            )

            group_id = (
                f"{category}_group_{index // 2:04d}"
            )

            records.append({
                "record_id": record_id,
                "category": category,
                "family": f"{category}_test_family",
                "difficulty": "easy",
                "template_id": "self_test_template",
                "input_ids": [1, 10, 11, 12, 2],
                "labels": [-100, -100, 11, 12, 2],
                "attention_mask": [1, 1, 1, 1, 1],
                "sequence_length": 5,
                "prompt_length": 2,
                "response_length": 3,
                "supervised_token_count": 3,
            })

            structural_groups.setdefault(
                group_id,
                [],
            ).append(record_id)

    return records, structural_groups


# ============================================================
# 11. MODULE SELF-TESTS
# ============================================================

def run_self_tests(strict=True):
    """Run deterministic group-aware splitting tests."""

    records, structural_groups = (
        build_self_test_dataset()
    )

    original_records = deepcopy(records)

    original_groups = deepcopy(
        structural_groups
    )

    source_digest = calculate_dataset_sha256(
        records
    )

    train_records, validation_records, split_report = (
        split_dataset(
            records=records,
            structural_groups=structural_groups,
            validation_ratio=0.20,
            seed=42,
            expected_dataset_sha256=source_digest,
        )
    )

    reproducibility_report = (
        verify_split_reproducibility(
            records=records,
            structural_groups=structural_groups,
            validation_ratio=0.20,
            seed=42,
            expected_dataset_sha256=source_digest,
        )
    )

    invalid_digest_rejected = False

    try:

        split_dataset(
            records,
            structural_groups,
            validation_ratio=0.20,
            expected_dataset_sha256="0" * 64,
        )

    except ValueError:

        invalid_digest_rejected = True

    invalid_groups = deepcopy(
        structural_groups
    )

    first_group = next(
        iter(invalid_groups)
    )

    invalid_groups[first_group].append(
        invalid_groups[first_group][0]
    )

    duplicate_membership_rejected = False

    try:

        validate_source_dataset(
            records,
            invalid_groups,
        )

    except ValueError:

        duplicate_membership_rejected = True

    incomplete_groups = deepcopy(
        structural_groups
    )

    incomplete_groups.pop(
        next(iter(incomplete_groups))
    )

    incomplete_membership_rejected = False

    try:

        validate_source_dataset(
            records,
            incomplete_groups,
        )

    except ValueError:

        incomplete_membership_rejected = True

    invalid_ratio_rejected = False

    try:

        allocate_validation_targets(
            {"mathematical_reasoning": 100},
            validation_ratio=1.0,
        )

    except ValueError:

        invalid_ratio_rejected = True

    impossible_subset = (
        select_exact_group_subset(
            [
                {"group_id": "a", "size": 2},
                {"group_id": "b", "size": 4},
            ],
            target_records=3,
        )
    )

    exact_subset = (
        select_exact_group_subset(
            [
                {"group_id": "a", "size": 2},
                {"group_id": "b", "size": 3},
                {"group_id": "c", "size": 4},
            ],
            target_records=5,
        )
    )

    mixed_category_inventory = [
        {
            "group_id": "mixed",
            "size": 2,
            "category_counts": {
                "mathematical_reasoning": 1,
                "logical_reasoning": 1,
            },
        },
        {
            "group_id": "pure_math",
            "size": 1,
            "category_counts": {
                "mathematical_reasoning": 1,
            },
        },
    ]

    mixed_selection_report = (
        select_validation_groups(
            mixed_category_inventory,
            {
                "mathematical_reasoning": 1,
                "logical_reasoning": 0,
            },
            seed=42,
        )
    )

    allocation_report = (
        allocate_validation_targets(
            {
                "mathematical_reasoning": 400,
                "logical_reasoning": 250,
                "commonsense_reasoning": 200,
                "multi_step_reasoning": 150,
            },
            validation_ratio=0.05,
        )
    )

    independent_copy_verified = (
        train_records[0]
        is not records[
            split_report[
                "train_source_indices"
            ][0]
        ]
    )

    checks = {
        "dataset_split_valid": (
            split_report["passed"]
        ),
        "train_count_correct": (
            len(train_records) == 80
        ),
        "validation_count_correct": (
            len(validation_records) == 20
        ),
        "record_overlap_absent": (
            split_report["record_overlap_count"]
            == 0
        ),
        "structural_group_overlap_absent": (
            split_report["group_overlap_count"]
            == 0
        ),
        "original_records_preserved": (
            records == original_records
        ),
        "original_groups_preserved": (
            structural_groups == original_groups
        ),
        "independent_record_copies": (
            independent_copy_verified
        ),
        "split_reproducibility_verified": (
            reproducibility_report["passed"]
        ),
        "invalid_digest_rejected": (
            invalid_digest_rejected
        ),
        "duplicate_membership_rejected": (
            duplicate_membership_rejected
        ),
        "incomplete_membership_rejected": (
            incomplete_membership_rejected
        ),
        "invalid_ratio_rejected": (
            invalid_ratio_rejected
        ),
        "impossible_subset_detected": (
            impossible_subset is None
        ),
        "exact_subset_selection_correct": (
            exact_subset == ["a", "b"]
        ),
        "mixed_category_group_preserved": (
            mixed_selection_report[
                "validation_group_ids"
            ] == ["pure_math"]
        ),
        "test_mode_train_target_correct": (
            allocation_report[
                "target_train_records"
            ] == 950
        ),
        "test_mode_validation_target_correct": (
            allocation_report[
                "target_validation_records"
            ] == 50
        ),
        "token_accounting_verified": (
            split_report["checks"][
                "active_token_accounting_correct"
            ]
            and split_report["checks"][
                "supervised_token_accounting_correct"
            ]
        ),
        "training_readiness_not_claimed": (
            split_report["training_ready"]
            is False
        ),
        "contamination_not_falsely_verified": (
            split_report[
                "benchmark_contamination_verified"
            ] is False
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
            f"Splitting self-tests failed: "
            f"{report['failed_tests']}"
        )

    return report


# ============================================================
# 12. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return dataset splitting configuration."""

    return {
        "module_version": MODULE_VERSION,
        "default_seed": DEFAULT_SEED,
        "default_validation_ratio": (
            DEFAULT_VALIDATION_RATIO
        ),
        "category_stratification": True,
        "structural_group_aware": True,
        "exact_category_targets_required": True,
        "selection_method": (
            "seeded_exact_subset_sum_by_category"
        ),
        "mixed_category_group_policy": (
            "retain_in_training"
        ),
        "original_records_preserved": True,
        "record_overlap_allowed": False,
        "structural_group_overlap_allowed": False,
        "semantic_independence_verified": False,
        "benchmark_contamination_verified": False,
    }


# References --> ChatGPT