
"""Central orchestration for procedural reasoning dataset generation."""

import hashlib
import json
import re
import time
import unicodedata

from collections import Counter
from copy import deepcopy
from random import Random

from . import (
    DATASET_NAME,
    DATASET_PROVENANCE,
    REASONING_CATEGORIES,
    DIFFICULTY_LEVELS,
)

from . import mathematical
from . import logical
from . import commonsense
from . import multi_step
from . import validation


MODULE_VERSION = "1.0.0"

DATASET_SCHEMA_VERSION = "1.0.0"

DEFAULT_SEED = 42

DEFAULT_MAX_ATTEMPTS_PER_SLOT = 100

DEFAULT_MAX_FAILURE_EXAMPLES = 100

DEFAULT_CATEGORY_RATIOS = {
    "mathematical_reasoning": 0.40,
    "logical_reasoning": 0.25,
    "commonsense_reasoning": 0.20,
    "multi_step_reasoning": 0.15,
}

DEFAULT_DIFFICULTY_RATIOS = {
    "easy": 0.30,
    "medium": 0.40,
    "hard": 0.30,
}

GENERATOR_MODULES = {
    "mathematical_reasoning": mathematical,
    "logical_reasoning": logical,
    "commonsense_reasoning": commonsense,
    "multi_step_reasoning": multi_step,
}


# ============================================================
# 1. COMMON UTILITIES
# ============================================================

def require(condition, message):
    """Raise an explicit generation error."""

    if not condition:
        raise ValueError(message)


def canonical_json(data):
    """Serialize data using deterministic JSON formatting."""

    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def calculate_sha256(data):
    """Calculate the SHA-256 digest of structured data."""

    serialized = canonical_json(data)

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def derive_seed(base_seed, *components):
    """Derive an independent deterministic random seed."""

    payload = [
        base_seed,
        *components,
    ]

    digest = calculate_sha256(payload)

    return int(digest[:16], 16)


def normalize_text(text):
    """Normalize text for conservative duplicate detection."""

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = text.casefold()

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def calculate_question_sha256(question):
    """Fingerprint an exact question."""

    return calculate_sha256(question)


def calculate_normalized_question_sha256(question):
    """Fingerprint a normalized question."""

    return calculate_sha256(
        normalize_text(question)
    )


def calculate_record_sha256(record):
    """Fingerprint the original generated record."""

    payload = {
        "category": record["category"],
        "family": record["family"],
        "difficulty": record["difficulty"],
        "template_id": record["template_id"],
        "question": record["question"],
        "reasoning": record["reasoning"],
        "answer": record["answer"],
        "parameters": record["parameters"],
    }

    return calculate_sha256(payload)


def calculate_parameter_sha256(record):
    """Fingerprint a parameterized problem independently of wording."""

    payload = {
        "category": record["category"],
        "family": record["family"],
        "parameters": record["parameters"],
    }

    return calculate_sha256(payload)


def calculate_dataset_sha256(records):
    """Fingerprint an ordered collection of dataset records."""

    digest = hashlib.sha256()

    for record in records:

        serialized = canonical_json(record)

        digest.update(
            serialized.encode("utf-8")
        )

        digest.update(b"\n")

    return digest.hexdigest()


# ============================================================
# 2. GENERATOR REGISTRY VERIFICATION
# ============================================================

def verify_generator_registry():
    """Verify compatibility between generators and validators."""

    checks = {}

    checks["category_registry_complete"] = (
        set(GENERATOR_MODULES)
        == set(REASONING_CATEGORIES)
    )

    discovered_families = []

    module_metadata = {}

    for category, module in GENERATOR_MODULES.items():

        prefix = category

        checks[f"{prefix}_category_matches"] = (
            module.CATEGORY == category
        )

        checks[f"{prefix}_six_families"] = (
            len(module.FAMILIES) == 6
        )

        checks[f"{prefix}_unique_families"] = (
            len(set(module.FAMILIES))
            == len(module.FAMILIES)
        )

        checks[f"{prefix}_difficulty_matches"] = (
            set(module.DIFFICULTIES)
            == set(DIFFICULTY_LEVELS)
        )

        checks[f"{prefix}_template_count_valid"] = (
            module.TEMPLATES_PER_DIFFICULTY == 6
        )

        checks[f"{prefix}_generation_interface"] = (
            callable(module.generate_example)
        )

        checks[f"{prefix}_metadata_interface"] = (
            callable(module.get_module_metadata)
        )

        checks[f"{prefix}_validator_coverage"] = (
            set(module.FAMILIES)
            == set(
                validation.CATEGORY_FAMILIES[category]
            )
        )

        discovered_families.extend(
            module.FAMILIES
        )

        module_metadata[category] = (
            module.get_module_metadata()
        )

    checks["total_family_count"] = (
        len(discovered_families) == 24
    )

    checks["globally_unique_families"] = (
        len(set(discovered_families)) == 24
    )

    checks["independent_solver_coverage"] = (
        set(discovered_families)
        == set(validation.SOLVER_REGISTRY)
    )

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    return {
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": failed_checks,
        "module_metadata": module_metadata,
        "passed": not failed_checks,
    }


# ============================================================
# 3. QUOTA ALLOCATION
# ============================================================

def allocate_weighted_counts(total, weights):
    """Allocate integer quotas using the largest remainder method."""

    require(
        type(total) is int and total >= 0,
        "Total must be a non-negative integer.",
    )

    require(
        isinstance(weights, dict) and bool(weights),
        "Weights must be a non-empty dictionary.",
    )

    from fractions import Fraction

    exact_weights = {}

    for key, value in weights.items():

        require(
            type(value) in (int, float),
            f"Invalid weight type for {key}.",
        )

        exact_weight = Fraction(str(value))

        require(
            exact_weight >= 0,
            f"Negative weight for {key}.",
        )

        exact_weights[key] = exact_weight

    weight_sum = sum(
        exact_weights.values()
    )

    require(
        weight_sum > 0,
        "Weight sum must be positive.",
    )

    exact_counts = {
        key: total * weight / weight_sum
        for key, weight in exact_weights.items()
    }

    counts = {
        key: int(value)
        for key, value in exact_counts.items()
    }

    remaining = total - sum(counts.values())

    ranked_keys = sorted(
        weights,
        key=lambda key: (
            -(exact_counts[key] - counts[key]),
            str(key),
        ),
    )

    for key in ranked_keys[:remaining]:

        counts[key] += 1

    require(
        sum(counts.values()) == total,
        "Quota allocation does not preserve the total.",
    )

    return counts


def build_generation_plan(
    target_size,
    category_ratios=None,
    difficulty_ratios=None,
    seed=DEFAULT_SEED,
    category_target_counts=None,
):
    """Construct a deterministic category-family-template plan."""

    require(
        type(target_size) is int and target_size > 0,
        "Target size must be a positive integer.",
    )

    require(
        type(seed) is int and seed >= 0,
        "Seed must be a non-negative integer.",
    )

    if category_ratios is None:

        category_ratios = deepcopy(
            DEFAULT_CATEGORY_RATIOS
        )

    if difficulty_ratios is None:

        difficulty_ratios = deepcopy(
            DEFAULT_DIFFICULTY_RATIOS
        )

    require(
        set(category_ratios)
        == set(REASONING_CATEGORIES),
        "Category ratio keys are incomplete.",
    )

    require(
        set(difficulty_ratios)
        == set(DIFFICULTY_LEVELS),
        "Difficulty ratio keys are incomplete.",
    )

    if category_target_counts is None:

        category_counts = allocate_weighted_counts(
            target_size,
            category_ratios,
        )

    else:

        category_counts = dict(
            category_target_counts
        )

        require(
            set(category_counts)
            == set(REASONING_CATEGORIES),
            "Category target keys are incomplete.",
        )

        require(
            all(
                type(count) is int and count >= 0
                for count in category_counts.values()
            ),
            "Invalid category target count.",
        )

        require(
            sum(category_counts.values())
            == target_size,
            "Category targets do not match target size.",
        )

    plan = []

    for category in REASONING_CATEGORIES:

        module = GENERATOR_MODULES[category]

        families = tuple(module.FAMILIES)

        family_counts = allocate_weighted_counts(
            category_counts[category],
            {
                family: 1
                for family in families
            },
        )

        for family in families:

            difficulty_counts = (
                allocate_weighted_counts(
                    family_counts[family],
                    difficulty_ratios,
                )
            )

            for difficulty in DIFFICULTY_LEVELS:

                template_counts = (
                    allocate_weighted_counts(
                        difficulty_counts[difficulty],
                        {
                            index: 1
                            for index in range(
                                module.TEMPLATES_PER_DIFFICULTY
                            )
                        },
                    )
                )

                for template_variant, count in (
                    template_counts.items()
                ):

                    if count == 0:
                        continue

                    plan.append({
                        "category": category,
                        "family": family,
                        "difficulty": difficulty,
                        "template_variant": template_variant,
                        "target_count": count,
                    })

    require(
        sum(
            slot["target_count"]
            for slot in plan
        ) == target_size,
        "Generation plan size mismatch.",
    )

    plan_rng = Random(
        derive_seed(seed, "generation_plan")
    )

    plan_rng.shuffle(plan)

    return {
        "target_size": target_size,
        "seed": seed,
        "category_ratios": dict(category_ratios),
        "difficulty_ratios": dict(difficulty_ratios),
        "category_target_counts": category_counts,
        "total_active_slots": len(plan),
        "slots": plan,
        "plan_sha256": calculate_sha256(plan),
    }


# ============================================================
# 4. DUPLICATE TRACKING
# ============================================================

class DuplicateTracker:
    """Track exact, normalized, and parameter-level duplicates."""

    def __init__(self):

        self.question_hashes = set()

        self.normalized_question_hashes = set()

        self.parameter_hashes = set()

        self.record_hashes = set()

    def fingerprint(self, record):
        """Calculate all supported duplicate fingerprints."""

        return {
            "question_sha256": (
                calculate_question_sha256(
                    record["question"]
                )
            ),
            "normalized_question_sha256": (
                calculate_normalized_question_sha256(
                    record["question"]
                )
            ),
            "parameter_sha256": (
                calculate_parameter_sha256(record)
            ),
            "record_sha256": (
                calculate_record_sha256(record)
            ),
        }

    def find_duplicate(self, fingerprints):
        """Return the first detected duplicate type."""

        if (
            fingerprints["question_sha256"]
            in self.question_hashes
        ):
            return "exact_question_duplicate"

        if (
            fingerprints["normalized_question_sha256"]
            in self.normalized_question_hashes
        ):
            return "normalized_question_duplicate"

        if (
            fingerprints["parameter_sha256"]
            in self.parameter_hashes
        ):
            return "parameter_duplicate"

        if (
            fingerprints["record_sha256"]
            in self.record_hashes
        ):
            return "exact_record_duplicate"

        return None

    def register(self, fingerprints):
        """Register a validated unique record."""

        duplicate = self.find_duplicate(
            fingerprints
        )

        require(
            duplicate is None,
            f"Cannot register duplicate: {duplicate}",
        )

        self.question_hashes.add(
            fingerprints["question_sha256"]
        )

        self.normalized_question_hashes.add(
            fingerprints["normalized_question_sha256"]
        )

        self.parameter_hashes.add(
            fingerprints["parameter_sha256"]
        )

        self.record_hashes.add(
            fingerprints["record_sha256"]
        )

    def get_statistics(self):
        """Return duplicate tracking statistics."""

        return {
            "unique_questions": len(
                self.question_hashes
            ),
            "unique_normalized_questions": len(
                self.normalized_question_hashes
            ),
            "unique_parameter_records": len(
                self.parameter_hashes
            ),
            "unique_records": len(
                self.record_hashes
            ),
        }


# ============================================================
# 5. RECORD GENERATION AND ENRICHMENT
# ============================================================

def generate_candidate(
    category,
    family,
    difficulty,
    template_variant,
    seed,
):
    """Generate one candidate using an isolated random stream."""

    require(
        category in GENERATOR_MODULES,
        f"Unknown category: {category}",
    )

    module = GENERATOR_MODULES[category]

    rng = Random(seed)

    record = module.generate_example(
        rng=rng,
        family=family,
        difficulty=difficulty,
        template_variant=template_variant,
    )

    require(
        isinstance(record, dict),
        "Generator returned an invalid record.",
    )

    require(
        record.get("category") == category,
        "Generated category does not match the plan.",
    )

    require(
        record.get("family") == family,
        "Generated family does not match the plan.",
    )

    require(
        record.get("difficulty") == difficulty,
        "Generated difficulty does not match the plan.",
    )

    expected_template_id = (
        f"{family}_{difficulty}_"
        f"{template_variant + 1:03d}"
    )

    require(
        record.get("template_id")
        == expected_template_id,
        "Generated template does not match the plan.",
    )

    return record


def enrich_record(
    record,
    fingerprints,
    generation_seed,
):
    """Attach deterministic identity and internal provenance."""

    enriched = deepcopy(record)

    enriched["record_id"] = (
        fingerprints["record_sha256"]
    )

    enriched["dataset_name"] = DATASET_NAME

    enriched["schema_version"] = (
        DATASET_SCHEMA_VERSION
    )

    enriched["fingerprints"] = dict(
        fingerprints
    )

    enriched["provenance"] = {
        **deepcopy(DATASET_PROVENANCE),
        "source_type": "internally_generated",
        "source_name": DATASET_NAME,
        "generator_module_version": MODULE_VERSION,
        "category_module_version": (
            GENERATOR_MODULES[
                record["category"]
            ].MODULE_VERSION
        ),
        "validation_module_version": (
            validation.MODULE_VERSION
        ),
        "generation_seed": generation_seed,
        "external_source_license": None,
        "external_source_license_applicable": False,
    }

    enriched["verification"] = {
        "schema_verified": True,
        "content_integrity_verified": True,
        "independent_answer_verified": True,
        "exact_duplicate_check_passed": True,
        "normalized_duplicate_check_passed": True,
        "parameter_duplicate_check_passed": True,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "structural_near_duplicate_verified": False,
        "benchmark_contamination_verified": False,
        "token_length_verified": False,
    }

    return enriched


# ============================================================
# 6. GENERATOR INTEGRATION TESTS
# ============================================================

def run_integration_tests(
    seed=DEFAULT_SEED,
    examples_per_slot=5,
    strict=True,
    max_failure_examples=100,
):
    """Test every category-family-difficulty-template combination."""

    require(
        type(examples_per_slot) is int
        and examples_per_slot > 0,
        "Examples per slot must be positive.",
    )

    registry_report = verify_generator_registry()

    require(
        registry_report["passed"],
        "Generator registry verification failed: "
        + canonical_json(
            registry_report["failed_checks"]
        ),
    )

    validator_self_tests = (
        validation.run_self_tests(
            strict=False
        )
    )

    require(
        validator_self_tests["passed"],
        "Independent validator self-tests failed.",
    )

    total_examples = 0

    passed_examples = 0

    validation_checks = 0

    passed_validation_checks = 0

    deterministic_examples = 0

    mutation_tests = 0

    passed_mutation_tests = 0

    covered_slots = set()

    successful_slots = set()

    failure_examples = []

    for category, module in (
        GENERATOR_MODULES.items()
    ):

        for family in module.FAMILIES:

            for difficulty in DIFFICULTY_LEVELS:

                for template_variant in range(
                    module.TEMPLATES_PER_DIFFICULTY
                ):

                    slot_id = (
                        category,
                        family,
                        difficulty,
                        template_variant,
                    )

                    covered_slots.add(slot_id)

                    slot_passed = True

                    for index in range(
                        examples_per_slot
                    ):

                        total_examples += 1

                        candidate_seed = derive_seed(
                            seed,
                            "integration",
                            *slot_id,
                            index,
                        )

                        try:

                            first = generate_candidate(
                                category,
                                family,
                                difficulty,
                                template_variant,
                                candidate_seed,
                            )

                            second = generate_candidate(
                                category,
                                family,
                                difficulty,
                                template_variant,
                                candidate_seed,
                            )

                            deterministic = (
                                canonical_json(first)
                                == canonical_json(second)
                            )

                            deterministic_examples += int(
                                deterministic
                            )

                            report = (
                                validation.validate_example(
                                    first,
                                    strict=False,
                                )
                            )

                            validation_checks += (
                                report["total_checks"]
                            )

                            passed_validation_checks += (
                                report["passed_checks"]
                            )

                            require(
                                deterministic,
                                "Candidate generation is not deterministic.",
                            )

                            require(
                                report["passed"],
                                "Independent validation failed: "
                                + canonical_json(report),
                            )

                            mutated = deepcopy(first)

                            mutated["answer"] = (
                                first["answer"]
                                + " INVALID_ANSWER"
                            )

                            mutation_tests += 1

                            mutation_report = (
                                validation.validate_example(
                                    mutated,
                                    strict=False,
                                )
                            )

                            mutation_rejected = (
                                not mutation_report["passed"]
                                and mutation_report["checks"][
                                    "answer_recomputed"
                                ]
                                and not mutation_report["checks"][
                                    "answer_matches"
                                ]
                            )

                            passed_mutation_tests += int(
                                mutation_rejected
                            )

                            require(
                                mutation_rejected,
                                "Validator failed to reject a modified answer.",
                            )

                            passed_examples += 1

                        except Exception as error:

                            slot_passed = False

                            if len(failure_examples) < (
                                max_failure_examples
                            ):

                                failure_examples.append({
                                    "category": category,
                                    "family": family,
                                    "difficulty": difficulty,
                                    "template_variant": (
                                        template_variant
                                    ),
                                    "seed": candidate_seed,
                                    "error": (
                                        f"{type(error).__name__}: "
                                        f"{error}"
                                    ),
                                })

                    if slot_passed:

                        successful_slots.add(slot_id)

    expected_slots = sum(
        len(module.FAMILIES)
        * len(DIFFICULTY_LEVELS)
        * module.TEMPLATES_PER_DIFFICULTY
        for module in GENERATOR_MODULES.values()
    )

    checks = {
        "registry_verified": (
            registry_report["passed"]
        ),
        "validator_self_tests_passed": (
            validator_self_tests["passed"]
        ),
        "all_template_slots_covered": (
            len(covered_slots) == expected_slots
        ),
        "all_template_slots_passed": (
            len(successful_slots) == expected_slots
        ),
        "all_examples_generated": (
            total_examples
            == expected_slots * examples_per_slot
        ),
        "all_examples_passed": (
            passed_examples == total_examples
        ),
        "all_examples_deterministic": (
            deterministic_examples == total_examples
        ),
        "all_validation_checks_passed": (
            passed_validation_checks
            == validation_checks
        ),
        "all_answer_mutations_rejected": (
            passed_mutation_tests
            == mutation_tests
            == total_examples
        ),
    }

    passed = all(checks.values())

    report = {
        "module_version": MODULE_VERSION,
        "seed": seed,
        "examples_per_slot": examples_per_slot,
        "expected_template_slots": expected_slots,
        "covered_template_slots": len(covered_slots),
        "successful_template_slots": len(
            successful_slots
        ),
        "total_examples": total_examples,
        "passed_examples": passed_examples,
        "failed_examples": (
            total_examples - passed_examples
        ),
        "deterministic_examples": (
            deterministic_examples
        ),
        "validation_checks": validation_checks,
        "passed_validation_checks": (
            passed_validation_checks
        ),
        "mutation_tests": mutation_tests,
        "passed_mutation_tests": (
            passed_mutation_tests
        ),
        "registry_report": registry_report,
        "validator_self_tests": (
            validator_self_tests
        ),
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failure_examples": failure_examples,
        "passed": passed,
    }

    if strict and not passed:

        raise RuntimeError(
            "Generator integration tests failed: "
            + canonical_json(
                failure_examples[:5]
            )
        )

    return report


# ============================================================
# 7. DATASET STATISTICS
# ============================================================

def calculate_dataset_statistics(records):
    """Calculate descriptive statistics for generated records."""

    category_counts = Counter()

    family_counts = Counter()

    difficulty_counts = Counter()

    template_counts = Counter()

    category_difficulty_counts = Counter()

    answer_counts = Counter()

    text_lengths = {
        "question": [],
        "reasoning": [],
        "answer": [],
    }

    for record in records:

        category_counts[
            record["category"]
        ] += 1

        family_counts[
            record["family"]
        ] += 1

        difficulty_counts[
            record["difficulty"]
        ] += 1

        template_counts[
            record["template_id"]
        ] += 1

        category_difficulty_counts[
            f"{record['category']}/{record['difficulty']}"
        ] += 1

        answer_counts[
            record["answer"]
        ] += 1

        for field in text_lengths:

            text_lengths[field].append(
                len(record[field])
            )

    length_statistics = {}

    for field, lengths in text_lengths.items():

        length_statistics[field] = {
            "minimum_characters": (
                min(lengths)
                if lengths else 0
            ),
            "maximum_characters": (
                max(lengths)
                if lengths else 0
            ),
            "mean_characters": (
                sum(lengths) / len(lengths)
                if lengths else 0.0
            ),
        }

    return {
        "total_records": len(records),
        "category_counts": dict(category_counts),
        "family_counts": dict(family_counts),
        "difficulty_counts": dict(difficulty_counts),
        "template_counts": dict(template_counts),
        "category_difficulty_counts": dict(
            category_difficulty_counts
        ),
        "unique_answers": len(answer_counts),
        "most_common_answers": [
            {
                "answer": answer,
                "count": count,
            }
            for answer, count
            in answer_counts.most_common(20)
        ],
        "covered_categories": len(category_counts),
        "covered_families": len(family_counts),
        "covered_difficulties": len(
            difficulty_counts
        ),
        "covered_template_slots": len(
            template_counts
        ),
        "character_length_statistics": (
            length_statistics
        ),
    }


# ============================================================
# 8. CENTRAL DATASET GENERATION
# ============================================================

def generate_dataset(
    target_size,
    seed=DEFAULT_SEED,
    category_ratios=None,
    difficulty_ratios=None,
    category_target_counts=None,
    max_attempts_per_slot=DEFAULT_MAX_ATTEMPTS_PER_SLOT,
    max_failure_examples=DEFAULT_MAX_FAILURE_EXAMPLES,
    progress_callback=None,
    progress_interval=1000,
):
    """Generate a validated procedural reasoning dataset."""

    require(
        type(max_attempts_per_slot) is int
        and max_attempts_per_slot > 0,
        "Invalid attempt limit.",
    )

    require(
        type(max_failure_examples) is int
        and max_failure_examples >= 0,
        "Invalid failure example limit.",
    )

    require(
        type(progress_interval) is int
        and progress_interval > 0,
        "Invalid progress interval.",
    )

    require(
        progress_callback is None
        or callable(progress_callback),
        "Progress callback must be callable.",
    )

    started_at = time.perf_counter()

    registry_report = verify_generator_registry()

    require(
        registry_report["passed"],
        "Generator registry verification failed.",
    )

    generation_plan = build_generation_plan(
        target_size=target_size,
        category_ratios=category_ratios,
        difficulty_ratios=difficulty_ratios,
        seed=seed,
        category_target_counts=category_target_counts,
    )

    records = []

    tracker = DuplicateTracker()

    rejection_counts = Counter()

    accepted_slot_counts = Counter()

    failure_examples = []

    total_attempts = 0

    total_validation_checks = 0

    passed_validation_checks = 0

    for slot in generation_plan["slots"]:

        category = slot["category"]

        family = slot["family"]

        difficulty = slot["difficulty"]

        template_variant = slot["template_variant"]

        target_count = slot["target_count"]

        slot_id = (
            category,
            family,
            difficulty,
            template_variant,
        )

        accepted = 0

        attempts = 0

        attempt_limit = (
            target_count * max_attempts_per_slot
        )

        while accepted < target_count:

            if attempts >= attempt_limit:

                raise RuntimeError(
                    "Generation quota could not be satisfied. "
                    + canonical_json({
                        "slot": slot,
                        "accepted": accepted,
                        "attempts": attempts,
                        "rejection_counts": dict(
                            rejection_counts
                        ),
                        "failure_examples": (
                            failure_examples[:5]
                        ),
                    })
                )

            candidate_seed = derive_seed(
                seed,
                "dataset_generation",
                *slot_id,
                attempts,
            )

            attempts += 1

            total_attempts += 1

            try:

                candidate = generate_candidate(
                    category,
                    family,
                    difficulty,
                    template_variant,
                    candidate_seed,
                )

                validation_report = (
                    validation.validate_example(
                        candidate,
                        strict=False,
                    )
                )

                total_validation_checks += (
                    validation_report["total_checks"]
                )

                passed_validation_checks += (
                    validation_report["passed_checks"]
                )

                if not validation_report["passed"]:

                    rejection_counts[
                        "independent_validation_failed"
                    ] += 1

                    if len(failure_examples) < (
                        max_failure_examples
                    ):

                        failure_examples.append({
                            "slot": dict(slot),
                            "seed": candidate_seed,
                            "reason": (
                                "independent_validation_failed"
                            ),
                            "validation_report": (
                                validation_report
                            ),
                        })

                    # Validation failures indicate a generator
                    # or schema defect and must not be hidden.
                    raise RuntimeError(
                        "Candidate validation failed: "
                        + canonical_json(
                            validation_report
                        )
                    )

                fingerprints = tracker.fingerprint(
                    candidate
                )

                duplicate_type = (
                    tracker.find_duplicate(
                        fingerprints
                    )
                )

                if duplicate_type is not None:

                    rejection_counts[
                        duplicate_type
                    ] += 1

                    continue

                enriched = enrich_record(
                    candidate,
                    fingerprints,
                    candidate_seed,
                )

                tracker.register(
                    fingerprints
                )

                records.append(enriched)

                accepted += 1

                accepted_slot_counts[
                    slot_id
                ] += 1

            except Exception as error:

                raise RuntimeError(
                    "Procedural generation stopped. "
                    + canonical_json({
                        "slot": slot,
                        "candidate_seed": candidate_seed,
                        "accepted_records": len(records),
                        "error": (
                            f"{type(error).__name__}: "
                            f"{error}"
                        ),
                    })
                ) from error

            if (
                progress_callback is not None
                and (
                    len(records) % progress_interval == 0
                    or len(records) == target_size
                )
            ):

                progress_callback({
                    "accepted_records": len(records),
                    "target_records": target_size,
                    "total_attempts": total_attempts,
                    "rejected_records": sum(
                        rejection_counts.values()
                    ),
                    "category": category,
                    "family": family,
                })

    shuffle_rng = Random(
        derive_seed(
            seed,
            "final_dataset_shuffle",
        )
    )

    shuffle_rng.shuffle(records)

    statistics = calculate_dataset_statistics(
        records
    )

    duplicate_statistics = (
        tracker.get_statistics()
    )

    expected_slot_counts = {
        (
            slot["category"],
            slot["family"],
            slot["difficulty"],
            slot["template_variant"],
        ): slot["target_count"]
        for slot in generation_plan["slots"]
    }

    observed_category_counts = {
        category: statistics["category_counts"].get(
            category,
            0,
        )
        for category in REASONING_CATEGORIES
    }

    checks = {
        "target_size_reached": (
            len(records) == target_size
        ),
        "category_quotas_satisfied": (
            observed_category_counts
            == generation_plan[
                "category_target_counts"
            ]
        ),
        "all_slot_quotas_satisfied": (
            dict(accepted_slot_counts)
            == expected_slot_counts
        ),
        "all_questions_unique": (
            duplicate_statistics[
                "unique_questions"
            ] == target_size
        ),
        "all_normalized_questions_unique": (
            duplicate_statistics[
                "unique_normalized_questions"
            ] == target_size
        ),
        "all_parameter_records_unique": (
            duplicate_statistics[
                "unique_parameter_records"
            ] == target_size
        ),
        "all_records_unique": (
            duplicate_statistics[
                "unique_records"
            ] == target_size
        ),
        "all_record_ids_unique": (
            len({
                record["record_id"]
                for record in records
            }) == target_size
        ),
        "all_independent_answers_verified": (
            all(
                record["verification"][
                    "independent_answer_verified"
                ]
                for record in records
            )
        ),
        "all_validation_checks_passed": (
            total_validation_checks
            == passed_validation_checks
        ),
        "no_external_training_datasets": (
            all(
                record["provenance"][
                    "external_datasets_used"
                ] is False
                for record in records
            )
        ),
        "no_external_teacher_models": (
            all(
                record["provenance"][
                    "external_teacher_models_used"
                ] is False
                for record in records
            )
        ),
        "no_external_questions_copied": (
            all(
                record["provenance"][
                    "external_questions_copied"
                ] is False
                for record in records
            )
        ),
        "attempt_accounting_consistent": (
            total_attempts
            == len(records)
            + sum(rejection_counts.values())
        ),
    }

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    require(
        not failed_checks,
        "Dataset generation integrity failed: "
        + canonical_json(failed_checks),
    )

    dataset_sha256 = calculate_dataset_sha256(
        records
    )

    elapsed_seconds = (
        time.perf_counter() - started_at
    )

    report = {
        "module_version": MODULE_VERSION,
        "dataset_name": DATASET_NAME,
        "schema_version": DATASET_SCHEMA_VERSION,
        "seed": seed,
        "target_size": target_size,
        "generated_records": len(records),
        "dataset_sha256": dataset_sha256,
        "generation_plan": generation_plan,
        "statistics": statistics,
        "duplicate_statistics": duplicate_statistics,
        "total_attempts": total_attempts,
        "rejected_records": sum(
            rejection_counts.values()
        ),
        "rejection_counts": dict(
            rejection_counts
        ),
        "failure_examples": failure_examples,
        "total_validation_checks": (
            total_validation_checks
        ),
        "passed_validation_checks": (
            passed_validation_checks
        ),
        "generation_seconds": elapsed_seconds,
        "records_per_second": (
            len(records) / elapsed_seconds
            if elapsed_seconds > 0
            else 0.0
        ),
        "provenance": deepcopy(
            DATASET_PROVENANCE
        ),
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": failed_checks,
        "dataset_generation_passed": True,
        "independent_answer_validation_passed": True,
        "exact_deduplication_passed": True,
        "normalized_deduplication_passed": True,
        "parameter_deduplication_passed": True,
        "structural_near_duplicate_verified": False,
        "reasoning_semantics_verified": False,
        "question_parameter_alignment_verified": False,
        "benchmark_contamination_verified": False,
        "token_length_verified": False,
        "train_validation_split_created": False,
        "training_ready": False,
    }

    return records, report


# ============================================================
# 9. DATASET REPRODUCIBILITY TEST
# ============================================================

def verify_dataset_reproducibility(
    target_size=100,
    seed=DEFAULT_SEED,
    strict=True,
):
    """Verify deterministic dataset generation across two runs."""

    first_records, first_report = generate_dataset(
        target_size=target_size,
        seed=seed,
    )

    second_records, second_report = generate_dataset(
        target_size=target_size,
        seed=seed,
    )

    first_hash = first_report["dataset_sha256"]

    second_hash = second_report["dataset_sha256"]

    checks = {
        "first_generation_passed": (
            first_report["dataset_generation_passed"]
        ),
        "second_generation_passed": (
            second_report["dataset_generation_passed"]
        ),
        "record_counts_match": (
            len(first_records)
            == len(second_records)
            == target_size
        ),
        "dataset_hashes_match": (
            first_hash == second_hash
        ),
        "ordered_records_match": (
            first_records == second_records
        ),
        "generation_plans_match": (
            first_report["generation_plan"]
            == second_report["generation_plan"]
        ),
        "rejection_counts_match": (
            first_report["rejection_counts"]
            == second_report["rejection_counts"]
        ),
    }

    passed = all(checks.values())

    report = {
        "module_version": MODULE_VERSION,
        "target_size": target_size,
        "seed": seed,
        "first_dataset_sha256": first_hash,
        "second_dataset_sha256": second_hash,
        "checks": checks,
        "total_checks": len(checks),
        "passed_checks": sum(checks.values()),
        "failed_checks": [
            name
            for name, result in checks.items()
            if not result
        ],
        "passed": passed,
    }

    if strict and not passed:

        raise RuntimeError(
            "Dataset reproducibility verification failed."
        )

    return report


# ============================================================
# 10. MODULE METADATA
# ============================================================

def get_module_metadata():
    """Return dataset generation capabilities and limitations."""

    return {
        "module_version": MODULE_VERSION,
        "dataset_name": DATASET_NAME,
        "schema_version": DATASET_SCHEMA_VERSION,
        "categories": list(REASONING_CATEGORIES),
        "difficulty_levels": list(DIFFICULTY_LEVELS),
        "total_categories": len(
            GENERATOR_MODULES
        ),
        "total_families": sum(
            len(module.FAMILIES)
            for module in GENERATOR_MODULES.values()
        ),
        "total_template_slots": sum(
            len(module.FAMILIES)
            * len(DIFFICULTY_LEVELS)
            * module.TEMPLATES_PER_DIFFICULTY
            for module in GENERATOR_MODULES.values()
        ),
        "default_category_ratios": dict(
            DEFAULT_CATEGORY_RATIOS
        ),
        "default_difficulty_ratios": dict(
            DEFAULT_DIFFICULTY_RATIOS
        ),
        "provenance": deepcopy(
            DATASET_PROVENANCE
        ),
        "supports_deterministic_generation": True,
        "supports_category_quotas": True,
        "supports_family_quotas": True,
        "supports_difficulty_quotas": True,
        "supports_template_quotas": True,
        "supports_independent_validation": True,
        "supports_exact_deduplication": True,
        "supports_normalized_deduplication": True,
        "supports_parameter_deduplication": True,
        "supports_dataset_fingerprinting": True,
        "supports_integration_tests": True,
        "supports_answer_mutation_tests": True,
        "supports_reproducibility_tests": True,
        "supports_progress_callbacks": True,
        "supports_structural_near_deduplication": False,
        "supports_semantic_reasoning_validation": False,
        "supports_benchmark_contamination_checks": False,
        "supports_tokenization": False,
        "supports_dataset_splitting": False,
    }


# References --> ChatGPT
