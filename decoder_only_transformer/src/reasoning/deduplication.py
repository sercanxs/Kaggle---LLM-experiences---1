"""Non-destructive duplicate filtering and conservative structural grouping."""

from collections import Counter, defaultdict
from copy import deepcopy
import re

from .cleaning import (
    calculate_dataset_sha256, calculate_record_fingerprints,
    calculate_sha256, normalize_question, is_sha256,
)

MODULE_VERSION = "1.0.0"
FINGERPRINT_PRIORITY = (
    "question_sha256", "normalized_question_sha256",
    "parameter_sha256", "record_sha256",
)


def structural_signature(record):
    """Group wording skeletons within a family; never infer semantic equivalence.

    Numeric substitutions are intentionally coarse. Different wording can
    escape this heuristic, and different problems can share a skeleton.
    """
    skeleton = re.sub(r"\d+(?:[.,]\d+)*", "<number>",
                      normalize_question(record["question"]))
    return calculate_sha256([record["category"], record["family"], skeleton])


def deduplicate_dataset(records, expected_dataset_sha256=None):
    """Return retained copies, duplicate envelopes and a deterministic report.

    Keep the first occurrence of each connected component of exact question,
    normalized question, parameter or core-record identities. Structural
    skeleton matches are grouped, not deleted. No input records are modified.
    Input must consist of accepted enriched records from cleaning.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError("Records must be a list or tuple.")
    before = calculate_dataset_sha256(records)
    if expected_dataset_sha256 is not None:
        if not is_sha256(expected_dataset_sha256) or before != expected_dataset_sha256:
            raise ValueError("Input dataset fingerprint mismatch.")
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    seen = {key: {} for key in FINGERPRINT_PRIORITY}
    matches = defaultdict(list)
    fingerprints = []
    for i, record in enumerate(records):
        fp = calculate_record_fingerprints(record)
        if record.get("fingerprints") != fp or record.get("record_id") != fp["record_sha256"]:
            raise ValueError(f"Record identity mismatch at index {i}.")
        fingerprints.append(fp)
        for key in FINGERPRINT_PRIORITY:
            previous = seen[key].setdefault(fp[key], i)
            if previous != i:
                union(i, previous)
                matches[i].append({"fingerprint_type": key, "matched_index": previous})
    retained, rejected, retained_indices = [], [], []
    groups = defaultdict(list)
    reason_counts = Counter()
    for i, record in enumerate(records):
        representative = root(i)
        if representative == i:
            retained.append(deepcopy(record))
            retained_indices.append(i)
            groups[structural_signature(record)].append(record["record_id"])
        else:
            evidence = matches[i]
            reason = evidence[0]["fingerprint_type"] if evidence else "transitive_duplicate"
            reason_counts[reason] += 1
            rejected.append({"source_index": i, "retained_source_index": representative,
                             "retained_record_id": records[representative]["record_id"],
                             "reason": reason, "direct_matches": deepcopy(evidence),
                             "record": deepcopy(record)})
    checks = {
        "input_preserved": before == calculate_dataset_sha256(records),
        "record_accounting": len(retained) + len(rejected) == len(records),
        "retained_records_preserved": all(a == records[i] for a, i in zip(retained, retained_indices)),
        "rejected_records_preserved": all(x["record"] == records[x["source_index"]] for x in rejected),
        "retained_order_preserved": retained_indices == sorted(retained_indices),
        "structural_group_accounting": sum(map(len, groups.values())) == len(retained),
    }
    for key in FINGERPRINT_PRIORITY:
        checks[key + "_unique"] = len({fingerprints[i][key] for i in retained_indices}) == len(retained)
    if not all(checks.values()):
        raise RuntimeError("Deduplication integrity checks failed.")
    report = {
        "module_version": MODULE_VERSION,
        "input_dataset_sha256": before,
        "retained_dataset_sha256": calculate_dataset_sha256(retained),
        "input_records": len(records), "retained_records": len(retained),
        "rejected_records": len(rejected), "rejection_counts": dict(reason_counts),
        "retained_source_indices": retained_indices,
        "structural_groups": dict(groups),
        "structural_group_count": len(groups),
        "multi_record_structural_groups": sum(len(g) > 1 for g in groups.values()),
        "structural_near_duplicate_verified": False,
        "structural_grouping_method": "family_and_numeric_question_skeleton",
        "benchmark_contamination_verified": False,
        "train_validation_split_created": False,
        "checks": checks, "total_checks": len(checks),
        "passed_checks": sum(checks.values()), "passed": True,
    }
    return retained, rejected, report


def run_self_tests(strict=True):
    """Test identity filtering, transitive links and record preservation."""
    def make(question, value):
        record = {"category": "mathematical_reasoning", "family": "arithmetic",
                  "difficulty": "easy", "template_id": "arithmetic_easy_001",
                  "question": question, "reasoning": "1. Compute the result.",
                  "answer": str(value), "parameters": {"value": value}}
        record["fingerprints"] = calculate_record_fingerprints(record)
        record["record_id"] = record["fingerprints"]["record_sha256"]
        return record

    a = make("Compute 1 + 2.", 3)
    b = make(" COMPUTE 1 + 2. ", 4)
    c = make("Another wording.", 4)
    d = make("Compute 2 + 3.", 5)
    records = [a, deepcopy(a), b, c, d]
    snapshot = deepcopy(records)
    kept, rejected, report = deduplicate_dataset(records, calculate_dataset_sha256(records))
    checks = {
        "connected_duplicates_removed": kept == [a, d] and len(rejected) == 3,
        "transitive_representative_correct": all(x["retained_source_index"] == 0 for x in rejected),
        "original_preserved": records == snapshot,
        "independent_copies": kept[0]["parameters"] is not a["parameters"],
        "structural_matches_retained": report["multi_record_structural_groups"] == 1,
        "deterministic": (kept, rejected, report) == deduplicate_dataset(records),
        "empty_input": deduplicate_dataset([])[2]["passed"],
        "idempotent_retention": deduplicate_dataset(kept)[0] == kept,
    }
    for name, invalid, digest in (("wrong_digest_rejected", records, "0" * 64),
                                  ("tampering_rejected", [dict(a, answer="wrong")], None)):
        try:
            deduplicate_dataset(invalid, digest)
        except ValueError:
            checks[name] = True
        else:
            checks[name] = False
    result = {"checks": checks, "total_tests": len(checks),
              "passed_tests": sum(checks.values()), "passed": all(checks.values())}
    if strict and not result["passed"]:
        raise RuntimeError(f"Deduplication self-tests failed: {result}")
    return result


def get_module_metadata():
    """Describe the module and its deliberately limited scope."""
    return {"module_version": MODULE_VERSION, "non_destructive": True,
            "structural_grouping_is_heuristic": True}

# References --> ChatGPT
