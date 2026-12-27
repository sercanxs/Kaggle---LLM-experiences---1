"""Deterministic benchmark overlap screening for procedural training records."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction

MODULE_VERSION = "1.0.0"
# Dataset identities and evaluation sizes from the original benchmark notebook.
BENCHMARK_SPECS = {
    "gsm8k": ("openai/gsm8k", ("main",), "test", "740312add88f781978c0658806c59bc2815b9866", 1319, "question"),
    "math": ("EleutherAI/hendrycks_math", ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"), "test", "21a5633873b6a120296cce3e2df9d5550074f4a3", 5000, "problem"),
    "arc_easy": ("allenai/ai2_arc", ("ARC-Easy",), "test", "210d026faf9955653af8916fad021475a3f00453", 2376, "question"),
    "arc_challenge": ("allenai/ai2_arc", ("ARC-Challenge",), "test", "210d026faf9955653af8916fad021475a3f00453", 1172, "question"),
    "hellaswag": ("Rowan/hellaswag", (None,), "validation", "218ec52e09a7e7462a5400043bb9a69a41d06b76", 10042, "ctx"),
    "winogrande": ("allenai/winogrande", ("winogrande_xl",), "validation", "01e74176c63542e6b0bcb004dcdea22d94fb67b5", 1267, "sentence"),
    "piqa": ("ybisk/piqa", (None,), "validation", "d748a8c1f19576cb106616037ae9a109ec63e47f", 1838, "goal"),
    "boolq": ("google/boolq", (None,), "validation", "35b264d03638db9f4ce671b711558bf7ff0f80d5", 3270, "question"),
}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def dataset_sha256(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update((canonical_json(record) + "\n").encode("utf-8"))
    return digest.hexdigest()


def normalize_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text.")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text):
    # Preserve numbers and punctuation; do not collapse distinct problems.
    tokens = re.findall(r"\w+|[^\w\s]", normalize_text(text))
    return frozenset(tuple(tokens[i:i+3]) for i in range(len(tokens)-2))


def load_reference_splits(*, approved_benchmarks):
    """Load pinned full evaluation splits after explicit usage review.

    No training splits are loaded. The caller must review source terms.
    Returned rows are reference-only and must not enter training artifacts.
    """
    if set(approved_benchmarks) != set(BENCHMARK_SPECS):
        raise ValueError("All eight reference sources require explicit approval.")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    result = {}
    for name, (repo, configs, split, revision, count, field) in BENCHMARK_SPECS.items():
        rows = []
        for config in configs:
            if name == "piqa":
                files = sorted(p for p in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                               if p.startswith(f"plain_text/{split}/") and p.endswith(".parquet"))
                if not files:
                    raise RuntimeError("Missing pinned PIQA Parquet files.")
                ds = load_dataset("parquet", data_files={split: [f"hf://datasets/{repo}@{revision}/{p}" for p in files]}, split=split)
            else:
                kwargs = dict(path=repo, split=split, revision=revision)
                if config is not None:
                    kwargs["name"] = config
                ds = load_dataset(**kwargs)
            for i, row in enumerate(ds):
                row = dict(row)
                if name == "math":
                    row.update(source_category=config, source_row_index=i)
                rows.append(row)
        if len(rows) != count:
            raise ValueError(f"Unexpected reference size: {name}: {len(rows)} != {count}")
        result[name] = rows
    return result


class ReferenceIndex:
    """Index exact, normalized and token-trigram overlap without candidate caps."""
    def __init__(self, references):
        self.exact = defaultdict(list)
        self.normalized = defaultdict(list)
        self.postings = defaultdict(list)
        self.features = []
        self.identities = []
        for identity, text in references:
            idx = len(self.identities)
            self.identities.append(identity)
            self.exact[text].append(idx)
            self.normalized[normalize_text(text)].append(idx)
            features = shingles(text)
            self.features.append(features)
            for feature in features:
                self.postings[feature].append(idx)

    def match(self, text, threshold=0.8):
        threshold = Fraction(str(threshold))
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be in (0, 1].")
        matches = {i: ("normalized", 1.0) for i in self.normalized.get(normalize_text(text), ())}
        matches.update({i: ("exact", 1.0) for i in self.exact.get(text, ())})
        features = shingles(text)
        if features:
            counts = Counter(i for f in features for i in self.postings.get(f, ()))
            for i, intersection in counts.items():
                union = len(features) + len(self.features[i]) - intersection
                if i not in matches and intersection * threshold.denominator >= union * threshold.numerator:
                    matches[i] = ("near_duplicate", intersection / union)
        return [dict(reference=self.identities[i], match_type=kind, score=score)
                for i, (kind, score) in sorted(matches.items())]


def screen_dataset(records, reference_splits, *, expected_dataset_sha256, expected_reference_hashes=None, threshold=0.8):
    """Return accepted copies, rejected copies with evidence, and an audit report.

    Full reference coverage is mandatory. Historical hashes, when supplied,
    must match every split. A completed screen is not proof of no contamination.
    """
    threshold = Fraction(str(threshold))
    if not 0 < threshold <= 1:
        raise ValueError("Invalid similarity threshold.")
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of cleaned records.")
    before = dataset_sha256(records)
    if before != expected_dataset_sha256:
        raise ValueError("Input dataset fingerprint mismatch.")
    if set(reference_splits) != set(BENCHMARK_SPECS):
        raise ValueError("Incomplete protected benchmark coverage.")
    if expected_reference_hashes is not None and set(expected_reference_hashes) != set(BENCHMARK_SPECS):
        raise ValueError("Incomplete historical reference hash manifest.")
    references, manifest = [], {}
    for name, (repo, configs, split, revision, count, field) in BENCHMARK_SPECS.items():
        rows = reference_splits[name]
        if len(rows) != count:
            raise ValueError(f"Incomplete reference split: {name}")
        digest = dataset_sha256(rows)
        if expected_reference_hashes is not None and digest != expected_reference_hashes[name]:
            raise ValueError(f"Historical reference fingerprint mismatch: {name}")
        manifest[name] = dict(dataset_id=repo, configs=list(configs), split=split, expected_revision=revision,
                              row_count=count, sha256=digest, question_field=field)
        for i, row in enumerate(rows):
            text = row[field]
            normalize_text(text)
            references.append((f"{name}:{i}", text))
            if name == "boolq":
                passage = row["passage"]
                normalize_text(passage)
                references.append((f"{name}:{i}:passage_question", passage + "\n" + text))
    index = ReferenceIndex(references)
    accepted, rejected = [], []
    counts = Counter()
    for i, record in enumerate(records):
        matches = index.match(record["question"], threshold)
        if matches:
            rejected.append(dict(input_index=i, record=deepcopy(record), matches=matches))
            counts.update(set(m["match_type"] for m in matches))
        else:
            accepted.append(deepcopy(record))
    if dataset_sha256(records) != before or len(accepted) + len(rejected) != len(records):
        raise RuntimeError("Input preservation or partition check failed.")
    report = dict(module_version=MODULE_VERSION, input_sha256=before, accepted_sha256=dataset_sha256(accepted),
                  input_count=len(records), accepted_count=len(accepted), rejected_count=len(rejected),
                  match_type_record_counts=dict(counts), reference_manifest=manifest,
                  reference_rows=sum(m["row_count"] for m in manifest.values()), indexed_texts=len(references),
                  threshold=str(threshold), similarity_method="token_trigram_jaccard", input_preserved=True,
                  historical_reference_hashes_verified=expected_reference_hashes is not None,
                  screening_completed=True, benchmark_contamination_verified=False,
                  semantic_overlap_verified=False, pretraining_contamination_verified=False,
                  training_ready=False)
    return accepted, rejected, report


def run_self_tests(strict=True):
    text = "A box contains 12 red balls and 7 blue balls. How many balls are there?"
    index = ReferenceIndex([("a", text), ("b", "A short question?")])
    checks = {
        "exact": index.match(text)[0]["match_type"] == "exact",
        "normalized": index.match(text.upper())[0]["match_type"] == "normalized",
        "near_duplicate": index.match(text.replace("red", "green"), 0.6)[0]["match_type"] == "near_duplicate",
        "unrelated": not index.match("What is the capital of France?"),
        "short_exact": index.match("A short question?")[0]["match_type"] == "exact",
        "numbers_preserved": normalize_text("12") != normalize_text("13"),
        "deterministic": index.match(text) == index.match(text),
        "eight_benchmarks": len(BENCHMARK_SPECS) == 8,
    }
    for name, fn in {
        "invalid_threshold_rejected": lambda: index.match(text, 0),
        "bad_input_hash_rejected": lambda: screen_dataset([{"question": text}], {}, expected_dataset_sha256="bad"),
        "missing_reference_rejected": lambda: screen_dataset([{"question": text}], {}, expected_dataset_sha256=dataset_sha256([{"question": text}])),
    }.items():
        try:
            fn()
        except ValueError:
            checks[name] = True
        else:
            checks[name] = False
    report = dict(checks=checks, total_tests=len(checks), passed_tests=sum(checks.values()), passed=all(checks.values()))
    if strict and not report["passed"]:
        raise AssertionError(report)
    return report

# References --> ChatGPT
