
"""Procedural reasoning dataset generation package."""

__version__ = "1.0.0"

DATASET_NAME = "ProceduralReasoningDatasetV1"

REASONING_CATEGORIES = (
    "mathematical_reasoning",
    "logical_reasoning",
    "commonsense_reasoning",
    "multi_step_reasoning",
)

DIFFICULTY_LEVELS = (
    "easy",
    "medium",
    "hard",
)

DATASET_PROVENANCE = {
    "generation_method": "procedural",
    "external_datasets_used": False,
    "external_teacher_models_used": False,
    "external_questions_copied": False,
    "generation_language": "en",
    "publication_status": "private",
}

# References --> ChatGPT
