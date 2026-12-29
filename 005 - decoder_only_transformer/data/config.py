from dataclasses import dataclass
from pathlib import Path

# Source proportions are based on token counts, not document counts.
SOURCES = (
    ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", 40),
    ("openwebmath", "open-web-math/open-web-math", None, 25),
    ("cosmopedia", "HuggingFaceTB/cosmopedia-v2", "cosmopedia-v2", 20),
    ("tinystories", "roneneldan/TinyStories", None, 10),
    ("codeparrot", "codeparrot/codeparrot-clean-train", None, 5),
)

## References --> ChatGPT


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for bounded, source-specific token preparation."""

    tokenizer_path: Path
    output_dir: Path
    train_tokens: int = 10_000_000
    validation_tokens: int = 50_000
    shard_size: int = 10_000_000
    tokenize_batch_size: int = 64
    max_doc_bytes: int = 32_768
    vocab_size: int = 32_000
    eos_id: int = 2
    sources: tuple[tuple[str, str, str | None, int], ...] = SOURCES

    def __post_init__(self) -> None:
        """Reject invalid budgets and incompatible token formats."""
        object.__setattr__(self, "tokenizer_path", Path(self.tokenizer_path))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        if any(t <= 0 or t % 100 for t in (
            self.train_tokens, self.validation_tokens
        )):
            raise ValueError("Token budgets must be positive multiples of 100.")
        if self.shard_size <= 0 or self.tokenize_batch_size <= 0:
            raise ValueError("Shard size and batch size must be positive.")
        if self.max_doc_bytes < 4:
            raise ValueError("max_doc_bytes must be at least 4.")
        if not 4 <= self.vocab_size <= 65_536 or self.eos_id != 2:
            raise ValueError("Expected a uint16-compatible vocabulary and EOS ID 2.")
        names = [source[0] for source in self.sources]
        if len(set(names)) != len(names) or any(
            not name or name in (".", "..") or "/" in name or "\\" in name
            for name in names
        ):
            raise ValueError("Source names must be unique, safe directory names.")
        if sum(s[3] for s in self.sources) != 100 or any(
            s[3] <= 0 for s in self.sources
        ):
            raise ValueError("Source proportions must be positive and sum to 100.")

    def targets(self, percent: int) -> dict[str, int]:
        """Return exact training and validation quotas for one source."""
        return {
            "train": self.train_tokens * percent // 100,
            "validation": self.validation_tokens * percent // 100,
        }

    def settings(self, tokenizer_hash: str) -> dict:
        """Preserve the original notebook's manifest settings schema."""
        return {
            "train_tokens": self.train_tokens,
            "validation_tokens": self.validation_tokens,
            "shard_size": self.shard_size,
            "max_doc_bytes": self.max_doc_bytes,
            "tokenizer_sha256": tokenizer_hash,
            "sources": [list(source) for source in self.sources],
            "dtype": "<u2",
            "eos_id": self.eos_id,
            "vocab_size": self.vocab_size,
        }

## References --> ChatGPT


def make_config(
    tokenizer_path: str | Path,
    output_dir: str | Path,
    test_mode: bool = True,
) -> DatasetConfig:
    """Select the original smoke-test or full-run token budgets."""
    return DatasetConfig(
        tokenizer_path=Path(tokenizer_path),
        output_dir=Path(output_dir),
        train_tokens=10_000_000 if test_mode else 1_000_000_000,
        validation_tokens=50_000 if test_mode else 5_000_000,
    )

## References --> ChatGPT
