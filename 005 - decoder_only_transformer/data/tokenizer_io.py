import hashlib
from pathlib import Path

from .config import DatasetConfig


def resolve_tokenizer(explicit_path: str | Path | None = None) -> Path:
    """Locate the exact previously trained tokenizer in Kaggle."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {path}")
        return path

    matches = sorted(Path("/kaggle/input").rglob("bpe_tokenizer.json"))
    working = Path("/kaggle/working/bpe_tokenizer.json")
    if working.is_file():
        matches.append(working)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one tokenizer; set TOKENIZER_PATH explicitly. "
            f"Found: {matches}"
        )
    return matches[0]

## References --> ChatGPT


def load_tokenizer(config: DatasetConfig):
    """Load the original vocabulary and return its exact file fingerprint."""
    from tokenizers import Tokenizer

    # Hash and load the same bytes to ensure consistent tokenizer identity.
    raw = config.tokenizer_path.read_bytes()
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match the configuration.")
    special_ids = [
        tokenizer.token_to_id(token)
        for token in ("[PAD]", "[BOS]", "[EOS]", "[UNK]")
    ]
    if special_ids != [0, 1, 2, 3]:
        raise ValueError(f"Unexpected special token IDs: {special_ids}")
    return tokenizer, hashlib.sha256(raw).hexdigest()

## References --> ChatGPT
