import hashlib
from collections.abc import Iterable, Iterator


def document_split(raw: bytes) -> str:
    """Assign a complete document to the same hash bucket as BPE training."""
    bucket = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 100
    return "validation" if bucket < 2 else "train"

## References --> ChatGPT


def iter_chunks(raw: bytes, max_doc_bytes: int) -> Iterator[str]:
    """Split UTF-8 text without cutting a multibyte character."""
    if max_doc_bytes < 4:
        raise ValueError("max_doc_bytes must be at least 4.")
    start = 0
    while start < len(raw):
        end = min(start + max_doc_bytes, len(raw))
        while end < len(raw) and raw[end] & 0xC0 == 0x80:
            end -= 1
        yield raw[start:end].decode("utf-8")
        start = end

## References --> ChatGPT


def iter_batches(
    rows: Iterable[dict],
    batch_size: int,
    max_doc_bytes: int,
) -> Iterator[list[tuple[str, str]]]:
    """Stream bounded batches while preserving document-level split membership."""
    batch = []
    for row in rows:
        if not any(key in row for key in ("text", "content", "code")):
            raise ValueError(f"Unsupported columns: {list(row)}")
        text = row.get("text") or row.get("content") or row.get("code")
        if not isinstance(text, str) or not text.strip():
            continue

        # Hash the full document before chunking. Preserve code indentation.
        raw = text.encode("utf-8")
        split = document_split(raw)
        for chunk in iter_chunks(raw, max_doc_bytes):
            batch.append((split, chunk))
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch

## References --> ChatGPT


def load_source(repo: str, config: str | None):
    """Open a Hugging Face training split without materializing the dataset."""
    from datasets import load_dataset

    return load_dataset(repo, config, split="train", streaming=True)

## References --> ChatGPT
