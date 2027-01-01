import hashlib
import json
from pathlib import Path


KAGGLE_ROOTS = (Path("/kaggle/input"), Path("/kaggle/working"))


def sha256_file(path: Path) -> str:
    """Verify artifact identity without loading the entire file into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

## References --> ChatGPT


def _discover(filename: str, roots: tuple[Path, ...]) -> list[Path]:
    """Find matching local artifacts, removing duplicate paths."""
    return sorted({
        path.resolve()
        for root in roots if root.is_dir()
        for path in root.rglob(filename)
        if path.is_file()
    })

## References --> ChatGPT


def read_backup_status(checkpoint_path: Path) -> dict | None:
    """Read checkpoint backup metadata when the Kaggle dataset includes it."""
    status_path = checkpoint_path.parent / "backup_status.json"
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return None

## References --> ChatGPT


def find_checkpoint(
    explicit_path: str | Path | None = None,
    expected_mode: str = "full",
    roots: tuple[Path, ...] = KAGGLE_ROOTS,
) -> Path:
    """Locate a checkpoint without silently selecting a different training mode."""
    if expected_mode not in ("full", "test"):
        raise ValueError("expected_mode must be 'full' or 'test'.")
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    candidates = _discover("latest_checkpoint.pt", roots)
    matches = []
    for path in candidates:
        status = read_backup_status(path)
        mode = status.get("mode") if status is not None else None
        if mode is None and path.parent.name in ("full", "test"):
            mode = path.parent.name
        if mode == expected_mode:
            matches.append(path)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {expected_mode} checkpoint; set CHECKPOINT_PATH explicitly. "
            f"Matching files: {matches}. All candidates: {candidates}"
        )
    return matches[0]

## References --> ChatGPT


def verify_backup(checkpoint_path: Path, expected_mode: str) -> dict | None:
    """Verify a remote backup's recorded mode, byte length and SHA-256."""
    status = read_backup_status(checkpoint_path)
    if status is None:
        return None
    if status.get("mode") != expected_mode or status.get("checkpoint_available") is not True:
        raise ValueError("Backup metadata does not match the selected mode.")
    if checkpoint_path.stat().st_size != status.get("checkpoint_size_bytes"):
        raise ValueError("Backup size does not match its metadata.")
    if sha256_file(checkpoint_path) != status.get("checkpoint_sha256"):
        raise ValueError("Backup checksum does not match its metadata.")
    return status

## References --> ChatGPT


def find_tokenizer(
    expected_sha256: str,
    explicit_path: str | Path | None = None,
    roots: tuple[Path, ...] = KAGGLE_ROOTS,
) -> Path:
    """Locate the exact BPE tokenizer used to train the checkpoint."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("Checkpoint must contain a valid tokenizer SHA-256.")
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {path}")
        if sha256_file(path) != expected_sha256:
            raise ValueError("Tokenizer is different from the training tokenizer.")
        return path

    candidates = _discover("bpe_tokenizer.json", roots)
    matches = [path for path in candidates if sha256_file(path) == expected_sha256]
    if not matches:
        raise RuntimeError(
            "The exact training tokenizer was not found. Attach the BPE notebook output "
            f"or specify TOKENIZER_PATH explicitly. Candidates: {candidates}"
        )
    # Multiple copies with the same fingerprint contain identical tokenizer bytes.
    return matches[0]

## References --> ChatGPT
