import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .checkpoint import validate_checkpoint


def sha256_file(path: Path) -> str:
    """Fingerprint a checkpoint without reading it all into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

## References --> ChatGPT


class KaggleCheckpointBackup:
    """Optional private Kaggle dataset backup and verified restoration."""

    def __init__(self, api, username: str, slug: str, title: str,
                 test_mode: bool) -> None:
        self.api = api
        self.dataset_id = f"{username}/{slug}" + ("-test" if test_mode else "")
        self.title = title + ("-Test" if test_mode else "")
        self.mode = "test" if test_mode else "full"

    def exists(self) -> bool:
        """Check the authenticated user's dataset list for an exact ID."""
        page = 1
        while True:
            datasets = self.api.dataset_list(mine=True, page=page)
            if not datasets:
                return False
            if any(dataset.ref == self.dataset_id for dataset in datasets):
                return True
            page += 1

    def backup(self, checkpoint_path: Path, global_step: int) -> bool:
        """Upload one local checkpoint per version; never delete old versions."""
        try:
            status = {
                "mode": self.mode,
                "global_step": global_step,
                "checkpoint_available": True,
                "checkpoint_size_bytes": checkpoint_path.stat().st_size,
                "checkpoint_sha256": sha256_file(checkpoint_path),
            }
            # Keep upload staging outside the persistent checkpoint folder.
            with tempfile.TemporaryDirectory() as name:
                folder = Path(name)
                descriptor = {
                    "title": self.title, "id": self.dataset_id,
                    "licenses": [{"name": "other"}],
                }
                (folder / "dataset-metadata.json").write_text(
                    json.dumps(descriptor, indent=2), encoding="utf-8")
                (folder / "backup_status.json").write_text(
                    json.dumps(status, indent=2), encoding="utf-8")
                shutil.copy2(checkpoint_path, folder / "latest_checkpoint.pt")
                if self.exists():
                    response = self.api.dataset_create_version(
                        folder=str(folder), version_notes=f"Checkpoint at step {global_step:,}",
                        quiet=True, convert_to_csv=False, delete_old_versions=False)
                else:
                    response = self.api.dataset_create_new(
                        folder=str(folder), public=False, quiet=True, convert_to_csv=False)
                if (response is None or getattr(response, "status", None) != "Ok"
                        or getattr(response, "error", None)):
                    raise RuntimeError("Kaggle did not acknowledge the checkpoint upload.")
            print(f"Remote backup accepted at step {global_step:,}: {self.dataset_id}")
            return True
        except Exception as error:
            print(f"Remote backup failed ({type(error).__name__}); local checkpoint preserved.")
            return False

    def restore(self, path: Path, identity: dict, allow_legacy: bool = False) -> bool:
        """Verify a trusted checkpoint backup before atomically restoring it."""
        import torch

        if path.is_file():
            print("Local checkpoint exists; remote restoration skipped.")
            return False
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            self.api.dataset_download_files(
                dataset=self.dataset_id, path=str(folder), force=True, quiet=False, unzip=True)
            status = json.loads((folder / "backup_status.json").read_text())
            source = folder / "latest_checkpoint.pt"
            if status["mode"] != self.mode or not status["checkpoint_available"]:
                raise ValueError("Remote checkpoint mode or availability mismatch.")
            if (source.stat().st_size != status["checkpoint_size_bytes"]
                    or sha256_file(source) != status["checkpoint_sha256"]):
                raise ValueError("Remote checkpoint integrity verification failed.")
            # Only restore backups from your own trusted Kaggle dataset.
            payload = torch.load(source, map_location="cpu", weights_only=False)
            validate_checkpoint(payload, identity, allow_legacy)
            if payload["global_step"] != status["global_step"]:
                raise ValueError("Remote checkpoint step mismatch.")
            del payload
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".restore.tmp")
            try:
                shutil.copy2(source, temp)
                if sha256_file(temp) != status["checkpoint_sha256"]:
                    raise ValueError("Local checkpoint copy failed integrity verification.")
                temp.replace(path)
            finally:
                if temp.exists():
                    temp.unlink()
        print(f"Remote checkpoint restored: {path}")
        return True

## References --> ChatGPT
