import json
import tempfile
import unittest
from pathlib import Path

from inference.artifacts import (
    find_checkpoint, find_tokenizer, sha256_file, verify_backup
)


class ArtifactTests(unittest.TestCase):
    def test_checkpoint_mode_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = root / "checkpoints/full/latest_checkpoint.pt"
            test = root / "checkpoints/test/latest_checkpoint.pt"
            for path in (full, test):
                path.parent.mkdir(parents=True)
                path.write_bytes(b"fixture")
            self.assertEqual(find_checkpoint(roots=(root,)), full)
            self.assertEqual(find_checkpoint(expected_mode="test", roots=(root,)), test)
            remote = root / "private_backup/latest_checkpoint.pt"
            remote.parent.mkdir()
            remote.write_bytes(b"remote fixture")
            (remote.parent / "backup_status.json").write_text(
                json.dumps({"mode": "full"}))
            with self.assertRaisesRegex(RuntimeError, "Expected one full checkpoint"):
                find_checkpoint(roots=(root,))
            self.assertEqual(find_checkpoint(explicit_path=remote), remote)

    def test_verified_backup_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest_checkpoint.pt"
            path.write_bytes(b"checkpoint")
            metadata = {
                "mode": "full", "checkpoint_available": True, "global_step": 100,
                "checkpoint_size_bytes": path.stat().st_size,
                "checkpoint_sha256": sha256_file(path),
            }
            (path.parent / "backup_status.json").write_text(json.dumps(metadata))
            self.assertEqual(verify_backup(path, "full"), metadata)
            with self.assertRaisesRegex(ValueError, "mode"):
                verify_backup(path, "test")
            path.write_bytes(b"checkpoinx")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_backup(path, "full")

    def test_tokenizer_exact_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "original/bpe_tokenizer.json"
            second = root / "other/bpe_tokenizer.json"
            for path in (first, second):
                path.parent.mkdir()
            first.write_bytes(b'{"vocab": "original"}')
            second.write_bytes(b'{"vocab": "other"}')
            fingerprint = sha256_file(first)
            self.assertEqual(find_tokenizer(fingerprint, roots=(root,)), first)
            with self.assertRaisesRegex(ValueError, "different"):
                find_tokenizer(fingerprint, explicit_path=second)
            second.write_bytes(first.read_bytes())
            self.assertEqual(sha256_file(find_tokenizer(fingerprint, roots=(root,))), fingerprint)
            first.unlink()
            second.unlink()
            with self.assertRaisesRegex(RuntimeError, "exact training tokenizer"):
                find_tokenizer(fingerprint, roots=(root,))

## References --> ChatGPT
