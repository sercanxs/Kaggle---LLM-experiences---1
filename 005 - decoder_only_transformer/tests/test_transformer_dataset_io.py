import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.config import TrainingConfig
from training.dataset_io import find_dataset, load_prepared_data


class PreparedDatasetTests(unittest.TestCase):
    """Run manifest and uint16-shard tests without PyTorch."""

    def make_fixture(self, root: Path) -> Path:
        tokenizer = root / "bpe_tokenizer.json"
        tokenizer.write_text('{"fixture": true}')
        splits = {}
        for split in ("train", "validation"):
            path = root / split / "fixture" / "shard_00000.bin"
            path.parent.mkdir(parents=True)
            np.array([1, 2, 3, 4, 5], dtype="<u2").tofile(path)
            splits[split] = {"tokens": 5, "files": [path.relative_to(root).as_posix()]}
        metadata = {
            "settings": {"dtype": "<u2", "vocab_size": 32000, "eos_id": 2, "shard_size": 10,
                         "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()},
            "totals": {"train": 5, "validation": 5},
            "sources": {"fixture": splits},
        }
        (root / "metadata.json").write_text(json.dumps(metadata))
        return tokenizer

    def test_ram_and_memmap_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            self.assertEqual(find_dataset(root), root)
            ram = load_prepared_data(root)
            mapped = load_prepared_data(root, load_into_ram=False)
            self.assertEqual(ram.train_shards[0].tolist(), [1, 2, 3, 4, 5])
            self.assertIsInstance(mapped.valid_shards[0], np.memmap)
            self.assertEqual(ram.manifest_hash, mapped.manifest_hash)

    def test_reject_invalid_tokenizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = self.make_fixture(root)
            tokenizer.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_prepared_data(root)

    def test_reject_invalid_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            (root / "train/fixture/shard_00000.bin").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "shard size"):
                load_prepared_data(root)

    def test_original_training_modes(self):
        smoke = TrainingConfig(Path("dataset"), Path("test"))
        full = TrainingConfig(Path("dataset"), Path("full"), test_mode=False)
        self.assertEqual((smoke.checkpoint_every, smoke.log_every, smoke.test_max_steps),
                         (50, 10, 100))
        self.assertEqual((full.checkpoint_every, full.validate_every, full.test_max_steps),
                         (5000, 5000, None))

## References --> ChatGPT
