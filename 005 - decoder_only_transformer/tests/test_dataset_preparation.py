import hashlib
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from data import DatasetConfig, make_config, prepare_dataset, validate_dataset
from data.corpus import document_split, iter_batches, iter_chunks
from data.shards import ShardWriter


class DatasetPreparationTests(unittest.TestCase):
    """Exercise deterministic splitting, disk writes, and source checkpoints."""

    def test_original_budgets(self):
        smoke = make_config("tokenizer.json", "test")
        full = make_config("tokenizer.json", "full", test_mode=False)
        self.assertEqual((smoke.train_tokens, smoke.validation_tokens), (10_000_000, 50_000))
        self.assertEqual((full.train_tokens, full.validation_tokens), (1_000_000_000, 5_000_000))
        self.assertEqual(full.targets(40), {"train": 400_000_000, "validation": 2_000_000})

    def test_hash_and_utf8_boundaries(self):
        text = "    Return the value π and temperature 25°C. 😀\n"
        raw = text.encode("utf-8")
        expected = (
            "validation"
            if int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 100 < 2
            else "train"
        )
        self.assertEqual(document_split(raw), expected)
        chunks = list(iter_chunks(raw, 7))
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk.encode("utf-8")) <= 7 for chunk in chunks))
        batches = list(iter_batches([{"code": text}], 2, 7))
        self.assertTrue(all(len(batch) <= 2 for batch in batches))
        self.assertTrue(all(split == expected for batch in batches for split, _ in batch))
        self.assertEqual("".join(chunk for batch in batches for _, chunk in batch), text)

    def test_shard_boundaries_and_dtype(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            writer = ShardWriter(root / "train" / "source", root, 7, 3)
            writer.append([1, 2])
            writer.append([3, 4, 5, 6, 7, 8])
            self.assertEqual(writer.count, 7)
            self.assertEqual([Path(f).name for f in writer.files],
                             ["shard_00000.bin", "shard_00001.bin", "shard_00002.bin"])
            ids = np.concatenate([np.fromfile(root / f, dtype="<u2") for f in writer.files])
            self.assertEqual(ids.tolist(), [1, 2, 3, 4, 5, 6, 7])

    def test_pipeline_resume_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokenizer_path = root / "tokenizer.json"
            tokenizer_path.write_text('{"offline_fixture": true}')
            fingerprint = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
            config = DatasetConfig(
                tokenizer_path, root / "dataset",
                train_tokens=100, validation_tokens=100, shard_size=30,
                tokenize_batch_size=4, max_doc_bytes=64,
                sources=(("first", "fixture/first", None, 50),
                         ("second", "fixture/second", None, 50)),
            )
            # Generate enough documents from each deterministic split.
            by_split = {"train": [], "validation": []}
            i = 0
            while min(map(len, by_split.values())) < 20:
                text = f"English example document {i}"
                split = document_split(text.encode())
                if len(by_split[split]) < 20:
                    by_split[split].append({"text": text})
                i += 1
            rows = by_split["train"] + by_split["validation"]
            tokenizer = Mock()
            tokenizer.encode_batch.side_effect = lambda texts, **kwargs: [
                SimpleNamespace(ids=[10, 11, 12, 13]) for _ in texts
            ]
            progress = Mock()
            with (
                patch("data.pipeline.load_tokenizer", return_value=(tokenizer, fingerprint)),
                patch("data.pipeline.progress_bar", return_value=nullcontext(progress)),
                patch("data.pipeline.load_source", side_effect=[rows, RuntimeError("interrupted")]),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    prepare_dataset(config)

            state = json.loads((config.output_dir / "progress.json").read_text())
            self.assertEqual(set(state["completed"]), {"first"})
            self.assertFalse((config.output_dir / "metadata.json").exists())
            with (
                patch("data.pipeline.load_tokenizer", return_value=(tokenizer, fingerprint)),
                patch("data.pipeline.progress_bar", return_value=nullcontext(progress)),
                patch("data.pipeline.load_source", return_value=rows) as loader,
            ):
                metadata = prepare_dataset(config)
                loader.assert_called_once_with("fixture/second", None)
                loader.reset_mock()
                self.assertEqual(prepare_dataset(config), metadata)
                loader.assert_not_called()

            self.assertEqual(metadata["totals"], {"train": 100, "validation": 100})
            self.assertEqual(metadata["settings"]["tokenizer_sha256"], fingerprint)
            self.assertEqual(validate_dataset(config), metadata)
            source = metadata["sources"]["first"]["train"]
            last = config.output_dir / source["files"][-1]
            self.assertEqual(np.fromfile(last, dtype="<u2")[-1], 2)
            last.write_bytes(b"\0")
            with self.assertRaisesRegex(ValueError, "Invalid shard size"):
                validate_dataset(config)

## References --> ChatGPT
