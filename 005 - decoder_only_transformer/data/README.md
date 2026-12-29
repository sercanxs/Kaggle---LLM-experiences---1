# Dataset preparation

Prepare source-specific, little-endian uint16 token shards for an English-focused decoder-only Transformer. Use the exact previously trained BPE tokenizer, without retraining it.

## Use

Copy the contents of this package into the existing project root, alongside the tokenizer module. Install the dataset dependencies:

```bash
pip install -r requirements-dataset.txt
```

Smoke test (10M training and 50K validation tokens):

```bash
python -m scripts.prepare_dataset --tokenizer artifacts/bpe_tokenizer.json
```

Full run (1B training and 5M validation tokens):

```bash
python -m scripts.prepare_dataset --tokenizer artifacts/bpe_tokenizer.json --full
```

Use the Kaggle notebook in `notebooks/` to run interactively. Enable Internet, use CPU, and attach the saved BPE notebook output as an input or supply the exact tokenizer path. A separate output directory is required for different settings. Only completed sources are checkpointed; an interrupted source is rebuilt on rerun. A fresh Kaggle session may not retain the checkpoint.

## Output

```text
dataset/
├── bpe_tokenizer.json
├── progress.json
├── metadata.json
├── train/
│   └── <source>/shard_00000.bin
└── validation/
    └── <source>/shard_00000.bin
```

The original source ratios, SHA-256 full-document split (buckets 0–1 for validation), EOS-per-chunk handling, 10M-token shard size, and manifest schema are preserved. Each token occupies two bytes; full token files require 2.01 GB (about 1.87 GiB). More disk space is needed for the tokenizer, metadata, downloads and temporary files. Exact duplicates share a split, but near-duplicates are not removed. The source order and tokenizer must remain consistent when restarting. Dataset availability, licenses and source revisions require independent review.

The training loader should read shards with `np.memmap(path, dtype="<u2", mode="r")`, shuffle or interleave sources, and exclude validation shards from training. Verify the tokenizer hash against the manifest before model training.

## Offline tests

```bash
python -m unittest discover -s tests -v
```

The tests use small generated examples and mocked streaming/tokenization; they do not download the real datasets.
