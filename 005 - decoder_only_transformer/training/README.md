# Decoder-only Transformer pretraining

Add the contents of this package to the existing project root. The earlier
`tokenizer/` and `data/` packages are not replaced.

## Model

The original architecture is preserved: 32,000 tokens, width 512, 8 attention heads,
8 pre-LayerNorm decoder blocks, 2,048 feed-forward units, GELU, sinusoidal positions,
dropout 0.1, maximum sequence length 512, and tied input/output embeddings.
Training uses 128-token context blocks and a global batch size of 128, AdamW,
the original inverse-square-root warmup schedule (1,000 warmup steps at batch
size 128), FP16 AMP on CUDA, and token-weighted per-GPU cross entropy.
The default model has 41,604,096 trainable parameters.

## Kaggle

Attach the previously prepared full dataset output using Add Input. It must contain
`dataset/metadata.json`, `dataset/bpe_tokenizer.json` and the train/validation shards.
The notebook detects a single attached full dataset or accepts an explicit path.
Enable Internet, select GPU (two T4s matches the original experiment), and run
the notebook in smoke-test mode first. Set `TEST_MODE = False` for full pretraining.
The smoke test processes 100 additional batches per session and validates using the
full validation split, just as the original notebook does.

The pipeline loads the original uint16 arrays into RAM by default (about 1.872 GiB
for the full dataset). Set `LOAD_INTO_RAM = False` to use memory mapping instead.

## Local training

```bash
pip install -r requirements-training.txt
python -m scripts.train_model --dataset artifacts/dataset
python -m scripts.train_model --dataset artifacts/dataset --full
```

The smoke and full runs use separate checkpoint directories. GPU is strongly
recommended. The CLI does not require Kaggle credentials.

## Checkpoints and disk management

Only one rolling `latest_checkpoint.pt` is retained locally; the temporary file
is replaced atomically. It contains weights, optimizer, scheduler, GradScaler,
training position, accumulated losses, history and RNG states. No duplicate
weights file is produced. Save the completed Kaggle output before ending a session.
Use your own trusted checkpoints only.

Remote Kaggle backups and remote restoration are optional and disabled by default.
Enable them in the notebook only after verifying that your backup dataset is private
and that you intend to update that dataset. The notebook uses the original dataset ID
and a separate -test ID, retrieves the API token from Kaggle Secrets, and never writes
credentials to GitHub. Remote versioning retains old versions; it may therefore consume
more storage. The pipeline never deletes existing remote versions. If backup fails,
the local checkpoint remains available.

Original checkpoints are structurally compatible, but older versions lack the
manifest fingerprint, model configuration and mode fields. Only set
`ALLOW_LEGACY_CHECKPOINT = True` after independently verifying that the original
training dataset, tokenizer, model configuration and run mode are identical.
A matching tokenizer alone does not prove that two datasets contain identical tokens.
New checkpoints record manifest identity (not a content checksum of every shard).
No claim of bitwise-identical execution across different hardware or PyTorch versions
is made. Resume from a trusted local checkpoint or use the explicit remote restoration
option. A checkpoint that has completed the configured number of epochs will not
restart training automatically.

## Optional diagnostics

Forward loss verification, embedding initialization diagnostics, batch-size throughput
benchmarks, and FP32/FP16 gradient equivalence tests are included. The latter three
are disabled by default; they allocate temporary models and can consume GPU memory.
The included tests target a tiny model and local fixture data; run them with
`python -m unittest discover -s tests -p 'test_transformer*.py' -v`.
