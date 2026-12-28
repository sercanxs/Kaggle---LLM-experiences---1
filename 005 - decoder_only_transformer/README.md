# LLM from scratch — Tokenizer

Byte-level BPE tokenizer training with streamed Hugging Face datasets.

## Usage

Run from the repository root:

```bash
pip install -r requirements.txt
python -m scripts.train_tokenizer
```

Optional arguments: `--vocab-size`, `--total-bytes`, `--max-doc-bytes`, `--output`.
The default training budget is 60 MB of UTF-8 text and 32,000 vocabulary entries.
The SHA-256 filter excludes approximately 2% of documents; it does not export a validation dataset.
Dataset access requires internet. Dataset availability and licenses should be checked before training or redistribution.
