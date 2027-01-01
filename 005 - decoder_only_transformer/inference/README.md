# Decoder-only Transformer predictions

This component reuses the existing `model/GPTConfig`, `DecoderOnlyTransformer` and
`model/generation.py` implementation. It prepares no new data and performs no training.

## Kaggle

1. Copy the delivered files into the existing project root on GitHub.
2. Open the prediction notebook, enable Internet for the sparse checkout, and select CPU or GPU.
3. Use Add Input to attach your own private checkpoint dataset (or the pretraining notebook output).
4. Attach the original BPE tokenizer notebook output. The full prepared dataset is not required.
5. Select the checkpoint mode and run the cells. Set explicit artifact paths if discovery is ambiguous.

The default mode is `full`; use `test` only when deliberately evaluating the smoke-test checkpoint.
The notebook displays the loaded step and completed epoch count. A full-mode checkpoint may still
represent a partially trained epoch. A matching tokenizer SHA-256 and strict weight loading are
required. Legacy loading is disabled by default. Only use checkpoints created by yourself or from
another genuinely trusted source: the full training checkpoint contains Python/NumPy serialized
state. It is deserialized on CPU, after which the optimizer and training states are released.

## Command-line inference

```bash
pip install -r requirements-inference.txt
python -m scripts.predict --checkpoint artifacts/checkpoints/full/latest_checkpoint.pt \
  --tokenizer artifacts/bpe_tokenizer.json --trust-checkpoint \
  --prompt "The capital of France is"
```

Choose `--temperature 0` for greedy decoding, or use positive temperature with top-k sampling.
The model is a base causal language model, not an instruction-tuned assistant. Prompts are
English text prefixes. Generation stops at EOS (after the minimum token limit) or the maximum
new-token limit. The existing generation function uses a rolling model context of 512 tokens;
the training blocks were 128 tokens. Quality can be limited beyond the trained context.
No checkpoints, training dataset shards or generated results are saved automatically.

## Tests

```bash
python -m unittest discover -s tests -p 'test_inference*.py' -v
```
