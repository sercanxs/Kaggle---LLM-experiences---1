import importlib.util
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from inference import load_predictor
from inference.artifacts import sha256_file

AVAILABLE = all(importlib.util.find_spec(name) is not None
                for name in ("torch", "tokenizers"))


@unittest.skipUnless(AVAILABLE, "PyTorch and tokenizers are required.")
class PredictorTests(unittest.TestCase):
    """Use a tiny generated checkpoint to check loading and text generation."""

    def test_load_and_predict(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
        from model import GPTConfig, DecoderOnlyTransformer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            tokenizer.train_from_iterator(
                ["The answer is 42.", "A short English sentence."],
                trainers.BpeTrainer(
                    vocab_size=270,
                    special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
            tokenizer_path = root / "bpe_tokenizer.json"
            tokenizer.save(str(tokenizer_path))
            config = GPTConfig(
                vocab_size=tokenizer.get_vocab_size(), d_model=8, n_heads=2,
                n_layers=1, d_ff=16, dropout=0.0, max_len=16)
            model = DecoderOnlyTransformer(config)
            checkpoint = root / "latest_checkpoint.pt"
            torch.save({
                "model_state_dict": model.state_dict(), "model_config": asdict(config),
                "mode": "full", "tokenizer_sha256": sha256_file(tokenizer_path),
                "global_step": 7, "epoch": 1, "block_size": 8,
            }, checkpoint)

            with self.assertRaisesRegex(ValueError, "trusted"):
                load_predictor(checkpoint, tokenizer_path, device="cpu")
            predictor = load_predictor(checkpoint, tokenizer_path, device="cpu",
                                       trusted_checkpoint=True)
            self.assertEqual(predictor.global_step, 7)
            self.assertEqual(predictor.completed_epochs, 1)
            self.assertFalse(predictor.model.training)
            for name, parameter in predictor.model.state_dict().items():
                torch.testing.assert_close(parameter, model.state_dict()[name])
            result = predictor.predict("The answer is", max_new_tokens=3,
                                       min_new_tokens=3, temperature=0)
            self.assertEqual(result.generated_tokens, 3)
            self.assertEqual(result.prompt, "The answer is")

## References --> ChatGPT
