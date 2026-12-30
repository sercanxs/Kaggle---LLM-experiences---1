import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

TORCH_INSTALLED = importlib.util.find_spec("torch") is not None

if TORCH_INSTALLED:
    import torch
    from model import GPTConfig, initialize_model
    from training.checkpoint import TrainingState, load_checkpoint, save_checkpoint
    from training.dataset import CLMBlockDataset, ResumableBatchSampler
    from training.loss import PerGPULossWrapper
    from training.optim import make_optimizer_and_scheduler, scaled_warmup


@unittest.skipUnless(TORCH_INSTALLED, "PyTorch is required for model tests.")
class TransformerCoreTests(unittest.TestCase):
    """Run tiny CPU tests without downloading any training data."""

    def model(self):
        config = GPTConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2,
                           d_ff=32, dropout=0.0, max_len=8)
        return initialize_model(config, torch.device("cpu"))

    def test_causal_attention_and_tying(self):
        torch.manual_seed(42)
        model = self.model().eval()
        x = torch.tensor([[1, 4, 5, 6]])
        changed = torch.tensor([[1, 4, 5, 7]])
        with torch.no_grad():
            first, second = model(x), model(changed)
        self.assertEqual(tuple(first.shape), (1, 4, 32))
        torch.testing.assert_close(first[:, :-1], second[:, :-1])
        self.assertIs(model.token_embedding.embedding.weight, model.lm_head.weight)

    def test_clm_block_and_sampler_resume(self):
        dataset = CLMBlockDataset([np.arange(13, dtype="<u2")], block_size=4)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[1]["input_ids"].tolist(), [4, 5, 6, 7, 8])
        initial = list(ResumableBatchSampler(17, 4, 0))
        resumed = list(ResumableBatchSampler(17, 4, 0, start_batch=2))
        self.assertEqual(initial[2:], resumed)

    def test_per_device_loss_and_gradients(self):
        model = self.model().eval()
        x = torch.tensor([[1, 4, 5], [1, 5, 6]])
        y = torch.tensor([[4, 5, 2], [5, 6, 0]])
        logits = model(x)
        expected = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 32), y.reshape(-1), ignore_index=0)
        expected.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        sums, counts = PerGPULossWrapper(model, 0)(x, y)
        actual = sums.sum() / counts.sum()
        actual.backward()
        self.assertEqual(counts.sum().item(), 5)
        torch.testing.assert_close(expected, actual)
        for grad, parameter in zip(grads, model.parameters()):
            torch.testing.assert_close(grad, parameter.grad)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest_checkpoint.pt"
            model = self.model()
            optimizer, scheduler = make_optimizer_and_scheduler(model, model.config.d_model, 4)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            identity = {"batch_size": 2, "block_size": 4, "train_blocks": 3,
                        "tokenizer_sha256": "fixture", "dataset_manifest_sha256": "manifest",
                        "model_config": {"vocab_size": 32}, "mode": "test"}
            state = TrainingState(global_step=5, optimizer_step=5, next_batch=1)
            save_checkpoint(path, state, identity, model, optimizer, scheduler, scaler)
            restored = self.model()
            new_optimizer, new_scheduler = make_optimizer_and_scheduler(restored, restored.config.d_model, 4)
            result = load_checkpoint(path, identity, restored, new_optimizer, new_scheduler, scaler)
            self.assertEqual(result.global_step, 5)
            for p, q in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(p, q)
            self.assertEqual(scaled_warmup(128), (1000, 0.5))

## References --> ChatGPT
