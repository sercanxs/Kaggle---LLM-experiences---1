import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import find_checkpoint, find_tokenizer, verify_backup

if TYPE_CHECKING:
    from tokenizers import Tokenizer
    from model import DecoderOnlyTransformer


@dataclass
class Prediction:
    """A generated continuation and its token-level performance statistics."""

    prompt: str
    text: str
    continuation: str
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float
    stopped_on_eos: bool

    @property
    def tokens_per_second(self) -> float:
        return self.generated_tokens / max(self.elapsed_seconds, 1e-8)

## References --> ChatGPT


@dataclass
class Predictor:
    """Ready-to-use decoder-only model and its verified training tokenizer."""

    model: "DecoderOnlyTransformer"
    tokenizer: "Tokenizer"
    checkpoint_path: Path
    tokenizer_path: Path
    global_step: int
    completed_epochs: int
    mode: str
    block_size: int | None

    def predict(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.9,
        top_k: int | None = 50,
        min_new_tokens: int = 10,
    ) -> Prediction:
        """Generate one continuation using the existing autoregressive sampler."""
        import torch
        from model import generate

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must contain non-empty text.")
        if not 0 <= min_new_tokens <= max_new_tokens or max_new_tokens <= 0:
            raise ValueError("Choose 0 <= min_new_tokens <= max_new_tokens and max_new_tokens > 0.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and non-negative.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive or None.")

        # Training used plain BPE tokens and appended EOS to document chunks.
        # Do not append EOS or BOS to an unfinished inference prompt.
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not input_ids:
            raise ValueError("The prompt produced no tokens.")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        bos_id = self.tokenizer.token_to_id("[BOS]")
        eos_id = self.tokenizer.token_to_id("[EOS]")
        device = next(self.model.parameters()).device

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()

        # Reuse the project's causal generation function and tied model weights.
        output = generate(
            self.model,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            temperature=temperature,
            top_k=top_k,
            min_new_tokens=min_new_tokens,
            ban_token_ids=[pad_id, bos_id],
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        all_ids = output[0].tolist()
        new_ids = all_ids[len(input_ids):]

        return Prediction(
            prompt=prompt,
            text=self.tokenizer.decode(all_ids, skip_special_tokens=True),
            continuation=self.tokenizer.decode(new_ids, skip_special_tokens=True),
            prompt_tokens=len(input_ids),
            generated_tokens=len(new_ids),
            elapsed_seconds=elapsed,
            stopped_on_eos=bool(new_ids and new_ids[-1] == eos_id),
        )

## References --> ChatGPT


def load_predictor(
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    expected_mode: str = "full",
    device: str | None = None,
    *,
    trusted_checkpoint: bool = False,
    allow_legacy_checkpoint: bool = False,
) -> Predictor:
    """Load model weights only for inference from a trusted project checkpoint."""
    import torch
    from tokenizers import Tokenizer
    from model import GPTConfig, DecoderOnlyTransformer
    from model.config import validate_model_config

    if not trusted_checkpoint:
        raise ValueError("Only enable trusted_checkpoint for your own trusted checkpoint file.")

    checkpoint_path = find_checkpoint(checkpoint_path, expected_mode)
    status = verify_backup(checkpoint_path, expected_mode)

    # Our training checkpoint contains NumPy/Python RNG and optimizer states.
    # Full deserialization is required; never load an untrusted pickle checkpoint.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Expected a full project training checkpoint.")

    saved_mode = payload.get("mode")
    if saved_mode is None and not allow_legacy_checkpoint:
        raise ValueError("Legacy checkpoint has no mode. Verify it and explicitly allow legacy loading.")
    if saved_mode is not None and saved_mode != expected_mode:
        raise ValueError(f"Checkpoint mode {saved_mode!r} does not match {expected_mode!r}.")
    global_step = int(payload.get("global_step", 0))
    completed_epochs = int(payload.get("epoch", 0))
    if status is not None and global_step != status.get("global_step"):
        raise ValueError("Checkpoint step differs from its backup metadata.")

    # Select the tokenizer by exact fingerprint, not its vocabulary size alone.
    tokenizer_path = find_tokenizer(payload.get("tokenizer_sha256"), tokenizer_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()

    saved_config = payload.get("model_config")
    if saved_config is None:
        if not allow_legacy_checkpoint:
            raise ValueError("Legacy checkpoint has no model_config.")
        # Only use this fallback for the original 41.6M-parameter model.
        config = GPTConfig(vocab_size=32000)
    else:
        config = GPTConfig(**saved_config)
    validate_model_config(config)

    special_ids = tuple(tokenizer.token_to_id(token) for token in ("[PAD]", "[BOS]", "[EOS]", "[UNK]"))
    if special_ids != (0, 1, 2, 3) or tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary or special token IDs are incompatible.")
    if config.pad_id != special_ids[0]:
        raise ValueError("Model PAD ID does not match the tokenizer.")

    # Strictly load the existing checkpoint; do not call the training initializer.
    # Keep optimizer and RNG state on CPU, then release the payload.
    model = DecoderOnlyTransformer(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    block_size = payload.get("block_size")
    del payload

    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(selected_device).eval()
    if model.token_embedding.embedding.weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise RuntimeError("Weight tying was not preserved.")

    return Predictor(
        model=model,
        tokenizer=tokenizer,
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        global_step=global_step,
        completed_epochs=completed_epochs,
        mode=saved_mode or expected_mode,
        block_size=block_size,
    )

## References --> ChatGPT
