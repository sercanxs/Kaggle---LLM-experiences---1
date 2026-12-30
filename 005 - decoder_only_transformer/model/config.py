from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 512
    pad_id: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


def validate_model_config(config: GPTConfig) -> None:
    """Check dimensions before allocating model parameters."""
    if min(config.vocab_size, config.d_model, config.n_heads, config.n_layers,
           config.d_ff, config.max_len) <= 0:
        raise ValueError("Model dimensions must be positive.")
    if config.d_model % config.n_heads:
        raise ValueError("d_model must be divisible by n_heads.")
    if not 0 <= config.dropout < 1 or not 0 <= config.pad_id < config.vocab_size:
        raise ValueError("Invalid dropout or padding ID.")

## References --> ChatGPT
