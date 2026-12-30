import torch
from torch import Tensor, nn

from .config import GPTConfig
from .layers import TokenEmbedding, SinusoidalPositionalEncoding, DecoderBlock
from .masks import make_decoder_mask


class DecoderOnlyTransformer(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(config.d_model, config.dropout, config.max_len)
        self.blocks = nn.ModuleList([
            DecoderBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Common GPT-style weight tying
        self.lm_head.weight = self.token_embedding.embedding.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        """
        input_ids: [batch, seq]
        returns logits: [batch, seq, vocab_size]
        """
        mask = make_decoder_mask(input_ids, self.config.pad_id)
        x = self.token_embedding(input_ids)
        x = self.positional_encoding(x)
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_norm(x)
        return self.lm_head(x)

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


def initialize_model(config: GPTConfig, device: torch.device) -> DecoderOnlyTransformer:
    """Apply the original tied-embedding initialization."""
    from .config import validate_model_config

    validate_model_config(config)
    model = DecoderOnlyTransformer(config).to(device)
    with torch.no_grad():
        nn.init.normal_(model.token_embedding.embedding.weight, mean=0.0, std=0.02)
        model.token_embedding.embedding.weight[config.pad_id].zero_()
    if model.token_embedding.embedding.weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise RuntimeError("Embedding and language-model head must share weights.")
    return model

## References --> ChatGPT
