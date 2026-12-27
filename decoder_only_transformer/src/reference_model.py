"""
Decoder-only Transformer for Causal Language Modeling (CLM).

This notebook is the non-translation version:
- No encoder
- No cross-attention
- No src/tgt pair dataset
- Single text stream -> input_ids[:, :-1] predicts input_ids[:, 1:]
- Autoregressive generation from a prompt
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Config
# -----------------------------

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


# -----------------------------
# Masks
# -----------------------------

def make_pad_mask(tokens: Tensor, pad_id: int) -> Tensor:
    """
    tokens: [batch, seq]
    returns: [batch, 1, 1, seq]
    True means keep, False means mask.
    """
    return (tokens != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(size: int, device: torch.device) -> Tensor:
    """
    returns: [1, 1, size, size]
    True means current token can attend to previous/current tokens only.
    """
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


def make_decoder_mask(tokens: Tensor, pad_id: int) -> Tensor:
    """
    Combines padding mask and causal autoregressive mask.
    tokens: [batch, seq]
    returns: [batch, 1, seq, seq]
    """
    pad_mask = make_pad_mask(tokens, pad_id)
    causal_mask = make_causal_mask(tokens.size(1), tokens.device)
    return pad_mask & causal_mask


# -----------------------------
# Core layers
# -----------------------------

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x) * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: Tensor) -> Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}")
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout_p = dropout

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        x: [batch, seq, d_model]
        mask: [batch, 1, seq, seq], True means keep.
        """
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        if mask is None:
            raise ValueError("Attention mask is None! This would leak future tokens.")

        # Correct: True means token is allowed to attend
        attn_mask = mask 

        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_proj(x)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        # Pre-LN Transformer block
        x = x + self.dropout(self.self_attn(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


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

# References --> ChatGPT
