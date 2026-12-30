import torch
from torch import Tensor


def make_pad_mask(tokens: Tensor, pad_id: int) -> Tensor:
    """
    tokens: [batch, seq]
    returns: [batch, 1, 1, seq]
    True means keep, False means mask.
    """
    return (tokens != pad_id).unsqueeze(1).unsqueeze(2)

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


def make_causal_mask(size: int, device: torch.device) -> Tensor:
    """
    returns: [1, 1, size, size]
    True means current token can attend to previous/current tokens only.
    """
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


def make_decoder_mask(tokens: Tensor, pad_id: int) -> Tensor:
    """
    Combines padding mask and causal autoregressive mask.
    tokens: [batch, seq]
    returns: [batch, 1, seq, seq]
    """
    pad_mask = make_pad_mask(tokens, pad_id)
    causal_mask = make_causal_mask(tokens.size(1), tokens.device)
    return pad_mask & causal_mask

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT
