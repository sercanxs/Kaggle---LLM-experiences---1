from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from .transformer import DecoderOnlyTransformer


@torch.no_grad()
def generate(
    model: DecoderOnlyTransformer,
    input_ids: list[int] | Tensor,
    max_new_tokens: int,
    eos_id: Optional[int] = None,
    temperature: float = 0.9,
    top_k: Optional[int] = 50,
    min_new_tokens: int = 10,
    ban_token_ids: Optional[list[int]] = None,
) -> Tensor:
    """
    Autoregressive generation.

    min_new_tokens prevents the model from ending immediately with EOS.
    ban_token_ids is useful for blocking PAD/BOS during generation.
    """
    model.eval()
    device = next(model.parameters()).device

    if isinstance(input_ids, list):
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    else:
        input_ids = input_ids.to(device)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

    ban_token_ids = [] if ban_token_ids is None else ban_token_ids

    for step in range(max_new_tokens):
        context = input_ids[:, -model.config.max_len:]
        logits = model(context)[:, -1, :]

        for token_id in ban_token_ids:
            if token_id is not None and 0 <= token_id < logits.size(-1):
                logits[:, token_id] = -float("inf")

        # Do not allow EOS immediately; otherwise title prompts often end at once.
        if eos_id is not None and step < min_new_tokens:
            logits[:, eos_id] = -float("inf")

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_id], dim=1)
        if eos_id is not None and step >= min_new_tokens and torch.all(next_id.squeeze(1) == eos_id):
            break

    return input_ids

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT
