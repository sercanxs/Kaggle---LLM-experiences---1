import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR


def make_optimizer_and_scheduler(model: nn.Module, d_model: int, warmup_steps: int = 4000, lr_factor: float = 1.0):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        step = max(step, 1)
        return lr_factor * (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


def scaled_warmup(batch_size: int) -> tuple[int, float]:
    """Preserve the original approximate warmup token budget and peak LR."""
    warmup_steps = max(1, round(4000 * 32 / batch_size))
    lr_factor = (warmup_steps / 4000) ** 0.5
    return warmup_steps, lr_factor

## References --> ChatGPT
