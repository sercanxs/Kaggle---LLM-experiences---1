import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    """Initialize independent Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

## References --> ChatGPT


def check_ram() -> None:
    """Report process resident memory in MiB."""
    import psutil

    print(f"RAM used: {psutil.Process().memory_info().rss / 2**20:.2f} MiB")

## References --> https://huggingface.co/learn/llm-course/chapter5/4?fw=pt
## References --> ChatGPT


def wrap_loss(base_model):
    """Compute cross-entropy on each GPU, gathering only sums and counts."""
    from .loss import PerGPULossWrapper

    wrapped = PerGPULossWrapper(base_model, base_model.config.pad_id)
    if torch.cuda.device_count() > 1 and next(base_model.parameters()).is_cuda:
        wrapped = nn.DataParallel(wrapped)
    if {id(p) for p in wrapped.parameters()} != {id(p) for p in base_model.parameters()}:
        raise RuntimeError("Loss wrapper does not share model parameters.")
    return wrapped

## References --> ChatGPT


def synchronize_gpus() -> None:
    """Synchronize all CUDA devices for accurate benchmark timings."""
    for idx in range(torch.cuda.device_count()):
        torch.cuda.synchronize(idx)

## References --> ChatGPT
