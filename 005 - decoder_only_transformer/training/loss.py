import torch
from torch import nn, Tensor
from torch.nn import functional as F


class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, smoothing: float = 0.0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.smoothing = smoothing

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        if self.smoothing <= 0:
            return F.cross_entropy(logits, target, ignore_index=self.pad_id)

        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.vocab_size - 2))
            ignore = target == self.pad_id
            target_safe = target.masked_fill(ignore, 0)
            true_dist.scatter_(1, target_safe.unsqueeze(1), 1.0 - self.smoothing)
            true_dist[:, self.pad_id] = 0
            true_dist.masked_fill_(ignore.unsqueeze(1), 0)

        loss = -(true_dist * log_probs).sum(dim=1)
        denom = (~ignore).sum().clamp_min(1)
        return loss.sum() / denom

## References --> https://huggingface.co/learn/llm-course
## References --> ChatGPT


class PerGPULossWrapper(nn.Module):

    def __init__(self, model, pad_id):

        super().__init__()

        self.model = model
        self.pad_id = pad_id

    def forward(self, x, y):

        # Compute logits locally on each device.
        logits = self.model(x)

        # Compute the local sum of cross-entropy losses.
        # Padding tokens are excluded from the loss.
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=self.pad_id,
            reduction="sum"
        )

        # Count valid target tokens on the local device.
        token_count = (y != self.pad_id).sum()

        # Return one-dimensional tensors to avoid scalar
        # gathering warnings when using DataParallel.
        return (
            loss_sum.reshape(1),
            token_count.reshape(1)
        )

## References --> ChatGPT
