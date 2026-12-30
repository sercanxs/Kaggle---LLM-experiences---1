import gc
import math
import time
from functools import partial

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from model import DecoderOnlyTransformer, initialize_model
from .dataset import clm_collate_fn
from .loss import LabelSmoothingLoss
from .optim import make_optimizer_and_scheduler
from .runtime import synchronize_gpus, wrap_loss
from .trainer import train_batch


@torch.no_grad()
def verify_forward(trainer, batch_size: int = 4) -> dict:
    """Compare gathered-logit and per-device loss on a small fixed batch."""
    base, wrapped = trainer.base_model, trainer.loss_model
    previous_mode = wrapped.training
    wrapped.eval()
    try:
        ids = next(iter(trainer.valid_loader))["input_ids"][:batch_size].to(trainer.device)
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        full_model = nn.DataParallel(base) if trainer.num_gpus > 1 else base
        logits = full_model(x)
        criterion = LabelSmoothingLoss(base.config.vocab_size, base.config.pad_id)
        original = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        shape = tuple(logits.shape)
        del logits
        sums, counts = wrapped(x, y)
        actual = sums.sum() / counts.sum().clamp_min(1)
        expected_tokens = int((y != base.config.pad_id).sum())
        if int(counts.sum()) != expected_tokens or not torch.allclose(
            original, actual, atol=1e-5, rtol=1e-5
        ):
            raise AssertionError("Forward loss or token count does not match.")
        result = {"logits_shape": shape, "valid_tokens": expected_tokens,
                  "original_loss": original.item(), "per_device_loss": actual.item()}
        print("Forward pass test: PASSED", result)
        return result
    finally:
        wrapped.train(previous_mode)

## References --> ChatGPT


@torch.no_grad()
def model_diagnostics(trainer) -> list[dict]:
    """Compare default and verified embedding initialization on identical inputs."""
    results = []
    devices = list(range(trainer.num_gpus))
    ids = next(iter(trainer.valid_loader))["input_ids"][:2].to(trainer.device)
    x, y = ids[:, :-1], ids[:, 1:]
    criterion = LabelSmoothingLoss(trainer.model_config.vocab_size, trainer.model_config.pad_id)
    with torch.random.fork_rng(devices=devices):
        for normal_init in (False, True):
            torch.manual_seed(42)
            model = (initialize_model(trainer.model_config, trainer.device) if normal_init
                     else DecoderOnlyTransformer(trainer.model_config).to(trainer.device))
            model.eval()
            weights = model.token_embedding.embedding.weight
            logits = model(x)
            results.append({
                "normal_init": normal_init,
                "embedding_mean": weights.mean().item(),
                "embedding_std": weights.std().item(),
                "embedding_min": weights.min().item(), "embedding_max": weights.max().item(),
                "weight_tying": weights.data_ptr() == model.lm_head.weight.data_ptr(),
                "logits_mean": logits.mean().item(), "logits_std": logits.std().item(),
                "logits_min": logits.min().item(), "logits_max": logits.max().item(),
                "loss": criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item(),
                "uniform_baseline_loss": math.log(trainer.model_config.vocab_size),
            })
            del model, logits, weights
    if trainer.num_gpus:
        torch.cuda.empty_cache()
    return results

## References --> ChatGPT


def performance_benchmark(trainer, batch_sizes=(32, 64, 128),
                          warmup_steps: int = 10, measurement_steps: int = 50) -> list[dict]:
    """Benchmark fresh models without modifying trained parameters or checkpoints."""
    if warmup_steps < 0 or measurement_steps <= 0:
        raise ValueError("Benchmark step counts are invalid.")
    results = []
    with torch.random.fork_rng(devices=list(range(trainer.num_gpus))):
        for batch_size in batch_sizes:
            try:
                torch.manual_seed(42)
                base = initialize_model(trainer.model_config, trainer.device)
                wrapped = wrap_loss(base).train()
                optimizer, scheduler = make_optimizer_and_scheduler(base, base.config.d_model)
                scaler = torch.amp.GradScaler("cuda", enabled=trainer.use_amp)
                sampler = RandomSampler(
                    trainer.train_dataset, replacement=True,
                    num_samples=batch_size * (warmup_steps + measurement_steps),
                    generator=torch.Generator().manual_seed(42))
                loader = DataLoader(
                    trainer.train_dataset, batch_size=batch_size, sampler=sampler,
                    collate_fn=partial(clm_collate_fn, pad_id=base.config.pad_id),
                    num_workers=0, pin_memory=trainer.num_gpus > 0)
                measured_tokens, loss_sum, skipped = 0, 0.0, 0
                for step, batch in enumerate(loader):
                    if step == warmup_steps:
                        synchronize_gpus()
                        for idx in range(trainer.num_gpus):
                            torch.cuda.reset_peak_memory_stats(idx)
                        start = time.perf_counter()
                    metrics = train_batch(
                        wrapped, base, batch["input_ids"], optimizer, scheduler, scaler,
                        trainer.device, trainer.use_amp, trainer.config.max_grad_norm)
                    if step >= warmup_steps:
                        measured_tokens += metrics["tokens"]
                        loss_sum += metrics["loss"] * metrics["tokens"]
                        skipped += int(not metrics["optimizer_updated"])
                synchronize_gpus()
                elapsed = time.perf_counter() - start
                speed = measured_tokens / max(elapsed, 1e-8)
                results.append({
                    "batch_size": batch_size, "num_gpus": trainer.num_gpus,
                    "block_size": trainer.config.block_size, "measured_steps": measurement_steps,
                    "measured_tokens": measured_tokens, "elapsed_seconds": elapsed,
                    "seconds_per_step": elapsed / measurement_steps,
                    "tokens_per_second": speed, "avg_measured_loss": loss_sum / max(measured_tokens, 1),
                    "skipped_steps": skipped,
                    "estimated_epoch_hours": trainer.prepared.metadata["totals"]["train"] /
                    max(speed, 1e-8) / 3600,
                    **{f"gpu_{idx}_peak_gb": torch.cuda.max_memory_allocated(idx) / 2**30
                       for idx in range(trainer.num_gpus)},
                })
            except torch.cuda.OutOfMemoryError:
                print(f"CUDA out of memory at batch size {batch_size}.")
            finally:
                # Release any temporary model or optimizer that was created.
                base = wrapped = optimizer = scheduler = scaler = loader = None
                gc.collect()
                if trainer.num_gpus:
                    torch.cuda.empty_cache()
    return results

## References --> ChatGPT


def loss_gradient_equivalence(trainer) -> list[dict]:
    """Compare FP32/FP16 loss and gradients, including uneven padded batches."""
    results = []
    precisions = ("FP32", "FP16") if trainer.num_gpus and trainer.use_amp else ("FP32",)
    with torch.random.fork_rng(devices=list(range(trainer.num_gpus))):
        for precision in precisions:
            for uneven in (False, True):
                torch.manual_seed(42)
                base = initialize_model(trainer.model_config, trainer.device).eval()
                gathered = nn.DataParallel(base) if trainer.num_gpus > 1 else base
                wrapped = wrap_loss(base).eval()
                batch_size = max(1, trainer.num_gpus) * 4 + int(uneven)
                indices = torch.randint(
                    len(trainer.train_dataset), (batch_size,),
                    generator=torch.Generator().manual_seed(42))
                ids = clm_collate_fn(
                    [trainer.train_dataset[i.item()] for i in indices], base.config.pad_id
                )["input_ids"].to(trainer.device)
                x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
                if uneven:
                    y[0, trainer.config.block_size // 2:] = base.config.pad_id
                    y[-1, trainer.config.block_size // 4:] = base.config.pad_id
                count = int((y != base.config.pad_id).sum())
                use_amp = precision == "FP16"
                scale = 1024.0 if use_amp else 1.0
                criterion = LabelSmoothingLoss(base.config.vocab_size, base.config.pad_id)
                with torch.autocast(device_type=trainer.device.type, dtype=torch.float16, enabled=use_amp):
                    logits = gathered(x)
                    old_loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                old_value = old_loss.item()
                (old_loss * scale).backward()
                gradients = {name: p.grad.detach().float().cpu().clone() / scale
                             for name, p in base.named_parameters() if p.grad is not None}
                del logits, old_loss
                base.zero_grad(set_to_none=True)
                with torch.autocast(device_type=trainer.device.type, dtype=torch.float16, enabled=use_amp):
                    sums, counts = wrapped(x, y)
                    new_loss = sums.sum() / counts.sum().clamp_min(1)
                new_value = new_loss.item()
                (new_loss * scale).backward()
                names = {name for name, p in base.named_parameters() if p.grad is not None}
                finite = names == set(gradients) and bool(names)
                diff_sq = old_sq = new_sq = dot = max_abs = 0.0
                for name, p in base.named_parameters():
                    if p.grad is None or name not in gradients:
                        continue
                    old = gradients[name]
                    new = p.grad.detach().float().cpu() / scale
                    finite = finite and bool(torch.isfinite(old).all() and torch.isfinite(new).all())
                    diff = old - new
                    diff_sq += diff.square().sum(dtype=torch.float64).item()
                    old_sq += old.square().sum(dtype=torch.float64).item()
                    new_sq += new.square().sum(dtype=torch.float64).item()
                    dot += (old * new).sum(dtype=torch.float64).item()
                    max_abs = max(max_abs, diff.abs().max().item())
                rel = math.sqrt(diff_sq) / max(math.sqrt(old_sq), 1e-12)
                cosine = dot / max(math.sqrt(old_sq * new_sq), 1e-12)
                tolerance = 1e-3 if use_amp else 1e-5
                loss_passed = math.isclose(old_value, new_value, rel_tol=tolerance, abs_tol=tolerance)
                gradient_passed = finite and rel <= (1e-2 if use_amp else 1e-4) and cosine >= (
                    0.9999 if use_amp else 0.99999)
                token_passed = int(counts.sum()) == count
                results.append({
                    "precision": precision, "batch_type": "uneven_with_padding" if uneven else "even",
                    "original_loss": old_value, "per_device_loss": new_value,
                    "valid_tokens": count, "token_count_passed": token_passed,
                    "loss_passed": loss_passed, "gradient_passed": gradient_passed,
                    "gradient_relative_l2": rel, "gradient_cosine_similarity": cosine,
                    "max_gradient_abs_difference": max_abs,
                    "test_passed": loss_passed and gradient_passed and token_passed,
                })
                del base, gathered, wrapped, gradients, sums, counts, new_loss
                gc.collect()
                if trainer.num_gpus:
                    torch.cuda.empty_cache()
    return results

## References --> ChatGPT
