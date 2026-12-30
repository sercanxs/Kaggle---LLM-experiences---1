import math
import time

import torch
from tqdm.auto import tqdm

from model import GPTConfig, initialize_model

from .checkpoint import TrainingState, checkpoint_identity, load_checkpoint, save_checkpoint
from .config import TrainingConfig
from .dataset import make_epoch_loader, make_loaders
from .dataset_io import load_prepared_data, read_tokenizer
from .optim import make_optimizer_and_scheduler, scaled_warmup
from .runtime import seed_everything, wrap_loss


def perplexity(loss: float) -> float:
    """Convert a mean cross-entropy loss to perplexity."""
    return math.exp(loss) if loss < 700 else float("inf")

## References --> ChatGPT


@torch.no_grad()
def evaluate(loss_model, valid_loader, device, use_amp: bool) -> float:
    """Evaluate token-weighted cross-entropy over every validation block."""
    previous_mode = loss_model.training
    loss_model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        with tqdm(valid_loader, desc="Validation", leave=False, mininterval=2.0) as bar:
            for batch in bar:
                ids = batch["input_ids"].to(device, non_blocking=True)
                x, y = ids[:, :-1], ids[:, 1:]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    sums, counts = loss_model(x, y)
                loss_sum, tokens = sums.sum().item(), counts.sum().item()
                total_loss += loss_sum
                total_tokens += tokens
                bar.set_postfix(val_loss=f"{loss_sum / max(tokens, 1):.4f}", refresh=False)
        if not total_tokens or not math.isfinite(total_loss):
            raise ValueError("Validation produced no valid tokens or a non-finite loss.")
        return total_loss / total_tokens
    finally:
        loss_model.train(previous_mode)

## References --> ChatGPT


def train_batch(loss_model, base_model, ids, optimizer, scheduler, scaler,
                device, use_amp: bool, max_grad_norm: float) -> dict:
    """Execute the original per-device CLM loss and AMP optimizer update."""
    ids = ids.to(device, non_blocking=True)
    x, y = ids[:, :-1], ids[:, 1:]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        loss_sums, token_counts = loss_model(x, y)
        total_count = token_counts.sum()
        loss = loss_sums.sum() / total_count.clamp_min(1)
    if total_count.item() == 0:
        raise ValueError("Training batch contains no valid target tokens.")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_grad_norm)
    if not use_amp and not torch.isfinite(grad_norm):
        raise FloatingPointError("Non-finite gradients in FP32 training.")
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= previous_scale
    if updated:
        scheduler.step()
    return {
        "loss": loss.item(),
        "tokens": total_count.item(),
        "optimizer_updated": updated,
        "grad_norm": grad_norm.item(),
    }

## References --> ChatGPT


class Trainer:
    """Own the model, sampler, optimizer, training state and checkpoint lifecycle."""

    def __init__(self, config: TrainingConfig, model_config: GPTConfig | None = None,
                 backup=None, resume_remote: bool = False, upload_remote: bool = False,
                 device: str | None = None, prepared=None) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_gpus = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.use_amp = self.device.type == "cuda" and config.amp
        if (resume_remote or upload_remote) and backup is None:
            raise ValueError("Configure an authenticated Kaggle checkpoint backup first.")
        self.backup = backup
        self.upload_remote = upload_remote
        self.prepared = prepared if prepared is not None else load_prepared_data(
            config.dataset_path, config.load_into_ram)
        self.tokenizer = read_tokenizer(self.prepared)
        self.model_config = model_config or GPTConfig(vocab_size=self.tokenizer.get_vocab_size())
        if (self.model_config.vocab_size != self.tokenizer.get_vocab_size()
                or self.model_config.pad_id != self.tokenizer.token_to_id("[PAD]")):
            raise ValueError("Model vocabulary or PAD ID does not match the BPE tokenizer.")
        if config.block_size > self.model_config.max_len:
            raise ValueError("Training block size exceeds the model context limit.")
        self.train_dataset, self.valid_loader = make_loaders(
            self.prepared, config, self.model_config.pad_id)
        self.identity = checkpoint_identity(config, self.model_config, self.prepared,
                                             len(self.train_dataset))

        seed_everything(config.seed)
        self.base_model = initialize_model(self.model_config, self.device)
        self.loss_model = wrap_loss(self.base_model).to(self.device)
        self.warmup_steps, self.lr_factor = scaled_warmup(config.batch_size)
        self.optimizer, self.scheduler = make_optimizer_and_scheduler(
            self.base_model, self.model_config.d_model, self.warmup_steps, self.lr_factor)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.state = TrainingState(shuffle_seed=config.seed)
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if resume_remote:
            if not config.resume_local:
                raise ValueError("Remote restoration requires local resumption to be enabled.")
            backup.restore(config.checkpoint_path, self.identity, config.allow_legacy_checkpoint)
        if config.checkpoint_path.exists():
            if not config.resume_local:
                raise FileExistsError("Checkpoint exists; choose a fresh directory or resume.")
            self.state = load_checkpoint(
                config.checkpoint_path, self.identity, self.base_model, self.optimizer,
                self.scheduler, self.scaler, config.allow_legacy_checkpoint)
        if (self.state.epoch < 0 or self.state.epoch > config.epochs
                or self.state.next_batch < 0
                or self.state.next_batch > math.ceil(len(self.train_dataset) / config.batch_size)):
            raise ValueError("Checkpoint training position is outside the configured run.")
        if self.state.epoch == config.epochs and self.state.next_batch:
            raise ValueError("Completed checkpoint has an invalid next-batch position.")

        print("Device:", self.device)
        for index in range(self.num_gpus):
            print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
        print(f"Parameters: {sum(p.numel() for p in self.base_model.parameters()):,}")
        print(f"Warmup steps: {self.warmup_steps:,}; LR factor: {self.lr_factor:.6f}")
        print("Training mode:", "TEST" if config.test_mode else "FULL")
        print("Checkpoint:", self.config.checkpoint_path)

    def save(self) -> None:
        """Save locally and optionally send a private remote backup."""
        path = save_checkpoint(
            self.config.checkpoint_path, self.state, self.identity, self.base_model,
            self.optimizer, self.scheduler, self.scaler)
        if self.upload_remote:
            self.backup.backup(path, self.state.global_step)

    def validate(self) -> float:
        return evaluate(self.loss_model, self.valid_loader, self.device, self.use_amp)

    def log_validation(self) -> float:
        loss = self.validate()
        self.state.training_history.append({
            "step": self.state.global_step, "valid_loss": loss,
            "valid_perplexity": perplexity(loss),
        })
        print(f"Step {self.state.global_step:,}: validation loss {loss:.4f}, "
              f"perplexity {perplexity(loss):.4f}", flush=True)
        return loss

    def train(self) -> TrainingState:
        """Run one session, continuing at the exact saved batch boundary."""
        config, state = self.config, self.state
        start_time = time.perf_counter()
        start_step = state.global_step
        session_tokens = 0
        for idx in range(self.num_gpus):
            torch.cuda.reset_peak_memory_stats(idx)
        if state.epoch == config.epochs:
            print("Configured training is already complete; no new checkpoint is written.")
            return state

        for epoch in range(state.epoch, config.epochs):
            self.loss_model.train()
            resume_batch = state.next_batch if epoch == state.epoch else 0
            loader, total_batches = make_epoch_loader(
                self.train_dataset, config, epoch, resume_batch, state.shuffle_seed,
                self.model_config.pad_id)
            # A legacy checkpoint can land exactly at the previous epoch boundary.
            last_validation = None
            with tqdm(loader, desc=f"Epoch {epoch + 1} Train", total=total_batches,
                      initial=resume_batch, mininterval=1.0) as bar:
                for batch_idx, batch in enumerate(bar, start=resume_batch):
                    metrics = train_batch(
                        self.loss_model, self.base_model, batch["input_ids"],
                        self.optimizer, self.scheduler, self.scaler, self.device,
                        self.use_amp, config.max_grad_norm)
                    state.global_step += 1
                    state.optimizer_step += int(metrics["optimizer_updated"])
                    state.epoch, state.next_batch = epoch, batch_idx + 1
                    tokens, loss = metrics["tokens"], metrics["loss"]
                    if math.isfinite(loss):
                        state.total_train_loss += loss * tokens
                        state.total_train_tokens += tokens
                    session_tokens += tokens
                    rate = session_tokens / max(time.perf_counter() - start_time, 1e-8)
                    lr = self.scheduler.get_last_lr()[0]
                    bar.set_postfix(loss=f"{loss:.4f}", lr=f"{lr:.2e}", **{"tok/s": f"{rate:,.0f}"})
                    if state.global_step % config.log_every == 0:
                        state.training_history.append({
                            "step": state.global_step, "optimizer_step": state.optimizer_step,
                            "train_loss": loss, "avg_train_loss": state.total_train_loss /
                            max(state.total_train_tokens, 1), "learning_rate": lr,
                            "grad_norm": metrics["grad_norm"], "tokens_per_second": rate,
                            **{f"gpu_{idx}_peak_gb": torch.cuda.max_memory_allocated(idx) / 2**30
                               for idx in range(self.num_gpus)},
                        })
                    last_validation = None
                    if state.global_step % config.validate_every == 0:
                        last_validation = self.log_validation()
                    at_end = state.next_batch == total_batches
                    periodic = state.global_step % config.checkpoint_every == 0
                    if periodic and not at_end:
                        self.save()
                    time_limit = time.perf_counter() - start_time >= config.max_session_hours * 3600
                    step_limit = (config.test_max_steps is not None and
                                  state.global_step - start_step >= config.test_max_steps)
                    if (time_limit or step_limit) and not at_end:
                        if not periodic:
                            self.save()
                        print(f"Training paused at step {state.global_step:,}; resume from latest checkpoint.")
                        return state

            if not state.total_train_tokens:
                raise ValueError("No finite training tokens were processed in the epoch.")
            avg_train = state.total_train_loss / state.total_train_tokens
            avg_valid = last_validation if last_validation is not None else self.log_validation()
            state.train_losses.append(avg_train)
            state.valid_losses.append(avg_valid)
            print(f"Epoch {epoch + 1}/{config.epochs}: train loss {avg_train:.4f}, "
                  f"valid loss {avg_valid:.4f}, perplexity {perplexity(avg_valid):.4f}")
            state.total_train_loss = 0.0
            state.total_train_tokens = 0
            state.epoch, state.next_batch = epoch + 1, 0
            # Save a single finalized checkpoint rather than duplicating a boundary upload.
            self.save()
            if (time.perf_counter() - start_time >= config.max_session_hours * 3600
                    or (config.test_max_steps is not None and
                        state.global_step - start_step >= config.test_max_steps)):
                break
        return state

## References --> ChatGPT
