from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    """Runtime settings for pretraining, independent of the model architecture."""

    dataset_path: Path
    checkpoint_dir: Path
    test_mode: bool = True
    batch_size: int = 128
    block_size: int = 128
    epochs: int = 1
    seed: int = 42
    max_grad_norm: float = 1.0
    max_session_hours: float = 10.0
    amp: bool = True
    load_into_ram: bool = True
    resume_local: bool = True
    allow_legacy_checkpoint: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_path", Path(self.dataset_path))
        object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))
        if min(self.batch_size, self.block_size, self.epochs) <= 0:
            raise ValueError("Batch size, block size and epochs must be positive.")
        if self.max_grad_norm <= 0 or self.max_session_hours <= 0:
            raise ValueError("Gradient norm and session duration must be positive.")

    @property
    def checkpoint_every(self) -> int:
        return 50 if self.test_mode else 5000

    @property
    def validate_every(self) -> int:
        return 50 if self.test_mode else 5000

    @property
    def log_every(self) -> int:
        return 10 if self.test_mode else 100

    @property
    def test_max_steps(self) -> int | None:
        return 100 if self.test_mode else None

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "latest_checkpoint.pt"

## References --> ChatGPT
