import argparse
from pathlib import Path

from model import GPTConfig
from training import TrainingConfig, find_dataset
from training.diagnostics import verify_forward
from training.trainer import Trainer


def main() -> None:
    """Run local pretraining or a 100-batch smoke test."""
    parser = argparse.ArgumentParser(description="Train the decoder-only Transformer.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-session-hours", type=float, default=10)
    parser.add_argument("--map-shards", action="store_true", help="Use memory mapping instead of RAM.")
    parser.add_argument("--fresh", action="store_true", help="Refuse existing checkpoints.")
    parser.add_argument("--allow-legacy-checkpoint", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    config = TrainingConfig(
        dataset_path=find_dataset(args.dataset),
        checkpoint_dir=args.checkpoint_dir or Path(
            "artifacts/checkpoints/full" if args.full else "artifacts/checkpoints/test"),
        test_mode=not args.full, batch_size=args.batch_size, block_size=args.block_size,
        epochs=args.epochs, max_session_hours=args.max_session_hours,
        load_into_ram=not args.map_shards, resume_local=not args.fresh,
        allow_legacy_checkpoint=args.allow_legacy_checkpoint, amp=not args.fp32,
    )
    trainer = Trainer(config, GPTConfig(vocab_size=32000), device=args.device)
    verify_forward(trainer)
    trainer.train()

## References --> ChatGPT


if __name__ == "__main__":
    main()
