import argparse
from pathlib import Path

from data import make_config, prepare_dataset


def main() -> None:
    """Run the smoke test or full dataset preparation from the command line."""
    parser = argparse.ArgumentParser(description="Prepare decoder-only training shards.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--full", action="store_true", help="Prepare one billion training tokens.")
    args = parser.parse_args()

    output = args.output or Path("artifacts/dataset" if args.full else "artifacts/dataset_test")
    config = make_config(args.tokenizer, output, test_mode=not args.full)
    prepare_dataset(config)

## References --> ChatGPT


if __name__ == "__main__":
    main()
