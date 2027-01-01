import argparse
from pathlib import Path

from inference import load_predictor


def main() -> None:
    """Predict a continuation with an existing trusted project checkpoint."""
    parser = argparse.ArgumentParser(description="Generate text from the decoder-only Transformer.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", choices=("full", "test"), default="full")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-new-tokens", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Confirm the checkpoint is trusted and was created by this project.")
    parser.add_argument("--allow-legacy-checkpoint", action="store_true")
    args = parser.parse_args()

    predictor = load_predictor(
        args.checkpoint, args.tokenizer, args.mode, args.device,
        trusted_checkpoint=args.trust_checkpoint,
        allow_legacy_checkpoint=args.allow_legacy_checkpoint,
    )
    import torch
    torch.manual_seed(args.seed)
    result = predictor.predict(
        args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.min_new_tokens)
    print(result.text)
    print(f"Generated tokens: {result.generated_tokens}; speed: {result.tokens_per_second:.2f} tok/s")

## References --> ChatGPT


if __name__ == "__main__":
    main()
