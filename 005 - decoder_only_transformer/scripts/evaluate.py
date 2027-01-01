"""Run benchmark evaluation from the command line."""
import argparse
import sys
from pathlib import Path

# Allow direct execution from the scripts directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_TASKS = ["wikitext", "lambada_openai", "hellaswag", "piqa", "arc_easy", "arc_challenge"]


def main():
    """Load the trained model, run benchmarks, and save aggregate metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--checkpoint-mode", choices=["full", "test"], default="full")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--full", action="store_true", help="Evaluate all benchmark examples.")
    parser.add_argument("--limit", type=int, default=10, help="Examples per task in smoke mode.")
    parser.add_argument("--fewshot", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true", required=True,
                        help="Confirm that the checkpoint is from a trusted source.")
    parser.add_argument("--allow-legacy-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.limit < 1 or args.fewshot < 0:
        parser.error("--limit must be positive and --fewshot must be nonnegative.")

    import torch
    from inference import load_predictor
    from evaluation import TransformerAdapter, evaluate, save_results
    from lm_eval.tasks import TaskManager

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available.")
    missing = set(args.tasks) - set(TaskManager().all_tasks)
    if missing:
        parser.error(f"Unavailable tasks: {sorted(missing)}")
    predictor = load_predictor(
        checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        expected_mode=args.checkpoint_mode, device=device,
        trusted_checkpoint=args.trust_checkpoint,
        allow_legacy_checkpoint=args.allow_legacy_checkpoint,
    )
    adapter = TransformerAdapter(predictor)
    limit = None if args.full else args.limit
    root = Path("/kaggle/working/evaluation") if Path("/kaggle/working").is_dir() else Path("evaluation_outputs")
    output = args.output_dir or root / ("full" if args.full else "test")
    result = evaluate(adapter, args.tasks, limit=limit, fewshot=args.fewshot, seed=args.seed)
    rows = save_results(result, predictor, output, limit, args.fewshot)
    for row in rows:
        print(f"{row['task']} | {row['metric']} | {row['value']}")
    print(f"Saved to: {output}")

## References --> ChatGPT


if __name__ == "__main__":
    main()

## References --> ChatGPT
