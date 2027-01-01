import json
import csv
from pathlib import Path
from importlib.metadata import version
from lm_eval import simple_evaluate


def evaluate(adapter, tasks, limit=None, fewshot=0, seed=42):
    """Run the framework's standard task metrics without training the model."""
    return simple_evaluate(model=adapter, tasks=list(tasks), limit=limit,
                           num_fewshot=fewshot, batch_size=1, log_samples=False,
                           random_seed=seed, numpy_random_seed=seed,
                           torch_random_seed=seed, fewshot_random_seed=seed)

## References --> https://github.com/EleutherAI/lm-evaluation-harness
## References --> ChatGPT


def save_results(result, predictor, output_dir, limit, fewshot):
    """Save aggregate metrics and provenance, not model weights or dataset copies."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {'metadata': {'checkpoint': str(predictor.checkpoint_path),
                            'tokenizer': str(predictor.tokenizer_path),
                            'global_step': predictor.global_step,
                            'checkpoint_mode': predictor.mode,
                            'limit': limit, 'fewshot': fewshot,
                            'harness_version': version('lm_eval')}, 'evaluation': result}
    with (output / 'evaluation_results.json').open('w') as f:
        json.dump(payload, f, indent=2, default=str)
    rows = [{'task': task, 'metric': metric, 'value': value}
            for task, metrics in result['results'].items()
            for metric, value in metrics.items() if metric != 'alias']
    with (output / 'evaluation_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['task', 'metric', 'value'])
        writer.writeheader()
        writer.writerows(rows)
    return rows

## References --> ChatGPT
