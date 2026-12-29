import json
from pathlib import Path


def check_ram() -> None:
    """Print the current process resident memory usage."""
    import psutil

    print(f"Process RAM: {psutil.Process().memory_info().rss / 2**30:.2f} GiB",
          flush=True)

## References --> ChatGPT


def atomic_json(path: Path, data: dict) -> None:
    """Publish JSON only after writing its temporary file."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)

## References --> ChatGPT
