from datasets import load_dataset
from tqdm.auto import tqdm
from .config import TokenizerConfig

import hashlib
from collections.abc import Iterator

def iter_corpus(config: TokenizerConfig) -> Iterator[str]:
    """Stream UTF-8 text within each dataset’s allocated byte budget."""
    for repo, dataset_config, percent in config.sources:
        budget = config.total_bytes * percent // 100

        ds = load_dataset(
            repo,
            dataset_config,
            split='train',
            streaming=True
        )

        used = 0

        with tqdm(
            total=budget,
            unit='B',
            unit_scale=True,
            desc=repo
        ) as bar:

            for row in ds:

                # Check supported content columns.
                if not any(
                    key in row for key in ('text', 'content', 'code')
                ):
                    raise ValueError(
                        f'Unsupported columns in {repo}: '
                        f'{list(row.keys())}'
                    )

                text = (
                    row.get('text')
                    or row.get('content')
                    or row.get('code')
                )

                if not isinstance(text, str) or not text.strip():
                    continue

                raw = text.encode('utf-8')

                # Reserve ~2% of documents for future validation/test.
                digest = hashlib.sha256(raw).digest()

                if int.from_bytes(digest[:8], 'big') % 100 < 2:
                    continue

                # Truncate at the byte budget without retaining partial UTF-8 characters.
                chunk = raw[
                    :min(config.max_doc_bytes, budget - used)
                ].decode('utf-8', errors='ignore')

                size = len(chunk.encode('utf-8'))

                if size == 0:
                    if budget - used < 4:
                        break
                    continue

                used += size
                bar.update(size)

                yield chunk

                if budget - used < 4:
                    break

        print(f'{repo}: {used:,} bytes', flush=True)

        if used < budget * 0.99:
            raise RuntimeError(
                f'Insufficient usable data: {repo}'
            )

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
