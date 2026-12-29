from pathlib import Path
from collections.abc import Sequence

import numpy as np


class ShardWriter:
    """Write fixed-size, little-endian uint16 shards incrementally."""

    def __init__(
        self,
        directory: Path,
        output_dir: Path,
        target: int,
        shard_size: int,
    ) -> None:
        self.directory = directory
        self.output_dir = output_dir
        self.target = target
        self.shard_size = shard_size
        self.count = 0
        self.files: list[str] = []
        directory.mkdir(parents=True, exist_ok=True)

    def append(self, ids: Sequence[int]) -> int:
        """Append up to the remaining target and return the number written."""
        ids = ids[:self.target - self.count]
        if any(not 0 <= token_id <= 65_535 for token_id in ids):
            raise ValueError("Token ID cannot be represented as uint16.")
        arr = np.asarray(ids, dtype="<u2")
        pos = 0
        while pos < len(arr):
            index, offset = divmod(self.count, self.shard_size)
            take = min(len(arr) - pos, self.shard_size - offset)
            path = self.directory / f"shard_{index:05d}.bin"

            # Start each shard with a fresh file and append subsequent chunks.
            if offset == 0:
                self.files.append(path.relative_to(self.output_dir).as_posix())
            with path.open("wb" if offset == 0 else "ab") as handle:
                arr[pos:pos + take].tofile(handle)
            self.count += take
            pos += take
        return len(arr)

    def manifest(self) -> dict:
        """Return the original per-source metadata structure."""
        return {"tokens": self.count, "files": self.files}

## References --> ChatGPT
