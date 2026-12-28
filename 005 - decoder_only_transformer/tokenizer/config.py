from dataclasses import dataclass
from pathlib import Path

SPECIAL_TOKENS = ('[PAD]', '[BOS]', '[EOS]', '[UNK]')
SOURCES = (
    ('HuggingFaceFW/fineweb-edu', 'sample-10BT', 40),
    ('open-web-math/open-web-math', None, 25),
    ('HuggingFaceTB/cosmopedia-v2', 'cosmopedia-v2', 20),
    ('roneneldan/TinyStories', None, 10),
    ('codeparrot/codeparrot-clean-train', None, 5),
)

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT

@dataclass(frozen=True)
class TokenizerConfig:
    """Immutable training settings and dataset allocation."""
    vocab_size: int = 32_000
    total_bytes: int = 60_000_000
    max_doc_bytes: int = 32_768
    output: Path = Path('artifacts/bpe_tokenizer.json')
    sources: tuple = SOURCES

    def __post_init__(self) -> None:
        """Validate training settings before loading any datasets."""
        if self.total_bytes <= 0 or self.max_doc_bytes < 4:
            raise ValueError('Invalid byte budget')
        if sum(s[2] for s in self.sources) != 100 or any(s[2] <= 0 for s in self.sources):
            raise ValueError('Source percentages must be positive and sum to 100')
        if self.vocab_size < 256 + len(SPECIAL_TOKENS):
            raise ValueError('Vocabulary too small for byte alphabet and special tokens')

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
