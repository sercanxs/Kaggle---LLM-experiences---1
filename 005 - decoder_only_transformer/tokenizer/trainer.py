from pathlib import Path
from collections.abc import Iterable
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.processors import TemplateProcessing
from .config import TokenizerConfig, SPECIAL_TOKENS
from .corpus import iter_corpus


def build_tokenizer() -> Tokenizer:
    """Create a byte-level BPE tokenizer with a matching decoder."""
    tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT


def train_tokenizer(
    config: TokenizerConfig, corpus: Iterable[str] | None = None
) -> Tokenizer:
    """Train BPE merges on a supplied corpus or the configured datasets."""
    tokenizer = build_tokenizer()
    trainer = BpeTrainer(vocab_size=config.vocab_size,
                         special_tokens=list(SPECIAL_TOKENS), min_frequency=2,
                         initial_alphabet=ByteLevel.alphabet())
    tokenizer.train_from_iterator(iter_corpus(config) if corpus is None else corpus, trainer=trainer)
    # Insert sequence boundary tokens during encoding when requested.
    tokenizer.post_processor = TemplateProcessing(
        single='[BOS] $A [EOS]', pair='[BOS] $A [EOS] $B:1 [EOS]:1',
        special_tokens=[(t, tokenizer.token_to_id(t)) for t in ('[BOS]', '[EOS]')])
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(f'Expected {config.vocab_size} tokens, got {tokenizer.get_vocab_size()}')
    return tokenizer

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT


def save_tokenizer(tokenizer: Tokenizer, output: str | Path) -> Path:
    """Serialize the trained tokenizer and return its output path."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    return output

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
