import argparse
from pathlib import Path
from tokenizer import TokenizerConfig, train_tokenizer, save_tokenizer, validate_tokenizer
from tokenizer.utils import check_ram


def main() -> None:
    """Parse command-line settings and execute the training pipeline."""
    parser = argparse.ArgumentParser(description='Train a byte-level BPE tokenizer')
    parser.add_argument('--vocab-size', type=int, default=32_000)
    parser.add_argument('--total-bytes', type=int, default=60_000_000)
    parser.add_argument('--max-doc-bytes', type=int, default=32_768)
    parser.add_argument('--output', type=Path, default=Path('artifacts/bpe_tokenizer.json'))
    config = TokenizerConfig(**vars(parser.parse_args()))
    check_ram()
    tokenizer = train_tokenizer(config)
    path = save_tokenizer(tokenizer, config.output)
    validate_tokenizer(path, config.vocab_size)
    check_ram()
    print(path)

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT


if __name__ == '__main__':
    main()

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
