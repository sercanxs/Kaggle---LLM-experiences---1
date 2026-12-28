from pathlib import Path
from tokenizers import Tokenizer
from .config import SPECIAL_TOKENS


def validate_tokenizer(path: str | Path, expected_vocab_size: int) -> Tokenizer:
    """Check special tokens, lossless decoding, and vocabulary size."""
    tokenizer = Tokenizer.from_file(str(path))
    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f'Missing special token: {token}')
        print(token, token_id)
    for text in ['The answer is 42.', 'Solve x² + 2x = 15.', 'def square(x):\n    return x ** 2', 'Türkçe: çığ öşü İ']:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(ids) != text:
            raise ValueError(f'Round-trip failed: {text!r}')
        print(text, ids)
    # Verify automatic beginning-of-sequence and end-of-sequence tokens.
    ids = tokenizer.encode('Hello').ids
    if ids[0] != tokenizer.token_to_id('[BOS]') or ids[-1] != tokenizer.token_to_id('[EOS]'):
        raise ValueError('BOS/EOS processing failed')
    if tokenizer.get_vocab_size() != expected_vocab_size:
        raise ValueError('Unexpected vocabulary size')
    print('Vocabulary:', tokenizer.get_vocab_size())
    return tokenizer

## References --> [https://huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)
## References --> ChatGPT
