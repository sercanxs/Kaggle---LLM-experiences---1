"""Connect our custom PyTorch language model to LM Evaluation Harness."""
import torch
from lm_eval.api.model import LM


# An adapter is a compatibility layer: it translates the framework's requests
# into calls to our own tokenizer and Transformer, without changing either.
# LM is the framework's interface, not a new neural network architecture.
class TransformerAdapter(LM):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor
        self.model = predictor.model.eval()
        self.tokenizer = predictor.tokenizer
        self.max_length = self.model.config.max_len
        self.eos = self.tokenizer.token_to_id('[EOS]')
        self.bos = self.tokenizer.token_to_id('[BOS]')
        self.pad = self.tokenizer.token_to_id('[PAD]')
        self._device = next(self.model.parameters()).device

    @property
    def device(self):
        return self._device

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _pair(self, context, continuation):
        # Move trailing whitespace into the continuation, as in causal LM scoring.
        n = len(context) - len(context.rstrip())
        if n:
            continuation = context[-n:] + continuation
            context = context[:-n]
        if not context:
            return [self.eos], self.encode(continuation)
        encoded = self.tokenizer.encode(context + continuation, add_special_tokens=False)
        # If a BPE token crosses the boundary, score that token as continuation.
        split = next((i for i, (_, end) in enumerate(encoded.offsets)
                      if end > len(context)), len(encoded.ids))
        return encoded.ids[:split] or [self.eos], encoded.ids[split:]

    @torch.inference_mode()
    def _score(self, context, targets):
        # Score each target exactly once, using causal next-token alignment.
        # Long targets are split into windows; the preceding context is retained
        # as far as the model's positional limit permits.
        history = list(context) or [self.eos]
        total, greedy = 0.0, True
        for start in range(0, len(targets), self.max_length):
            chunk = targets[start:start + self.max_length]
            prefix = history[-(self.max_length - len(chunk) + 1):]
            inputs = prefix + chunk[:-1]
            x = torch.tensor([inputs], device=self.device, dtype=torch.long)
            logits = self.model(x)[0, len(prefix)-1:, :].float()
            y = torch.tensor(chunk, device=self.device, dtype=torch.long)
            total += torch.log_softmax(logits, dim=-1).gather(1, y[:, None]).sum().item()
            greedy = greedy and bool((logits.argmax(-1) == y).all().item())
            history = (history + chunk)[-self.max_length:]
        return total, greedy

    def loglikelihood(self, requests):
        # Multiple-choice tasks compare the conditional log probability of answers.
        return [self._score(*self._pair(*request.args)) for request in requests]

    def loglikelihood_rolling(self, requests):
        # Perplexity tasks score every document token, including long documents.
        return [self._score([self.eos], self.encode(request.args[0]))[0]
                for request in requests]

    @torch.inference_mode()
    def generate_until(self, requests):
        # Generation tasks require greedy continuations and task-specific stop strings.
        outputs = []
        for request in requests:
            prompt, options = request.args
            options = dict(options)
            stops = options.get('until') or []
            if isinstance(stops, str):
                stops = [stops]
            if options.get('do_sample', False) or options.get('temperature', 0) not in (0, None):
                raise ValueError('This evaluation adapter supports greedy decoding only.')
            limit = int(options.get('max_gen_toks', 256))
            if limit < 0:
                raise ValueError('max_gen_toks must be nonnegative')
            history = self.encode(prompt) or [self.eos]
            new = []
            text = ''
            for _ in range(limit):
                x = torch.tensor([history[-self.max_length:]], device=self.device)
                logits = self.model(x)[0, -1].float()
                logits[[self.pad, self.bos]] = -torch.inf
                token = int(logits.argmax().item())
                if token == self.eos:
                    break
                new.append(token)
                history.append(token)
                text = self.tokenizer.decode(new, skip_special_tokens=True)
                positions = [text.find(s) for s in stops if s and s in text]
                if positions:
                    text = text[:min(positions)]
                    break
            outputs.append(text)
        return outputs

## References --> https://github.com/EleutherAI/lm-evaluation-harness
## References --> ChatGPT
