# Model evaluation
Copy these files into `005 - decoder_only_transformer/` alongside the existing model and inference packages. Run the notebook on Kaggle with Internet and the original private checkpoint and tokenizer attached. Use explicit paths if discovery is ambiguous. Only load trusted checkpoints.

The adapter implements the Harness LM interface using the project's own model. Scoring is unnormalized next-token log probability; Harness applies task-specific metrics. Boundary-crossing BPE tokens are assigned to the continuation. Long documents use disjoint target windows, with a one-token prefix for full windows; this is not maximal sliding context. Generation is greedy and honors EOS and stop strings. No code execution tasks are enabled. Batch size is one; GPU recommended. Smoke mode is limited to ten examples per task, not a publishable score. MMLU and GSM8K are optional. Dataset contamination has not been ruled out.

References: https://github.com/EleutherAI/lm-evaluation-harness
