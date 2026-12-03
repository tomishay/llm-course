# Day 10 · Tokens, chat templates, and sequence log-probs

**Goal:** go from text to the one number that all of post-training is built on, **log π(y | x)**, the log-probability of a completion given a prompt. You'll handle the tensor bookkeeping (padding, the causal shift, masks) that trips everyone up.

**Plan (60 min):** 15 min notes · 30 min `ex10.py` · 15 min optional `try_it.py` on a real model, then `python progress.py 10`.

## 1. Text → token ids

A tokenizer maps text to integer ids (subword pieces) and back. With Hugging Face:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
ids = tok("Hello world").input_ids          # list[int]
tok.convert_ids_to_tokens(ids)               # see the pieces
tok.decode(ids)                              # back to text
```

**Chat templates** turn a list of `{"role", "content"}` messages (Day 5's `to_messages`) into one string with special tokens marking each turn. `add_generation_prompt=True` appends the opening of an assistant turn so the model continues as the assistant. A template mismatch between training and inference is one of the most common silent post-training bugs, and both reference books warn about it. You'll write a ChatML-style template by hand to see that it's just string formatting.

## 2. Batching: padding and attention masks

Sequences have different lengths, so you pad them to a rectangle and pass an `attention_mask` (1 = real, 0 = pad). Right-padding is the norm for training. Left-padding is used for batched *generation*, so every sequence's last real token sits in the final column.

## 3. The causal shift (draw this on paper once)

A causal LM outputs `logits` of shape `(B, T, V)`. **`logits[:, t]` is the distribution over token `t+1`.** So:

```
input_ids:   x0  x1  x2  x3
logits:      →x1 →x2 →x3 (→x4, unused)
pair up:     logits[:, :-1]  with  input_ids[:, 1:]
```

`log_softmax` over the vocabulary, then `gather` the id that actually came next (Day 4's gather, in 3-D). That gives per-token log-probs of shape `(B, T-1)`.

## 4. From token log-probs to log π(y | x)

Sum the token log-probs over **completion tokens only**: not the prompt (it's given, not generated) and not the padding. The mask that selects them is the completion mask. Then:

- **SFT** (Day 11) minimises −mean of those token log-probs (cross-entropy on completion tokens).
- **DPO** (Day 12) compares log π(y_w|x) − log π(y_l|x) against the same quantity under a frozen reference model.
- **GRPO/PPO** weight per-token log-prob ratios by advantages, and the **KL penalty** uses log π − log π_ref per token.

## 5. Decoding

Greedy decoding = repeated argmax of the last position's logits. Sampling adds `temperature` (divide the logits) and `top_k`/`top_p` truncation. For RL you *sample* (exploration). For evals you often go greedy.

## Exercises (`ex10.py`)

`simple_chat_template`, `pad_batch`, `token_logprobs`, `sequence_logprob`, `completion_mask_from_lengths`, `greedy_generate`, `sample_next`. Tests use random tensors and a toy "model", so no download is needed.

**Optional `try_it.py`:** runs your functions on SmolLM2-135M-Instruct. It compares your template with the real one, scores "Paris" vs "London" as completions with *your* `sequence_logprob`, and checks your greedy decoder against `model.generate`.

## Self-check

1. With `input_ids` of shape (4, 12), what shape do `logits`, `token_logprobs` and `sequence_logprob` have?
2. Why do we drop the prompt tokens when computing log π(y|x)?
3. Why left-padding for batched generation?
4. Why do we sum log-probs rather than multiply probabilities?

**Connects to:** SFT loss masking (Day 11), DPO and GRPO losses (Day 12), every TRL trainer (Phase 2).
