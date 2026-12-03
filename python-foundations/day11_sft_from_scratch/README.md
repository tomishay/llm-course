# Day 11 · SFT from scratch

**Goal:** implement supervised fine-tuning yourself: tokenise prompt/response pairs, mask the prompt out of the loss, pad and collate, shift, train. After this, `SFTTrainer` stops being a black box.

**Plan (60 min):** 10 min notes · 40 min `ex11.py` · 10 min self-check + `python progress.py 11`.

The model is a tiny character-level GRU language model (`TinyLM`, provided) so everything trains on a laptop CPU in seconds. The task is memorising 16 country → capital pairs. The *pipeline* is identical to fine-tuning a 1B-parameter transformer; only the model and tokenizer change.

## 1. The SFT recipe

1. **Format:** prompt + response + `<eos>`. With chat models the prompt is the chat-templated conversation (Day 10). `<eos>` (or `<|im_end|>`) teaches the model to *stop*.
2. **Labels:** a copy of `input_ids` with every prompt token replaced by **−100**. `F.cross_entropy(..., ignore_index=-100)` skips those, so the model is graded only on what it should generate. This is "completion-only" or "assistant-only" loss.
3. **Collate:** right-pad `input_ids` with the pad id, `labels` with −100 (padding never counts), and build `attention_mask`.
4. **Shift:** logits at position t predict token t+1, so compare `logits[:, :-1]` with `labels[:, 1:]`. HF models do this shift inside `model(input_ids, labels=labels)`. Today you do it yourself.
5. **Loop:** Day 8's loop, unchanged.

## 2. Three things that go wrong in real SFT

- **Forgetting the mask:** the model also learns to generate *prompts*, wasting capacity, and for chat data it learns to imitate the user.
- **Missing `<eos>`:** the model never learns to stop and rambles at inference.
- **Template mismatch:** training with one chat template and serving with another.

## 3. The same thing in TRL (preview of Phase 2)

```python
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

ds = Dataset.from_list([{"prompt": p, "completion": r} for p, r in DATA])
trainer = SFTTrainer(
    model="HuggingFaceTB/SmolLM2-135M",
    train_dataset=ds,
    args=SFTConfig(output_dir="out", max_steps=100),
)
trainer.train()
```

For prompt/completion datasets TRL masks the prompt for you (the `completion_only_loss` option; for `messages` datasets there's `assistant_only_loss`). Option names move between TRL versions, so check the docs for the version you install. Everything in that call is something you wrote by hand today.

## Exercises (`ex11.py`)

`CharTokenizer` (`vocab_size`, `encode`, `decode`), `build_example`, `collate`, `sft_loss`, `train_sft`, `exact_match`. `DATA`, `TinyLM` and `generate` are provided. The test expects ≥90% exact-match recall after 400 steps (the reference solution reaches 100%).

**Experiment (if time):** train once with the prompt mask removed (labels = input_ids). Does exact match change? Does the loss curve? Why?

## Self-check

1. In `build_example("ab:", "c")`, why is the label at the `:` position −100, even though the model's prediction *at* `:` is what produces `c`? (Hint: the shift happens in the loss.)
2. Why pad labels with −100 rather than the pad id?
3. What does `ignore_index` do to the denominator of the mean?
4. Which of today's functions would change for a 1B transformer with a BPE tokenizer, and which stay the same?

**Connects to:** DPO's chosen/rejected pairs (Day 12), TRL `SFTTrainer` and LoRA (Phase 2, smol-course unit 1).
