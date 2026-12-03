"""Solutions for Day 10: tokens, padding, causal-LM shift, sequence log-probs, decoding."""
import torch


def simple_chat_template(messages, add_generation_prompt=False):
    """Render messages ([{"role", "content"}, ...]) as text, one block per message:

        "<|im_start|>{role}\n{content}<|im_end|>\n"

    If add_generation_prompt, append "<|im_start|>assistant\n" so the model writes the reply.
    (This is the ChatML layout SmolLM2/Qwen use; tokenizer.apply_chat_template does this for real.)
    """
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def pad_batch(seqs, pad_id, side="right"):
    """List of 1-D lists of token ids -> (input_ids, attention_mask), both long tensors (B, T_max).

    attention_mask is 1 for real tokens and 0 for padding. side is "right" or "left"
    (left padding is what you use for batched generation).
    """
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        sl = slice(0, len(s)) if side == "right" else slice(T - len(s), T)
        ids[i, sl] = torch.tensor(s, dtype=torch.long)
        mask[i, sl] = 1
    return ids, mask


def token_logprobs(logits, input_ids):
    """Log-prob of each next token under a causal LM.

    logits: (B, T, V), where logits[:, t] predicts token t+1. input_ids: (B, T).
    Return (B, T-1): out[b, t] = log p(input_ids[b, t+1] | input_ids[b, :t+1]).
    """
    # Hint: shift: logits[:, :-1] pairs with input_ids[:, 1:]; then log_softmax + gather.
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    return logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def sequence_logprob(logits, input_ids, completion_mask):
    """Sum of log-probs of the COMPLETION tokens only, per sequence -> shape (B,).

    completion_mask: (B, T), 1 where input_ids is a completion token (not prompt, not padding).
    This is log pi(y | x), the quantity that DPO, GRPO and KL penalties are built on.
    """
    lp = token_logprobs(logits, input_ids)
    return (lp * completion_mask[:, 1:].to(lp.dtype)).sum(-1)


def completion_mask_from_lengths(prompt_lens, attention_mask):
    """1 for tokens at position >= prompt_len that are not padding (right-padded batch). Long (B, T)."""
    T = attention_mask.shape[1]
    pos = torch.arange(T).unsqueeze(0)  # (1, T)
    return ((pos >= torch.as_tensor(prompt_lens).unsqueeze(1)) & attention_mask.bool()).long()


@torch.no_grad()
def greedy_generate(model_fn, prompt_ids, max_new_tokens, eos_id):
    """Greedy decoding for ONE sequence. model_fn(ids (1, T)) -> logits (1, T, V).

    prompt_ids: list of ints. Return the list of generated ids (without the prompt),
    stopping after eos_id is produced (include it) or after max_new_tokens.
    """
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    out = []
    for _ in range(max_new_tokens):
        nxt = int(model_fn(ids)[0, -1].argmax())
        out.append(nxt)
        if nxt == eos_id:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    """Sample one token id from a 1-D logits vector (V,), with temperature and optional top-k.

    temperature == 0 means greedy (argmax). Return an int.
    """
    if temperature == 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator))
