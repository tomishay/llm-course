"""Optional (15 min): run your Day-10 functions on a real chat model.

    pip install transformers        # once
    python try_it.py                # uses your ex10.py; SOLUTIONS=1 python try_it.py uses sol10.py

Downloads HuggingFaceTB/SmolLM2-135M-Instruct (~270 MB) the first time. Runs on CPU.
"""
import importlib
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

m = importlib.import_module("sol10" if os.getenv("SOLUTIONS") else "ex10")
NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME).eval()

# 1. Chat templates: compare yours with the model's own (look for the default system prompt!)
msgs = [{"role": "user", "content": "What is the capital of France?"}]
real = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("model's template:\n" + real)
print("your template:\n" + m.simple_chat_template(msgs, add_generation_prompt=True))

# 2. Tokens: how the prompt is split up
prompt_ids = tok(real, add_special_tokens=False).input_ids
print(len(prompt_ids), "prompt tokens:", tok.convert_ids_to_tokens(prompt_ids)[-12:])

# 3. Score two candidate answers with YOUR sequence_logprob: log pi(answer | prompt)
answers = ["The capital of France is Paris.", "The capital of France is London."]
seqs = [prompt_ids + tok(a, add_special_tokens=False).input_ids for a in answers]
ids, attn = m.pad_batch(seqs, pad_id=tok.pad_token_id or 0)
cmask = m.completion_mask_from_lengths([len(prompt_ids)] * len(seqs), attn)
with torch.no_grad():
    logits = model(input_ids=ids, attention_mask=attn).logits
for a, lp in zip(answers, m.sequence_logprob(logits, ids, cmask)):
    print(f"log pi({a!r} | prompt) = {lp.item():.2f}")

# 4. Your greedy decoder vs model.generate
eos = tok.convert_tokens_to_ids("<|im_end|>")
mine = m.greedy_generate(lambda x: model(input_ids=x).logits, prompt_ids, 30, eos)
ref = model.generate(torch.tensor([prompt_ids]), max_new_tokens=30, do_sample=False, eos_token_id=eos)
print("yours:", tok.decode(mine))
print("HF   :", tok.decode(ref[0, len(prompt_ids):]))
