# Day 12 · DPO and GRPO as tensor code

**Goal:** write the two losses that dominate open post-training today, preference optimisation (DPO) and group-relative policy optimisation (GRPO), as plain PyTorch on top of Day 10's sequence log-probs. You know the math. Today is about getting shapes, `detach`, and reference models right.

**Plan (60 min):** 10 min notes · 40 min `ex12.py` · 10 min final self-assessment + `python progress.py 12`.

## 1. The toy "LLM"

`TabularPolicy` keeps one logit per (prompt, response) pair, so log π(y|x) is just a row of a log-softmax. It's a stand-in that lets you train in milliseconds. To use a real model you swap `policy.logp_of(prompts, responses)` for Day 10's `sequence_logprob(model(ids).logits, ids, completion_mask)`. Nothing else changes.

## 2. DPO

Given preference triples (x, y_w, y_l) and a frozen reference π_ref (usually the SFT model):

```
margin = β · [(log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x))]
loss   = −log σ(margin)
```

Implementation notes:
- Reference log-probs are computed under `torch.no_grad()` (or precomputed once). The reference must be a **frozen deep copy** (`copy.deepcopy` + `requires_grad_(False)`). If it shares tensors with the policy, it moves during training.
- At initialisation policy = reference, so loss = log 2 ≈ 0.693. That makes a free sanity check for any DPO run.
- The "implicit rewards" β·(log π − log π_ref) are what TRL logs as `rewards/chosen`, `rewards/rejected`, `rewards/margins`. Detach them before logging.

## 3. GRPO

For each prompt, sample a **group** of G responses, score them with a reward function (a verifier, unit tests, a reward model), and use the group as its own baseline:

```
A_i = (r_i − mean(r_group)) / (std(r_group) + ε)
loss = −mean( min(ρ_i A_i, clip(ρ_i, 1−ε, 1+ε) A_i) ) + β_KL · KL(π ‖ π_ref)
ρ_i = π(y_i|x) / π_old(y_i|x)
```

- No value network: the group mean replaces the critic (compare Day 9's running-mean baseline).
- If every response in a group gets the same reward, the advantages are all 0 and the group contributes no gradient. This is why task difficulty and group size matter so much in practice.
- With one gradient step per sampled batch, π_old = π, so ρ = 1 and the clipping does nothing. It starts to matter when you reuse a batch for several updates.
- Real implementations apply this **per token** and then average (and the choice of averaging is itself a research topic: per-sequence vs per-token normalisation). Today it's per sequence.
- `kl_k3` is the low-variance, always non-negative KL estimator used in the GRPO paper.

## Exercises (`ex12.py`)

`dpo_loss`, `group_advantages`, `clipped_surrogate`, `kl_k3`, `TabularPolicy`, `frozen_copy`, `train_dpo`, `train_grpo`. The GRPO test is a tiny "verifiable rewards" task: 6 prompts with one correct answer each among 10. Reward is 1 iff correct, and the policy should go from ~10% to >90%.

## Final self-assessment (feeds Phase 2)

Rate each 1–5 in your `progress.py` notes for today, e.g. `notes: "dpo 4, grpo 3, hf 2, ..."`:

| Area | Covered on | 
|---|---|
| Core Python (types, mutability, functions, classes) | Days 1–3 |
| numpy and broadcasting | Day 4 |
| pandas / data wrangling | Day 5 |
| PyTorch autograd and training loops | Days 7–8 |
| RL code (envs, policy gradient) | Days 6, 9 |
| Tokenisation, padding, log-probs | Day 10 |
| SFT pipeline | Day 11 |
| DPO / GRPO losses | Day 12 |

Then answer in one line each:
1. Which day took longest relative to the hour?
2. What do you want Phase 2 to build: real-model SFT/DPO/GRPO with TRL, an RL-environment track with Gymnasium + PPO, LLM application work (APIs, RAG, evals; Chip Huyen's book), or research-code skills (configs, logging, multi-GPU, testing)?

**Connects to:** Phase 2. The smol-course repo's units on instruction tuning, preference alignment and evaluation pick up right here with real models.
