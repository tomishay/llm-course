# Day 9 · RL in PyTorch: environment API and REINFORCE

**Goal:** you know the theory, so today is about the *code shape* of RL: the Gymnasium environment API, sampling with `torch.distributions`, building a surrogate loss whose gradient is the policy gradient, and keeping advantages out of the graph.

**Plan (60 min):** 10 min notes · 40 min `ex09.py` · 10 min self-check + `python progress.py 9`.

## 1. The Gymnasium API

```python
obs, info = env.reset(seed=0)
while True:
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

- `terminated`: the MDP reached a terminal state, so bootstrapping stops (V = 0).
- `truncated`: a time limit cut the episode. The state isn't terminal, and value-based methods *should* bootstrap here. Mixing the two up is a classic bug.

You'll implement `LineWorld` yourself, so no dependency. The real library is `pip install gymnasium`. Same API, with `env.action_space`/`env.observation_space` added.

**Why this matters for LLMs:** "RL environments" for LLM post-training (verifiers, tool-use sandboxes, the environments in Burtenshaw's chapter 6) keep this reset/step/reward structure. The observation is the conversation so far, the action is generated text, and the reward comes from a verifier or a reward model.

## 2. Sampling and log-probs

```python
dist = torch.distributions.Categorical(logits=policy(obs_t))
a = dist.sample()           # no gradient through the sample itself
logp = dist.log_prob(a)     # differentiable w.r.t. the policy parameters
```

## 3. The surrogate loss

The policy-gradient theorem says ∇J = E[Σ_t ∇log π(a_t|s_t) · A_t]. In code you build a scalar whose gradient equals that (with a minus sign, because optimizers minimise):

```python
loss = -(log_probs * advantages.detach()).mean()
```

The `.detach()` matters: the advantage is a *weight*, not something to differentiate. Day 7's `stop_gradient_demo` was this pattern. The same structure, with clipping and per-token log-probs, is PPO's and GRPO's loss (Day 12).

## 4. Baselines

Subtracting a baseline b from G_t keeps the gradient unbiased and lowers its variance. Today: a running mean of episode returns. On Day 12: GRPO's *group mean* baseline, where you sample several completions for the same prompt and compare them with each other.

## Exercises (`ex09.py`)

`LineWorld.reset/step`, `PolicyNet` (`forward`, `act`), `rollout`, `returns_to_go`, `reinforce_loss`, `train_reinforce`. The test trains for 300 episodes and expects the policy to walk right reliably (return > 0.9, optimum ≈ 0.95).

**Experiment (if time):** plot `train_reinforce` returns with and without the baseline (set it to 0) over 5 seeds. Use pandas from Day 5 for the summary.

## Self-check

1. Why is `G` detached in `reinforce_loss`? What would the gradient be if it weren't?
2. What's the difference between `terminated` and `truncated`, and which methods care?
3. In `PolicyNet.act`, why does `dist.sample()` not need a gradient?
4. Map each piece to an LLM: what are the "observation", "action", "log_prob" and "episode"?

**Connects to:** sequence log-probs (Day 10), GRPO/PPO-clip losses (Day 12). Phase 2 options: Gymnasium + PPO, or TRL's `GRPOTrainer`.
