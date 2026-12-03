# Day 6 · Week-1 project: multi-armed bandits

**Goal:** put Days 1–5 together (classes, numpy, generators of experience, logging results) on a problem you know well, so the Python is the only new thing. You'll also write your first policy-gradient update.

**Plan (60 min):** 5 min read · 40 min `ex06.py` · 15 min experiment + week-1 self-check + `python progress.py 6`.

## What you build

| Class / function | What it practises |
|---|---|
| `BernoulliBandit` | `__init__`, `@property`, `np.random.default_rng` |
| `EpsilonGreedy` | numpy state arrays, incremental mean |
| `UCB1(EpsilonGreedy)` | inheritance, `super().__init__`, `np.flatnonzero`, broadcasting |
| `SoftmaxPolicy` | stable softmax (Day 4), the gradient-bandit update `H += α (r − b)(1[a] − π)` |
| `run`, `cumulative_regret` | the agent–environment loop; vectorised regret |

The `SoftmaxPolicy` update is REINFORCE with a baseline for a one-step problem: ∇log π(a) for a softmax over preferences is `one_hot(a) − π`. On Day 9 autograd computes that gradient for you, through a neural network.

## Notes

- **Duck typing.** `run` doesn't care what class `agent` is, only that it has `select()` and `update(arm, reward)`. That's how Gym-style environments and HF trainers interoperate: by sharing method names, not by sharing a base class.
- **Seeding.** Each object owns its own `rng = np.random.default_rng(seed)`. Avoid the global `np.random.seed`: separate generators make experiments reproducible and independent.
- `int(np.argmax(...))`: convert numpy scalars to Python ints when they're used as indices or labels elsewhere. It avoids surprising dtypes in logs.

## Experiment (15 min, after tests pass)

In `ipython`, compare the three agents on `BernoulliBandit([0.1, 0.2, 0.3, 0.4, 0.9])` over 10 seeds and 2,000 steps. Put the results in a pandas DataFrame (`agent`, `seed`, `final_regret`) and `groupby("agent").agg(["mean", "std"])`. Which wins? How does ε change things? Write two sentences in the progress notes.

## Week-1 self-check

Answer honestly, 1 (shaky) to 5 (fluent). Put the weakest one in your `progress.py` notes so Phase 2 can revisit it.

1. Reading a stack trace and finding the line that failed.
2. 0-based slicing and negative indices.
3. Mutability: when a function changes its caller's data.
4. Writing a class with `__init__`, methods, and a property.
5. Comprehensions and generators.
6. numpy shapes, `axis`, broadcasting, fancy indexing.
7. pandas groupby / agg / transform.

**Connects to:** policy gradient with autograd (Day 9), GRPO's group baseline (Day 12).
