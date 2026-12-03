# Day 2 · Functions, iteration, errors

**Goal:** write the small functions every ML codebase is made of: generators that stream batches, closures, `*args/**kwargs` for configs, and error handling.

**Plan (60 min):** 15 min notes · 35 min `ex02.py` · 10 min self-check + `python progress.py 2`.

## 1. Function signatures

```python
def train(model, data, lr=1e-3, *, epochs=1, **extra):
    ...
```

- Positional and keyword arguments work like R's, but there's **no partial matching** (`ep=` won't match `epochs`).
- Everything after `*` must be passed by name. Libraries use this a lot (`Trainer(model=..., args=...)`).
- `*args` collects extra positional arguments into a tuple, `**kwargs` collects extra named ones into a dict. That's R's `...`, except you can inspect it like any dict.
- `f(*xs)` / `f(**d)` *unpack* a list/dict into arguments, like `do.call(f, d)`.
- `lambda x: x + 1` is `function(x) x + 1` (or `\(x) x + 1`). Keep lambdas to one expression.

## 2. Iteration protocols and generators

Anything you can loop over is an *iterable*. A **generator** is a function with `yield`: it produces values lazily, one at a time, and remembers where it stopped. Data loaders, dataset streaming, and RL rollouts are all built this way.

```python
def rollout(env, policy):
    obs = env.reset()
    while True:
        a = policy(obs)
        obs, r, done = env.step(a)
        yield obs, a, r
        if done:
            return
```

Useful builtins: `enumerate`, `zip`, `reversed`, `sorted(key=...)`, `sum`, `any`, `all`, `min/max(key=...)`, and from `itertools`: `islice`, `count`, `chain`.

## 3. Closures and scope

A function defined inside another captures the outer variables (same as R). To *reassign* a captured variable you must declare it `nonlocal` (R's `<<-`). You'll see closures in learning-rate schedules and hooks.

## 4. Errors

```python
try:
    x = float(s)
except ValueError as e:      # catch specific exceptions, never a bare `except:`
    log(e)
else:
    ...                      # runs only if no exception
finally:
    ...                      # always runs (cleanup)

raise KeyError("unknown config key 'lrr'")   # like stop()
```

`assert cond, "message"` is a cheap sanity check (`stopifnot`). Use it for shape checks while developing.

## 5. Discounted return (your first RL function)

G_t = r_t + γ·G_{t+1}. Computing it backwards is O(T), versus O(T²) for the naïve double sum. You'll redo it in torch on Day 9.

## Exercises (`ex02.py`)

`discounted_returns`, `running_mean`, `batched` (generator), `make_counter` (closure), `merge_config` (`**kwargs`), `parse_floats` (try/except), `top_k` (sorted with key), `compose` (`*args` + higher-order functions).

## Self-check

1. What's the difference between `return` and `yield`? What does calling a generator function return?
2. You call `f(lr=0.1)` on `def f(**kw)`. What is `kw`?
3. Why should `merge_config` raise on unknown keys instead of silently adding them?
4. Write `discounted_returns` for γ=1 using `itertools.accumulate` (optional stretch).

**Connects to:** `batched` → `DataLoader` (Day 8); `discounted_returns` → REINFORCE (Day 9); `merge_config` → training configs (Day 3).
