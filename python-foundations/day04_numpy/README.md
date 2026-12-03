# Day 4 · NumPy: arrays, broadcasting, indexing

**Goal:** get back the vectorised thinking you have in R, with numpy's rules. Everything here carries over almost verbatim to PyTorch tensors (Day 7).

**Plan (60 min):** 15 min notes · 35 min `ex04.py` · 10 min self-check + `python progress.py 4`.

## 1. R → numpy

| R | numpy (`import numpy as np`) |
|---|---|
| `c(1, 2, 3)` | `np.array([1, 2, 3])` |
| `matrix(1:6, nrow = 2)` (fills by **column**) | `np.arange(1, 7).reshape(2, 3)` (fills by **row**) |
| `dim(X)` | `X.shape` (a tuple) |
| `X %*% Y`, `t(X)`, `solve(A, b)` | `X @ Y`, `X.T`, `np.linalg.solve(A, b)` |
| `X * Y` (elementwise) | `X * Y` |
| `colMeans(X)`, `rowSums(X)` | `X.mean(axis=0)`, `X.sum(axis=1)` |
| `apply(X, 2, sd)` | `X.std(axis=0, ddof=1)` (numpy defaults to `ddof=0`!) |
| `X[1, ]` (drops to vector) | `X[0]` or `X[0, :]` (also drops) · keep 2-D with `X[0:1]` |
| `X[X > 0]` | `X[X > 0]` |
| `which(x > 0)` | `np.flatnonzero(x > 0)` or `np.where(x > 0)[0]` |
| `ifelse(c, a, b)` | `np.where(c, a, b)` |
| `rnorm(n)`, `set.seed(1)` | `rng = np.random.default_rng(1); rng.normal(size=n)` |

**`axis` = the dimension that gets collapsed.** `X.sum(axis=0)` sums *down* the rows, giving one number per column (`colSums`). `keepdims=True` keeps the collapsed axis with length 1, which makes the result broadcast back against `X`.

## 2. Broadcasting (vs. R's recycling)

R recycles silently, sometimes with only a warning. numpy aligns shapes **from the right**: two dimensions are compatible if they're equal or one of them is 1.

```
X:          (100, 4)
X.mean(0):       (4,)    -> treated as (1, 4) -> stretched to (100, 4)   OK
A[:, None, :]  (n, 1, d)
B[None, :, :]  (1, m, d)  -> difference has shape (n, m, d)              OK
(100, 4) vs (100,)        -> ERROR: align right, 4 vs 100
```

`None` (or `np.newaxis`) inserts a length-1 axis. Always write the shapes in a comment when a line does something clever.

## 3. Fancy indexing

`probs[np.arange(n), actions]` picks one element per row: row `i`, column `actions[i]`. This "gather" is the core move in every policy-gradient loss and every LLM log-prob computation: you have a distribution over actions/tokens and you need the probability of the one that was actually taken.

## 4. Views vs copies, and dtypes

- Slicing (`X[1:3]`) returns a **view**: writing to it changes `X`. Fancy/boolean indexing returns a copy. Use `.copy()` when in doubt (Day 1's reference semantics again).
- `float64` is the default. Deep learning uses `float32` (or bf16), so expect `.astype(np.float32)`.

## 5. Numerical stability: logsumexp and softmax

`exp(1000)` overflows. Since softmax(x) = softmax(x − c) for any constant c, subtract the max first. Same trick for log-sum-exp. Log-probabilities, not probabilities, are what you'll handle in post-training, because products of many token probabilities underflow to 0.

## Exercises (`ex04.py`)

`standardize`, `logsumexp`, `softmax`, `one_hot`, `gather`, `pairwise_sq_dists` (broadcasting), `masked_mean` (padding-aware averaging), `moving_average` (cumsum trick). **No Python loops** in any of them.

## Self-check

1. Shapes: `(3, 1) + (4,)` gives what? `(3, 4) @ (4,)`? `(2, 3) * (2,)`?
2. Why does `softmax(x - x.max())` equal `softmax(x)`?
3. After `v = X[0]; v[0] = 99`, has `X` changed? After `v = X[[0]]; v[0] = 99`?
4. Write the one-liner for "log-prob of the chosen action" given `logits` (n, k) and `actions` (n,), using your functions.

**Connects to:** tensors and autograd (Day 7), token log-probs (Day 10), masked losses (Day 11).
