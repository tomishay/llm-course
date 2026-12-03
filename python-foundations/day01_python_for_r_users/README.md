# Day 1 · Python for R users

**Goal:** rewire the R habits that will silently bite you in Python: 0-based indexing, reference semantics, and loops/comprehensions in place of vectorised base types.

**Plan (60 min):** 15 min read and try the snippets in `ipython` · 35 min exercises in `ex01.py` · 10 min self-check and `python progress.py 1`.

## 1. The R → Python translation table

| R | Python | Note |
|---|---|---|
| `x <- 5` | `x = 5` | |
| `TRUE`, `FALSE`, `NULL`, `NA` | `True`, `False`, `None`, `None` / `float("nan")` | there is no built-in NA; numpy/pandas add `np.nan`, `pd.NA` |
| `c(1, 2, 3)` | `[1, 2, 3]` (list) | a list is **not** vectorised: `[1, 2] * 2 == [1, 2, 1, 2]` |
| `list(a = 1, b = "x")` | `{"a": 1, "b": "x"}` (dict) | `d["a"]`, `d.get("a", default)` |
| `x[1]` | `x[0]` | **0-based** |
| `x[2:4]` | `x[1:4]` | slices are **start-inclusive, end-exclusive** |
| `x[length(x)]` | `x[-1]` | negative index counts from the end (in R it *drops*!) |
| `seq_len(n)`, `1:n` | `range(n)`, `range(1, n + 1)` | `range` is lazy |
| `length(x)` | `len(x)` | |
| `x %in% y` | `x in y` | |
| `paste0("a", i)`, `sprintf` | `f"a{i}"`, `f"{v:.3f}"` | f-strings |
| `sapply(x, f)` | `[f(v) for v in x]` | list comprehension |
| `Filter(p, x)` | `[v for v in x if p(v)]` | |
| `table(x)` | `collections.Counter(x)` | or a dict by hand |
| `library(pkg)` | `import pkg` / `from pkg import thing` | |
| `{ ... }` blocks | indentation (4 spaces) | indentation *is* syntax |

## 2. The big one: references, not copies

R is copy-on-modify: change a vector inside a function and the caller never notices. Python passes **references to the same object**:

```python
def bad(xs):
    xs.append(99)      # mutates the caller's list!

a = [1, 2]
bad(a)
a                      # [1, 2, 99]
b = a                  # b is the SAME list, not a copy
b.append(0); a         # [1, 2, 99, 0]
c = list(a)            # an actual (shallow) copy; also a.copy() or a[:]
```

Immutable types (`int`, `float`, `str`, `tuple`) can't be changed in place, so they behave R-like. Mutable ones (`list`, `dict`, `set`, numpy arrays, torch tensors) don't. This matters a lot later: a torch tensor you "modify in place" inside a function is the one your optimizer holds.

**The mutable-default trap.** Defaults are evaluated *once*, when the function is defined:

```python
def f(x, acc=[]):     # this single list is shared across all calls
    acc.append(x); return acc
f(1); f(2)            # [1, 2]  (surprise)
```

Use `acc=None` and create the list inside.

## 3. Loops and comprehensions instead of vectorisation

Plain Python containers aren't vectorised. You either write a comprehension (fine for small data, config wrangling, text) or move to numpy/torch (Day 4+) for numbers.

```python
squares = [x**2 for x in range(10) if x % 2 == 0]
inv = {v: k for k, v in mapping.items()}          # dict comprehension
for i, x in enumerate(xs): ...                    # like seq_along
for a, b in zip(xs, ys): ...                      # walk two lists together
```

## 4. Tooling you'll use all course

- `ipython` (or a Jupyter notebook) is your R console. `x?` shows help, like `?x`.
- Run a day's tests: `pytest day01_python_for_r_users` (from `python-foundations/`), or `python progress.py 1`.
- Read test failures from the bottom up: the last lines say which assert failed and with what values.

## Exercises (`ex01.py`)

`r_slice`, `word_counts`, `squares_of_evens`, `normalize`, `add_one`, `append_to`, `format_metric`, `nested_get`. Each docstring says what to return. Fill in the bodies; don't edit the tests.

## Self-check (answer without running code, then verify in ipython)

1. `xs = [10, 20, 30, 40]`. What are `xs[1]`, `xs[-1]`, `xs[1:3]`?
2. `a = {"lr": 1e-3}; b = a; b["lr"] = 0.1`. What is `a["lr"]`? How would you make `b` independent?
3. Why does `[1, 2, 3] * 2` not give `[2, 4, 6]`? What would?
4. Rewrite `sapply(1:5, function(i) i^2)` as a comprehension.

**Connects to:** config dicts for training runs (Day 3), dataset records as lists of dicts (Day 5, 11).
