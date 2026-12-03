# Day 3 · Classes, dataclasses, and type hints

**Goal:** read and write the classes that PyTorch, Hugging Face and RL libraries are built on: `nn.Module`, `Dataset`, environments, `TrainingArguments`-style configs, schedulers.

**Plan (60 min):** 15 min notes · 35 min `ex03.py` · 10 min self-check + `python progress.py 3`.

## 1. From R's object systems to Python classes

| R | Python |
|---|---|
| S3: `structure(list(...), class = "foo")` + `print.foo` | `class Foo:` with `__repr__` |
| R6: `Foo$new(x)`, `self$x`, mutable | `Foo(x)`, `self.x`. Python objects are mutable reference objects, like R6 |
| `inherits(x, "foo")` | `isinstance(x, Foo)` |
| `NextMethod()` / `super$method()` | `super().method()` |

```python
class Agent:
    def __init__(self, n_actions, epsilon=0.1):   # constructor
        self.n_actions = n_actions                # attributes live on self
        self.epsilon = epsilon

    def act(self, obs):                           # method: first arg is always self
        ...

    def __repr__(self):                           # what print()/the REPL shows
        return f"Agent(n_actions={self.n_actions})"
```

**Dunder methods** let your objects plug into Python syntax: `__len__` → `len(x)`, `__getitem__` → `x[i]`, `__call__` → `x(...)`, `__iter__` → `for v in x`. PyTorch relies on this: `model(x)` calls `model.__call__`, which runs your `forward`. A `Dataset` is anything with `__len__` and `__getitem__`.

`@property` makes a method read like an attribute (`stat.std`, no parentheses).

## 2. Dataclasses for configs

```python
from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    lr: float = 1e-3
    tags: list[str] = field(default_factory=list)   # mutable default, done right (Day 1!)
```

You get `__init__`, `__repr__` and `__eq__` for free. `__post_init__` is where you validate. HF's `TrainingArguments` and TRL's `SFTConfig`/`DPOConfig`/`GRPOConfig` are dataclasses, so you'll spend a lot of time reading these.

`NamedTuple` is a light, immutable record (`Transition(obs, action, reward, ...)`), handy for RL transitions.

## 3. Type hints

`def f(x: float, xs: list[int]) -> dict[str, float]:` Hints are **not enforced** at runtime. They're documentation that your editor and `mypy` check. Read them in library code to learn what goes in and out.

## 4. Modules and packages

Any `.py` file is a module: `import sol03` or `from sol03 import TrainConfig`. A folder with `__init__.py` is a package. Guard script code with

```python
if __name__ == "__main__":
    main()
```

so importing the file doesn't run it. R has no direct equivalent.

## Exercises (`ex03.py`)

`TrainConfig` (`__post_init__` validation, methods), `RunningStat` (Welford's online mean/variance, `@property`), `ReplayBuffer` (`deque`, `__len__`, sampling), `LinearWarmup` (`__call__`, `__repr__`), `CosineDecay` (inheritance and `super()`).

## Self-check

1. What does `self` refer to? What happens if you forget it in a method signature?
2. Why must `tags` use `field(default_factory=list)`?
3. `model(x)` vs `model.forward(x)` in PyTorch: which one should you call, and why might they differ? (Guess now; Day 8 confirms.)
4. What's one advantage of `RunningStat` over storing all rewards and calling `np.std` at the end?

**Connects to:** `nn.Module` and `Dataset` (Day 8), environments (Day 9), TRL config dataclasses (Phase 2).
