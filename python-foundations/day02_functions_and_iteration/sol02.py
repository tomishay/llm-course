"""Solutions for Day 2: functions, iteration, errors."""


def discounted_returns(rewards, gamma):
    """Return G_t = r_t + gamma * G_{t+1} for every t (the RL return), as a list.

    discounted_returns([1, 1, 1], 0.5) -> [1.75, 1.5, 1.0]
    """
    # Hint: walk the rewards backwards with reversed(), then reverse the result.
    out, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return out[::-1]


def running_mean(xs):
    """Cumulative mean, like dplyr::cummean. running_mean([2, 4, 6]) -> [2.0, 3.0, 4.0]"""
    out, total = [], 0.0
    for i, x in enumerate(xs, start=1):
        total += x
        out.append(total / i)
    return out


def batched(iterable, n):
    """Yield lists of up to n consecutive items. The last batch may be shorter.

    list(batched(range(5), 2)) -> [[0, 1], [2, 3], [4]]
    Must be a generator (use `yield`) so it works on huge or infinite streams.
    """
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def make_counter(start=0):
    """Return a function that returns start, start+1, start+2, ... on successive calls.

    c = make_counter(5); c(), c() -> 5, 6
    """
    # Hint: a closure. Use `nonlocal` to rebind a variable from the enclosing function.
    nxt = start

    def counter():
        nonlocal nxt
        nxt += 1
        return nxt - 1

    return counter


def merge_config(base, **overrides):
    """Return a NEW dict: base updated with overrides. Unknown keys raise KeyError.

    merge_config({"lr": 1e-3, "bs": 8}, lr=0.1) -> {"lr": 0.1, "bs": 8}
    merge_config({"lr": 1e-3}, lrr=0.1) -> KeyError (typo protection)
    """
    unknown = set(overrides) - set(base)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return {**base, **overrides}


def parse_floats(strings):
    """Parse each string to float; return (values, bad) where bad lists the unparseable strings.

    parse_floats(["1.5", "x", "2"]) -> ([1.5, 2.0], ["x"])
    """
    # Hint: try / except ValueError, like tryCatch in R.
    values, bad = [], []
    for s in strings:
        try:
            values.append(float(s))
        except ValueError:
            bad.append(s)
    return values, bad


def top_k(scores, k):
    """Return the k keys with the highest values, best first (ties: any order).

    top_k({"a": 1, "b": 5, "c": 3}, 2) -> ["b", "c"]
    """
    # Hint: sorted(..., key=lambda kv: ..., reverse=True)
    return [key for key, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]]


def compose(*fns):
    """compose(f, g, h)(x) == h(g(f(x))): apply the functions left to right, like a %>% pipe.

    compose()(x) == x.
    """
    def piped(x):
        for f in fns:
            x = f(x)
        return x

    return piped
