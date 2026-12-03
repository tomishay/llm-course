"""Exercises for Day 2: functions, iteration, errors."""


def discounted_returns(rewards, gamma):
    """Return G_t = r_t + gamma * G_{t+1} for every t (the RL return), as a list.

    discounted_returns([1, 1, 1], 0.5) -> [1.75, 1.5, 1.0]
    """
    # Hint: walk the rewards backwards with reversed(), then reverse the result.
    raise NotImplementedError("TODO: your code here")


def running_mean(xs):
    """Cumulative mean, like dplyr::cummean. running_mean([2, 4, 6]) -> [2.0, 3.0, 4.0]"""
    raise NotImplementedError("TODO: your code here")


def batched(iterable, n):
    """Yield lists of up to n consecutive items. The last batch may be shorter.

    list(batched(range(5), 2)) -> [[0, 1], [2, 3], [4]]
    Must be a generator (use `yield`) so it works on huge or infinite streams.
    """
    raise NotImplementedError("TODO: your code here")


def make_counter(start=0):
    """Return a function that returns start, start+1, start+2, ... on successive calls.

    c = make_counter(5); c(), c() -> 5, 6
    """
    # Hint: a closure. Use `nonlocal` to rebind a variable from the enclosing function.
    raise NotImplementedError("TODO: your code here")
def merge_config(base, **overrides):
    """Return a NEW dict: base updated with overrides. Unknown keys raise KeyError.

    merge_config({"lr": 1e-3, "bs": 8}, lr=0.1) -> {"lr": 0.1, "bs": 8}
    merge_config({"lr": 1e-3}, lrr=0.1) -> KeyError (typo protection)
    """
    raise NotImplementedError("TODO: your code here")


def parse_floats(strings):
    """Parse each string to float; return (values, bad) where bad lists the unparseable strings.

    parse_floats(["1.5", "x", "2"]) -> ([1.5, 2.0], ["x"])
    """
    # Hint: try / except ValueError, like tryCatch in R.
    raise NotImplementedError("TODO: your code here")


def top_k(scores, k):
    """Return the k keys with the highest values, best first (ties: any order).

    top_k({"a": 1, "b": 5, "c": 3}, 2) -> ["b", "c"]
    """
    # Hint: sorted(..., key=lambda kv: ..., reverse=True)
    raise NotImplementedError("TODO: your code here")


def compose(*fns):
    """compose(f, g, h)(x) == h(g(f(x))): apply the functions left to right, like a %>% pipe.

    compose()(x) == x.
    """
    raise NotImplementedError("TODO: your code here")
