"""Solutions for Day 1: Python for R users."""


def r_slice(xs, start, end):
    """Return the elements R would give for xs[start:end] (1-based, both ends inclusive).

    r_slice(["a", "b", "c", "d"], 2, 3) -> ["b", "c"]
    """
    # Hint: Python counts from 0 and slices exclude the end.
    return xs[start - 1:end]


def word_counts(text):
    """Count words like R's table(strsplit(tolower(text), " ")[[1]]), as a dict.

    Split on whitespace and lowercase first. word_counts("a B a") -> {"a": 2, "b": 1}
    """
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


def squares_of_evens(xs):
    """Return the squares of the even numbers in xs, in order, using ONE list comprehension.

    R: (xs[xs %% 2 == 0])^2
    """
    return [x * x for x in xs if x % 2 == 0]


def normalize(scores):
    """Return a NEW dict with each value divided by the sum of all values.

    normalize({"a": 1, "b": 3}) -> {"a": 0.25, "b": 0.75}. Don't change `scores`.
    """
    # Hint: a dict comprehension is {k: ... for k, v in d.items()}
    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}


def add_one(xs):
    """Return a new list with 1 added to every element. The input must NOT change.

    In R, modifying a vector inside a function never touches the caller's copy.
    In Python, lists are shared by reference, so xs.append / xs[i] = ... WOULD.
    """
    return [x + 1 for x in xs]


def append_to(item, bucket=None):
    """Append item to bucket and return bucket. If bucket is not given, start a new list.

    append_to(1) -> [1]; append_to(2) -> [2]  (not [1, 2]!)
    """
    # Hint: never write `bucket=[]` as a default argument. Why? See the README.
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket


def format_metric(name, value, step):
    """Format a training log line like R's sprintf("step %d | %s=%.4f", step, name, value).

    format_metric("loss", 0.123456, 10) -> "step 10 | loss=0.1235"
    """
    # Hint: f-strings, f"{value:.4f}"
    return f"step {step} | {name}={value:.4f}"


def nested_get(d, path, default=None):
    """Follow a list of keys into nested dicts, like config$model$hidden in R.

    nested_get({"model": {"hidden": 64}}, ["model", "hidden"]) -> 64
    Return `default` if any key is missing.
    """
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d
