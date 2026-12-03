"""Solutions for Day 4: numpy (vectorisation, broadcasting, indexing)."""
import numpy as np


def standardize(X):
    """Column-wise z-scores, like R's scale(X). Use the population std (ddof=0).

    X has shape (n_samples, n_features). Return an array of the same shape.
    """
    # Hint: X.mean(axis=0) has shape (n_features,), and broadcasts against (n, n_features).
    return (X - X.mean(axis=0)) / X.std(axis=0)


def logsumexp(x, axis=-1):
    """Numerically stable log(sum(exp(x))) along axis (that axis is removed).

    Must work for x = [1000, 1000] (naive exp overflows to inf).
    """
    # Hint: subtract the max first: lse(x) = max + log(sum(exp(x - max)))
    mx = x.max(axis=axis, keepdims=True)
    return (mx + np.log(np.exp(x - mx).sum(axis=axis, keepdims=True))).squeeze(axis)


def softmax(x, axis=-1):
    """Numerically stable softmax along axis. Same shape as x; sums to 1 along axis."""
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def one_hot(labels, num_classes):
    """labels: int array of shape (n,). Return float32 array (n, num_classes) with a 1 per row."""
    # Hint: np.eye(num_classes)[labels], or zeros + fancy indexing
    out = np.zeros((len(labels), num_classes), dtype=np.float32)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def gather(probs, actions):
    """probs: (n, n_actions); actions: (n,) ints. Return (n,) with probs[i, actions[i]].

    This "pick the prob of the action taken" step is in every policy-gradient and LLM loss.
    No Python loops.
    """
    return probs[np.arange(len(actions)), actions]


def pairwise_sq_dists(A, B):
    """Squared Euclidean distances between rows: A (n, d), B (m, d) -> (n, m). No loops."""
    # Hint: A[:, None, :] - B[None, :, :] has shape (n, m, d)
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)


def masked_mean(x, mask):
    """Mean of x over entries where mask is True/1. x and mask have the same shape.

    Return 0.0 if the mask is empty. (Used to average per-token losses ignoring padding.)
    """
    mask = mask.astype(x.dtype)
    denom = mask.sum()
    return float((x * mask).sum() / denom) if denom > 0 else 0.0


def moving_average(x, window):
    """Trailing moving average of a 1-D array: output[i] = mean(x[i-window+1 : i+1]).

    Output length is len(x) - window + 1. No Python loops (try np.cumsum).
    """
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    return (c[window:] - c[:-window]) / window
