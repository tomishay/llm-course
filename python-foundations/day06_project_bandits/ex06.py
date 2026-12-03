"""Exercises for Day 6: week-1 project, multi-armed bandits with numpy and classes."""
import numpy as np


class BernoulliBandit:
    """k arms; pulling arm a returns 1 with probability probs[a], else 0."""

    def __init__(self, probs, seed=0):
        """Store probs as a float numpy array (self.probs) and self.rng = np.random.default_rng(seed)."""
        raise NotImplementedError("TODO: your code here")

    @property
    def n_arms(self):
        """Number of arms."""
        raise NotImplementedError("TODO: your code here")

    def pull(self, arm):
        """Return a reward of 1.0 or 0.0."""
        raise NotImplementedError("TODO: your code here")


class EpsilonGreedy:
    """With prob. epsilon pick a random arm, else the arm with the highest estimated value."""

    def __init__(self, n_arms, epsilon=0.1, seed=0):
        # Hint: keep counts and value estimates as numpy arrays of zeros
        """Store epsilon; self.counts and self.values as zero arrays of length n_arms; a seeded self.rng."""
        raise NotImplementedError("TODO: your code here")

    def select(self):
        """Return the chosen arm as a Python int."""
        raise NotImplementedError("TODO: your code here")

    def update(self, arm, reward):
        """Incremental mean: Q <- Q + (r - Q) / N."""
        raise NotImplementedError("TODO: your code here")


class UCB1(EpsilonGreedy):
    """Try every arm once (lowest index first), then pick argmax of Q + c * sqrt(ln t / N)."""

    def __init__(self, n_arms, c=2.0, seed=0):
        """Reuse EpsilonGreedy's constructor (epsilon=0) via super(), then store c."""
        raise NotImplementedError("TODO: your code here")

    def select(self):
        """Untried arm with the lowest index if any; else argmax of the UCB score. Return an int."""
        raise NotImplementedError("TODO: your code here")


class SoftmaxPolicy:
    """Gradient bandit: preferences H, policy pi = softmax(H).

    update: H += lr * (r - baseline) * (one_hot(a) - pi), baseline = running mean reward.
    This is policy gradient in its simplest form; Day 9 does the same with a neural net.
    """

    def __init__(self, n_arms, lr=0.1, seed=0):
        """Preferences self.h (zeros), self.lr, self.baseline = 0.0, step count self.t = 0, seeded self.rng."""
        raise NotImplementedError("TODO: your code here")

    def probs(self):
        """softmax(h), computed stably."""
        raise NotImplementedError("TODO: your code here")

    def select(self):
        """Sample an arm from probs() (rng.choice with p=...). Return an int."""
        raise NotImplementedError("TODO: your code here")

    def update(self, arm, reward):
        """Update the running-mean baseline, then H += lr * (r - baseline) * (one_hot(arm) - pi)."""
        raise NotImplementedError("TODO: your code here")


def run(bandit, agent, steps):
    """Play `steps` rounds (select, pull, update). Return (arms, rewards) as numpy arrays."""
    raise NotImplementedError("TODO: your code here")


def cumulative_regret(bandit, arms):
    """Expected regret: cumsum of (best prob - prob of the chosen arm). No loops."""
    raise NotImplementedError("TODO: your code here")
