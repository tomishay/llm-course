"""Solutions for Day 6: week-1 project, multi-armed bandits with numpy and classes."""
import numpy as np


class BernoulliBandit:
    """k arms; pulling arm a returns 1 with probability probs[a], else 0."""

    def __init__(self, probs, seed=0):
        """Store probs as a float numpy array (self.probs) and self.rng = np.random.default_rng(seed)."""
        self.probs = np.asarray(probs, dtype=float)
        self.rng = np.random.default_rng(seed)

    @property
    def n_arms(self):
        """Number of arms."""
        return len(self.probs)

    def pull(self, arm):
        """Return a reward of 1.0 or 0.0."""
        return float(self.rng.random() < self.probs[arm])


class EpsilonGreedy:
    """With prob. epsilon pick a random arm, else the arm with the highest estimated value."""

    def __init__(self, n_arms, epsilon=0.1, seed=0):
        # Hint: keep counts and value estimates as numpy arrays of zeros
        """Store epsilon; self.counts and self.values as zero arrays of length n_arms; a seeded self.rng."""
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.rng = np.random.default_rng(seed)

    def select(self):
        """Return the chosen arm as a Python int."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.values)))
        return int(np.argmax(self.values))

    def update(self, arm, reward):
        """Incremental mean: Q <- Q + (r - Q) / N."""
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class UCB1(EpsilonGreedy):
    """Try every arm once (lowest index first), then pick argmax of Q + c * sqrt(ln t / N)."""

    def __init__(self, n_arms, c=2.0, seed=0):
        """Reuse EpsilonGreedy's constructor (epsilon=0) via super(), then store c."""
        super().__init__(n_arms, epsilon=0.0, seed=seed)
        self.c = c

    def select(self):
        """Untried arm with the lowest index if any; else argmax of the UCB score. Return an int."""
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            return int(untried[0])
        t = self.counts.sum()
        return int(np.argmax(self.values + self.c * np.sqrt(np.log(t) / self.counts)))


class SoftmaxPolicy:
    """Gradient bandit: preferences H, policy pi = softmax(H).

    update: H += lr * (r - baseline) * (one_hot(a) - pi), baseline = running mean reward.
    This is policy gradient in its simplest form; Day 9 does the same with a neural net.
    """

    def __init__(self, n_arms, lr=0.1, seed=0):
        """Preferences self.h (zeros), self.lr, self.baseline = 0.0, step count self.t = 0, seeded self.rng."""
        self.h = np.zeros(n_arms)
        self.lr = lr
        self.baseline = 0.0
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def probs(self):
        """softmax(h), computed stably."""
        z = np.exp(self.h - self.h.max())
        return z / z.sum()

    def select(self):
        """Sample an arm from probs() (rng.choice with p=...). Return an int."""
        return int(self.rng.choice(len(self.h), p=self.probs()))

    def update(self, arm, reward):
        """Update the running-mean baseline, then H += lr * (r - baseline) * (one_hot(arm) - pi)."""
        pi = self.probs()
        self.t += 1
        self.baseline += (reward - self.baseline) / self.t
        grad = -pi
        grad[arm] += 1.0
        self.h += self.lr * (reward - self.baseline) * grad


def run(bandit, agent, steps):
    """Play `steps` rounds (select, pull, update). Return (arms, rewards) as numpy arrays."""
    arms, rewards = np.zeros(steps, dtype=int), np.zeros(steps)
    for t in range(steps):
        a = agent.select()
        r = bandit.pull(a)
        agent.update(a, r)
        arms[t], rewards[t] = a, r
    return arms, rewards


def cumulative_regret(bandit, arms):
    """Expected regret: cumsum of (best prob - prob of the chosen arm). No loops."""
    return np.cumsum(bandit.probs.max() - bandit.probs[arms])
