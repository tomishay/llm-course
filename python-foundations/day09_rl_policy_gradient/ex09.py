"""Exercises for Day 9: a Gymnasium-style environment and REINFORCE in PyTorch."""
import numpy as np
import torch
from torch import nn


class LineWorld:
    """Positions 0..size-1, start at position 2 (near the bad left end). Actions: 0 = left, 1 = right.

    Reaching the right end: reward +1, terminated. Reaching the left end: reward -1, terminated.
    Every other step: reward -0.01. After max_steps steps without terminating: truncated.
    Observation: one-hot float32 vector of the position, shape (size,).
    Follows the Gymnasium API: reset() -> (obs, info); step(a) -> (obs, reward, terminated, truncated, info).
    """

    def __init__(self, size=9, max_steps=30):
        """Store size and max_steps; set self.n_actions = 2 and self.obs_dim = size."""
        raise NotImplementedError("TODO: your code here")

    def _obs(self):
        """PROVIDED."""
        o = np.zeros(self.size, dtype=np.float32)
        o[self.pos] = 1.0
        return o

    def reset(self, seed=None):
        """Set self.pos = 2 and step counter self.t = 0. Return (obs, {})."""
        raise NotImplementedError("TODO: your code here")

    def step(self, action):
        """Move, count the step, compute reward/terminated/truncated. Return (obs, reward, terminated, truncated, {})."""
        raise NotImplementedError("TODO: your code here")


class PolicyNet(nn.Module):
    """obs_dim -> 32 -> tanh -> n_actions logits."""

    def __init__(self, obs_dim, n_actions, hidden=32):
        """nn.Sequential(Linear(obs_dim, hidden), Tanh(), Linear(hidden, n_actions))."""
        raise NotImplementedError("TODO: your code here")

    def forward(self, obs):
        """obs tensor (..., obs_dim) -> logits (..., n_actions)."""
        raise NotImplementedError("TODO: your code here")

    def act(self, obs):
        """obs: numpy (obs_dim,). Sample an action. Return (action as int, log_prob as 0-d tensor WITH grad)."""
        # Hint: torch.distributions.Categorical(logits=...) has .sample() and .log_prob()
        raise NotImplementedError("TODO: your code here")


def rollout(env, policy):
    """Play one episode. Return (log_probs: 1-D tensor with grad, rewards: list of floats)."""
    raise NotImplementedError("TODO: your code here")


def returns_to_go(rewards, gamma):
    """Torch version of Day 2's discounted_returns: float32 tensor, same length as rewards."""
    raise NotImplementedError("TODO: your code here")


def reinforce_loss(log_probs, returns, baseline=0.0):
    """Policy-gradient surrogate loss: -mean( log_prob_t * (G_t - baseline) ).

    The advantage must not carry gradient (detach it).
    """
    raise NotImplementedError("TODO: your code here")


def train_reinforce(env, policy, episodes=300, lr=1e-2, gamma=0.99, seed=0):
    """Train with REINFORCE, using a running-mean baseline of the episode return
    (b <- 0.9 * b + 0.1 * G_0, updated AFTER each episode's gradient step).

    Return the list of undiscounted episode returns (sum of rewards), one per episode.
    """
    raise NotImplementedError("TODO: your code here")
