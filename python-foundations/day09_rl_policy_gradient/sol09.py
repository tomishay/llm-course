"""Solutions for Day 9: a Gymnasium-style environment and REINFORCE in PyTorch."""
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
        self.size, self.max_steps = size, max_steps
        self.n_actions = 2
        self.obs_dim = size

    def _obs(self):
        """PROVIDED."""
        o = np.zeros(self.size, dtype=np.float32)
        o[self.pos] = 1.0
        return o

    def reset(self, seed=None):
        """Set self.pos = 2 and step counter self.t = 0. Return (obs, {})."""
        self.pos, self.t = 2, 0
        return self._obs(), {}

    def step(self, action):
        """Move, count the step, compute reward/terminated/truncated. Return (obs, reward, terminated, truncated, {})."""
        self.pos += 1 if action == 1 else -1
        self.t += 1
        if self.pos == self.size - 1:
            reward, terminated = 1.0, True
        elif self.pos == 0:
            reward, terminated = -1.0, True
        else:
            reward, terminated = -0.01, False
        truncated = not terminated and self.t >= self.max_steps
        return self._obs(), reward, terminated, truncated, {}


class PolicyNet(nn.Module):
    """obs_dim -> 32 -> tanh -> n_actions logits."""

    def __init__(self, obs_dim, n_actions, hidden=32):
        """nn.Sequential(Linear(obs_dim, hidden), Tanh(), Linear(hidden, n_actions))."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, n_actions))

    def forward(self, obs):
        """obs tensor (..., obs_dim) -> logits (..., n_actions)."""
        return self.net(obs)

    def act(self, obs):
        """obs: numpy (obs_dim,). Sample an action. Return (action as int, log_prob as 0-d tensor WITH grad)."""
        # Hint: torch.distributions.Categorical(logits=...) has .sample() and .log_prob()
        dist = torch.distributions.Categorical(logits=self(torch.as_tensor(obs)))
        a = dist.sample()
        return int(a), dist.log_prob(a)


def rollout(env, policy):
    """Play one episode. Return (log_probs: 1-D tensor with grad, rewards: list of floats)."""
    obs, _ = env.reset()
    log_probs, rewards = [], []
    done = False
    while not done:
        a, lp = policy.act(obs)
        obs, r, terminated, truncated, _ = env.step(a)
        log_probs.append(lp)
        rewards.append(r)
        done = terminated or truncated
    return torch.stack(log_probs), rewards


def returns_to_go(rewards, gamma):
    """Torch version of Day 2's discounted_returns: float32 tensor, same length as rewards."""
    out, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        out.append(g)
    return torch.tensor(out[::-1], dtype=torch.float32)


def reinforce_loss(log_probs, returns, baseline=0.0):
    """Policy-gradient surrogate loss: -mean( log_prob_t * (G_t - baseline) ).

    The advantage must not carry gradient (detach it).
    """
    adv = (returns - baseline).detach()
    return -(log_probs * adv).mean()


def train_reinforce(env, policy, episodes=300, lr=1e-2, gamma=0.99, seed=0):
    """Train with REINFORCE, using a running-mean baseline of the episode return
    (b <- 0.9 * b + 0.1 * G_0, updated AFTER each episode's gradient step).

    Return the list of undiscounted episode returns (sum of rewards), one per episode.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline, history = 0.0, []
    for _ in range(episodes):
        log_probs, rewards = rollout(env, policy)
        G = returns_to_go(rewards, gamma)
        loss = reinforce_loss(log_probs, G, baseline)
        opt.zero_grad()
        loss.backward()
        opt.step()
        baseline = 0.9 * baseline + 0.1 * float(G[0])
        history.append(sum(rewards))
    return history
