"""Exercises for Day 3: classes, dataclasses, typing."""
import math
import random
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import NamedTuple


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 1
    seed: int = 0
    tags: list[str] = field(default_factory=list)  # never `tags: list = []`

    def __post_init__(self):
        """Validate: lr must be > 0 and batch_size >= 1, else raise ValueError."""
        raise NotImplementedError("TODO: your code here")

    def effective_batch_size(self, num_gpus, grad_accum_steps=1):
        """Examples per optimizer step: batch_size * num_gpus * grad_accum_steps."""
        raise NotImplementedError("TODO: your code here")

    def to_dict(self):
        """Return the config as a plain dict (for logging to wandb / json)."""
        # Hint: dataclasses.asdict
        raise NotImplementedError("TODO: your code here")


class Transition(NamedTuple):
    obs: object
    action: int
    reward: float
    next_obs: object
    done: bool


class RunningStat:
    """Streaming mean and (population) variance with Welford's algorithm.

    Used in RL to normalise observations and rewards without storing them.
    """

    def __init__(self):
        """Set self.n = 0, self.mean = 0.0 and self._m2 = 0.0 (running sum of squared deviations)."""
        raise NotImplementedError("TODO: your code here")

    def update(self, x):
        """Add one number."""
        # Hint: delta = x - mean; mean += delta / n; m2 += delta * (x - new_mean)
        raise NotImplementedError("TODO: your code here")

    @property
    def var(self):
        """Population variance (divide by n). 0.0 when n < 2."""
        raise NotImplementedError("TODO: your code here")

    @property
    def std(self):
        """Square root of var."""
        raise NotImplementedError("TODO: your code here")


class ReplayBuffer:
    """Fixed-size FIFO buffer of Transitions; oldest are dropped when full."""

    def __init__(self, capacity, seed=0):
        # Hint: collections.deque(maxlen=capacity), random.Random(seed)
        """Store transitions in self.data (a deque with maxlen=capacity); keep a seeded self.rng."""
        raise NotImplementedError("TODO: your code here")

    def add(self, transition):
        """Append one transition (the deque drops the oldest when full)."""
        raise NotImplementedError("TODO: your code here")

    def __len__(self):
        """Number of stored transitions, so len(buffer) works."""
        raise NotImplementedError("TODO: your code here")

    def sample(self, batch_size):
        """Return batch_size distinct transitions chosen at random (a list)."""
        raise NotImplementedError("TODO: your code here")


class LinearWarmup:
    """Learning-rate schedule: rises linearly from 0 to peak over warmup_steps, then stays.

    sched = LinearWarmup(peak=1.0, warmup_steps=4); sched(0), sched(2), sched(10) -> 0.0, 0.5, 1.0
    Instances are callable because the class defines __call__.
    """

    def __init__(self, peak, warmup_steps):
        """Store peak and warmup_steps as attributes."""
        raise NotImplementedError("TODO: your code here")

    def __call__(self, step):
        """Learning rate at integer step `step`."""
        raise NotImplementedError("TODO: your code here")

    def __repr__(self):
        """Return e.g. 'LinearWarmup(peak=1.0, warmup_steps=4)'."""
        raise NotImplementedError("TODO: your code here")


class CosineDecay(LinearWarmup):
    """Warm up like LinearWarmup, then cosine-decay from peak to 0 at total_steps.

    After warmup: peak * 0.5 * (1 + cos(pi * progress)), progress = (step - warmup) / (total - warmup),
    clipped to [0, 1]. Reuse the parent class with super().
    """

    def __init__(self, peak, warmup_steps, total_steps):
        """Call the parent constructor, then store total_steps."""
        raise NotImplementedError("TODO: your code here")

    def __call__(self, step):
        """Warmup part via the parent's __call__, cosine part after it."""
        raise NotImplementedError("TODO: your code here")
