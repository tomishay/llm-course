"""Solutions for Day 3: classes, dataclasses, typing."""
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
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    def effective_batch_size(self, num_gpus, grad_accum_steps=1):
        """Examples per optimizer step: batch_size * num_gpus * grad_accum_steps."""
        return self.batch_size * num_gpus * grad_accum_steps

    def to_dict(self):
        """Return the config as a plain dict (for logging to wandb / json)."""
        # Hint: dataclasses.asdict
        return asdict(self)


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
        self.n = 0
        self.mean = 0.0
        self._m2 = 0.0

    def update(self, x):
        """Add one number."""
        # Hint: delta = x - mean; mean += delta / n; m2 += delta * (x - new_mean)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self._m2 += delta * (x - self.mean)

    @property
    def var(self):
        """Population variance (divide by n). 0.0 when n < 2."""
        return self._m2 / self.n if self.n > 1 else 0.0

    @property
    def std(self):
        """Square root of var."""
        return math.sqrt(self.var)


class ReplayBuffer:
    """Fixed-size FIFO buffer of Transitions; oldest are dropped when full."""

    def __init__(self, capacity, seed=0):
        # Hint: collections.deque(maxlen=capacity), random.Random(seed)
        """Store transitions in self.data (a deque with maxlen=capacity); keep a seeded self.rng."""
        self.data = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, transition):
        """Append one transition (the deque drops the oldest when full)."""
        self.data.append(transition)

    def __len__(self):
        """Number of stored transitions, so len(buffer) works."""
        return len(self.data)

    def sample(self, batch_size):
        """Return batch_size distinct transitions chosen at random (a list)."""
        return self.rng.sample(list(self.data), batch_size)


class LinearWarmup:
    """Learning-rate schedule: rises linearly from 0 to peak over warmup_steps, then stays.

    sched = LinearWarmup(peak=1.0, warmup_steps=4); sched(0), sched(2), sched(10) -> 0.0, 0.5, 1.0
    Instances are callable because the class defines __call__.
    """

    def __init__(self, peak, warmup_steps):
        """Store peak and warmup_steps as attributes."""
        self.peak = peak
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        """Learning rate at integer step `step`."""
        if step >= self.warmup_steps:
            return self.peak
        return self.peak * step / self.warmup_steps

    def __repr__(self):
        """Return e.g. 'LinearWarmup(peak=1.0, warmup_steps=4)'."""
        return f"LinearWarmup(peak={self.peak}, warmup_steps={self.warmup_steps})"


class CosineDecay(LinearWarmup):
    """Warm up like LinearWarmup, then cosine-decay from peak to 0 at total_steps.

    After warmup: peak * 0.5 * (1 + cos(pi * progress)), progress = (step - warmup) / (total - warmup),
    clipped to [0, 1]. Reuse the parent class with super().
    """

    def __init__(self, peak, warmup_steps, total_steps):
        """Call the parent constructor, then store total_steps."""
        super().__init__(peak, warmup_steps)
        self.total_steps = total_steps

    def __call__(self, step):
        """Warmup part via the parent's __call__, cosine part after it."""
        if step < self.warmup_steps:
            return super().__call__(step)
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        return self.peak * 0.5 * (1 + math.cos(math.pi * progress))
