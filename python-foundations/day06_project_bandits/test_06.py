import numpy as np
import pytest


def test_bandit(m):
    b = m.BernoulliBandit([0.0, 1.0, 0.5], seed=0)
    assert b.n_arms == 3
    assert b.pull(0) == 0.0 and b.pull(1) == 1.0
    assert 0.4 < np.mean([b.pull(2) for _ in range(2000)]) < 0.6


def test_epsilon_greedy_update(m):
    ag = m.EpsilonGreedy(3, epsilon=0.0)
    for r in [1.0, 0.0, 1.0, 1.0]:
        ag.update(2, r)
    assert ag.counts.tolist() == [0, 0, 4]
    assert ag.values[2] == pytest.approx(0.75)
    assert ag.select() == 2


def test_epsilon_greedy_explores(m):
    ag = m.EpsilonGreedy(4, epsilon=1.0, seed=3)
    assert len({ag.select() for _ in range(200)}) == 4


def test_ucb_tries_every_arm_first(m):
    ag = m.UCB1(4)
    seen = []
    for _ in range(4):
        a = ag.select()
        ag.update(a, 0.0)
        seen.append(a)
    assert seen == [0, 1, 2, 3]


def test_softmax_policy_gradient_step(m):
    ag = m.SoftmaxPolicy(2, lr=1.0)
    np.testing.assert_allclose(ag.probs(), [0.5, 0.5])
    ag.update(0, 1.0)  # baseline becomes 1.0 after the first update -> advantage 0
    np.testing.assert_allclose(ag.h, [0.0, 0.0])
    ag.update(0, 0.0)  # baseline 0.5, advantage -0.5, pushes arm 0 down
    assert ag.h[0] < 0 < ag.h[1]


@pytest.mark.parametrize("make", [
    lambda m: m.EpsilonGreedy(5, epsilon=0.1, seed=1),
    lambda m: m.UCB1(5, c=1.0),
    lambda m: m.SoftmaxPolicy(5, lr=0.2, seed=1),
])
def test_agents_learn(m, make):
    bandit = m.BernoulliBandit([0.1, 0.2, 0.3, 0.4, 0.9], seed=0)
    arms, rewards = m.run(bandit, make(m), 2000)
    assert arms.shape == rewards.shape == (2000,)
    assert (arms[-500:] == 4).mean() > 0.7
    reg = m.cumulative_regret(bandit, arms)
    assert reg.shape == (2000,) and np.all(np.diff(reg) >= 0)
    assert reg[-1] < 0.5 * 2000 * 0.5  # far better than always picking a random arm
