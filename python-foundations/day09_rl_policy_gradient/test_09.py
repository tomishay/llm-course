import numpy as np
import pytest
import torch


def test_env_api(m):
    env = m.LineWorld(size=5, max_steps=10)
    obs, info = env.reset()
    assert obs.dtype == np.float32 and obs.shape == (5,) and obs.argmax() == 2 and info == {}
    obs, r, term, trunc, info = env.step(1)
    assert obs.argmax() == 3 and r == pytest.approx(-0.01) and not term and not trunc
    obs, r, term, trunc, _ = env.step(1)
    assert r == 1.0 and term and not trunc


def test_env_left_and_truncation(m):
    env = m.LineWorld(size=5, max_steps=3)
    env.reset()
    env.step(0)
    _, r, term, _, _ = env.step(0)
    assert r == -1.0 and term
    env.reset()
    outs = [env.step(a) for a in (1, 0, 1)]
    assert [o[3] for o in outs] == [False, False, True]
    env.reset()
    assert env.t == 0 and env.pos == 2


def test_policy_act(m):
    torch.manual_seed(0)
    pol = m.PolicyNet(5, 2)
    a, lp = pol.act(np.eye(5, dtype=np.float32)[2])
    assert a in (0, 1) and isinstance(a, int)
    assert lp.shape == () and lp.requires_grad
    assert lp.item() == pytest.approx(torch.log_softmax(pol(torch.eye(5)[2]), -1)[a].item())


def test_rollout(m):
    torch.manual_seed(0)
    env = m.LineWorld()
    lps, rewards = m.rollout(env, m.PolicyNet(env.obs_dim, 2))
    assert lps.dim() == 1 and len(lps) == len(rewards) <= env.max_steps
    assert lps.requires_grad


def test_returns_to_go(m):
    g = m.returns_to_go([0.0, 0.0, 1.0], 0.5)
    assert g.dtype == torch.float32
    torch.testing.assert_close(g, torch.tensor([0.25, 0.5, 1.0]))


def test_reinforce_loss(m):
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    G = torch.tensor([3.0, 1.0], requires_grad=True)
    loss = m.reinforce_loss(lp, G, baseline=1.0)
    assert loss.item() == pytest.approx(-(-1.0 * 2.0 + -2.0 * 0.0) / 2)
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.tensor([-1.0, 0.0]))
    assert G.grad is None, "returns/advantages must be detached"


def test_reinforce_learns(m):
    env = m.LineWorld()
    torch.manual_seed(0)
    pol = m.PolicyNet(env.obs_dim, 2)
    hist = m.train_reinforce(env, pol, episodes=300, seed=0)
    assert len(hist) == 300
    assert np.mean(hist[-50:]) > 0.9  # reliably walks right
