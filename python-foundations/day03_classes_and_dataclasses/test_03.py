import math

import pytest


def test_config_defaults_and_validation(m):
    c = m.TrainConfig()
    assert (c.lr, c.batch_size, c.epochs, c.seed, c.tags) == (1e-3, 32, 1, 0, [])
    assert m.TrainConfig().tags is not m.TrainConfig().tags
    with pytest.raises(ValueError):
        m.TrainConfig(lr=0)
    with pytest.raises(ValueError):
        m.TrainConfig(batch_size=0)


def test_config_methods(m):
    c = m.TrainConfig(batch_size=8, tags=["dpo"])
    assert c.effective_batch_size(4) == 32
    assert c.effective_batch_size(2, grad_accum_steps=4) == 64
    assert c.to_dict() == {"lr": 1e-3, "batch_size": 8, "epochs": 1, "seed": 0, "tags": ["dpo"]}


def test_running_stat(m):
    s = m.RunningStat()
    assert s.var == 0.0
    xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    for x in xs:
        s.update(x)
    assert s.n == 8
    assert s.mean == pytest.approx(5.0)
    assert s.var == pytest.approx(4.0)
    assert s.std == pytest.approx(2.0)


def test_replay_buffer(m):
    buf = m.ReplayBuffer(capacity=3, seed=1)
    for i in range(5):
        buf.add(m.Transition(obs=i, action=0, reward=1.0, next_obs=i + 1, done=False))
    assert len(buf) == 3
    assert sorted(t.obs for t in buf.data) == [2, 3, 4]
    batch = buf.sample(2)
    assert len(batch) == 2 and len({t.obs for t in batch}) == 2
    assert all(isinstance(t, m.Transition) for t in batch)


def test_linear_warmup(m):
    s = m.LinearWarmup(peak=1.0, warmup_steps=4)
    assert [s(0), s(2), s(4), s(10)] == pytest.approx([0.0, 0.5, 1.0, 1.0])
    assert repr(s) == "LinearWarmup(peak=1.0, warmup_steps=4)"


def test_cosine_decay(m):
    s = m.CosineDecay(peak=2.0, warmup_steps=2, total_steps=12)
    assert isinstance(s, m.LinearWarmup)
    assert s(1) == pytest.approx(1.0)
    assert s(2) == pytest.approx(2.0)
    assert s(7) == pytest.approx(1.0)
    assert s(12) == pytest.approx(0.0, abs=1e-12)
    assert s(100) == pytest.approx(0.0, abs=1e-12)
