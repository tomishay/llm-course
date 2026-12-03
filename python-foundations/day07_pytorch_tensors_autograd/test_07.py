import numpy as np
import pytest
import torch


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 3, generator=g)
    w_true, b_true = torch.tensor([1.5, -2.0, 0.5]), 0.7
    y = X @ w_true + b_true + 0.01 * torch.randn(200, generator=g)
    return X, y, w_true, b_true


def test_from_numpy(m):
    t = m.from_numpy_f32(np.arange(6).reshape(2, 3))
    assert t.dtype == torch.float32 and t.shape == (2, 3)


def test_derivative_at(m):
    xs = torch.tensor([0.0, 1.0, 2.0])
    g = m.derivative_at(lambda x: x**3 + 2 * x, xs)
    torch.testing.assert_close(g, torch.tensor([2.0, 5.0, 14.0]))
    assert xs.grad is None, "don't set requires_grad on the caller's tensor"


def test_fit_linreg_manual(m, data):
    X, y, w_true, b_true = data
    w, b = m.fit_linreg_manual(X, y)
    assert not w.requires_grad
    torch.testing.assert_close(w, w_true, atol=0.02, rtol=0)
    assert float(b) == pytest.approx(b_true, abs=0.02)


def test_fit_linreg_torch(m, data):
    X, y, w_true, b_true = data
    model = m.fit_linreg_torch(X, y)
    assert isinstance(model, torch.nn.Linear)
    torch.testing.assert_close(model.weight.detach().squeeze(), w_true, atol=0.02, rtol=0)


def test_logprob_and_entropy(m):
    logits = torch.tensor([[0.0, 0.0], [10.0, -10.0], [1.0, 2.0]])
    lp, ent = m.logprob_and_entropy(logits, torch.tensor([1, 0, 1]))
    ref = torch.distributions.Categorical(logits=logits)
    torch.testing.assert_close(lp, ref.log_prob(torch.tensor([1, 0, 1])))
    torch.testing.assert_close(ent, ref.entropy())


def test_stop_gradient(m):
    x = torch.tensor(3.0, requires_grad=True)
    y = m.stop_gradient_demo(x)
    y.backward()
    assert y.item() == pytest.approx(27.0)
    assert float(x.grad) == pytest.approx(9.0)


def test_count_parameters(m):
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    assert m.count_parameters(net) == 4 * 8 + 8 + 8 * 2 + 2
    net[0].weight.requires_grad_(False)
    assert m.count_parameters(net) == 8 + 8 * 2 + 2
