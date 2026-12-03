import numpy as np
import pytest


def test_standardize(m):
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, size=(100, 4))
    Z = m.standardize(X)
    assert Z.shape == X.shape
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-12)


def test_logsumexp(m):
    x = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    out = m.logsumexp(x, axis=-1)
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [np.log(np.exp([1, 2, 3]).sum()), 1000 + np.log(3)])
    np.testing.assert_allclose(m.logsumexp(x, axis=0).shape, (3,))


def test_softmax(m):
    x = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1001.0]])
    p = m.softmax(x)
    assert p.shape == x.shape and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=-1), 1.0)
    np.testing.assert_allclose(p[0], np.exp([1, 2, 3]) / np.exp([1, 2, 3]).sum())
    np.testing.assert_allclose(m.softmax(x, axis=0).sum(axis=0), 1.0)


def test_one_hot(m):
    oh = m.one_hot(np.array([0, 2, 1, 2]), 3)
    assert oh.dtype == np.float32
    np.testing.assert_array_equal(oh, [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]])


def test_gather(m):
    probs = np.array([[0.1, 0.9], [0.7, 0.3], [0.5, 0.5]])
    np.testing.assert_allclose(m.gather(probs, np.array([1, 0, 1])), [0.9, 0.7, 0.5])


def test_pairwise_sq_dists(m):
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
    D = m.pairwise_sq_dists(A, B)
    assert D.shape == (5, 4)
    assert D[2, 3] == pytest.approx(((A[2] - B[3]) ** 2).sum())


def test_masked_mean(m):
    x = np.array([[1.0, 2.0, 100.0], [3.0, 100.0, 100.0]])
    mask = np.array([[1, 1, 0], [1, 0, 0]])
    assert m.masked_mean(x, mask) == pytest.approx(2.0)
    assert m.masked_mean(x, np.zeros_like(mask)) == 0.0


def test_moving_average(m):
    np.testing.assert_allclose(m.moving_average(np.array([1, 2, 3, 4, 5]), 2), [1.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(m.moving_average(np.arange(10), 10), [4.5])
