import itertools
import types

import pytest


def test_discounted_returns(m):
    assert m.discounted_returns([1, 1, 1], 0.5) == pytest.approx([1.75, 1.5, 1.0])
    assert m.discounted_returns([0, 0, 10], 0.9) == pytest.approx([8.1, 9.0, 10.0])
    assert m.discounted_returns([], 0.9) == []


def test_running_mean(m):
    assert m.running_mean([2, 4, 6]) == pytest.approx([2, 3, 4])
    assert m.running_mean([]) == []


def test_batched(m):
    gen = m.batched(range(5), 2)
    assert isinstance(gen, types.GeneratorType), "use yield"
    assert list(gen) == [[0, 1], [2, 3], [4]]
    assert list(m.batched([], 3)) == []
    # works on an infinite stream
    assert next(m.batched(itertools.count(), 3)) == [0, 1, 2]


def test_make_counter(m):
    c, d = m.make_counter(5), m.make_counter()
    assert [c(), c(), d(), c()] == [5, 6, 0, 7]


def test_merge_config(m):
    base = {"lr": 1e-3, "bs": 8}
    assert m.merge_config(base, lr=0.1) == {"lr": 0.1, "bs": 8}
    assert base == {"lr": 1e-3, "bs": 8}
    with pytest.raises(KeyError):
        m.merge_config(base, lrr=0.1)


def test_parse_floats(m):
    assert m.parse_floats(["1.5", "x", "2", "nan?"]) == ([1.5, 2.0], ["x", "nan?"])


def test_top_k(m):
    assert m.top_k({"a": 1, "b": 5, "c": 3}, 2) == ["b", "c"]
    assert m.top_k({"a": 1}, 3) == ["a"]


def test_compose(m):
    f = m.compose(lambda x: x + 1, lambda x: x * 10, str)
    assert f(1) == "20"
    assert m.compose()(42) == 42
