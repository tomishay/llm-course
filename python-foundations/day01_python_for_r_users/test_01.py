def test_r_slice(m):
    xs = ["a", "b", "c", "d", "e"]
    assert m.r_slice(xs, 2, 3) == ["b", "c"]
    assert m.r_slice(xs, 1, 5) == xs
    assert m.r_slice(xs, 5, 5) == ["e"]


def test_word_counts(m):
    assert m.word_counts("the cat The  dog\nthe") == {"the": 3, "cat": 1, "dog": 1}
    assert m.word_counts("") == {}


def test_squares_of_evens(m):
    assert m.squares_of_evens([1, 2, 3, 4, -6]) == [4, 16, 36]
    assert m.squares_of_evens([]) == []


def test_normalize(m):
    scores = {"a": 1, "b": 3}
    assert m.normalize(scores) == {"a": 0.25, "b": 0.75}
    assert scores == {"a": 1, "b": 3}, "the input dict must not change"


def test_add_one_does_not_mutate(m):
    xs = [1, 2, 3]
    assert m.add_one(xs) == [2, 3, 4]
    assert xs == [1, 2, 3]


def test_append_to_fresh_default(m):
    assert m.append_to(1) == [1]
    assert m.append_to(2) == [2]
    mine = [0]
    assert m.append_to(5, mine) is mine and mine == [0, 5]


def test_format_metric(m):
    assert m.format_metric("loss", 0.123456, 10) == "step 10 | loss=0.1235"
    assert m.format_metric("kl", 2, 0) == "step 0 | kl=2.0000"


def test_nested_get(m):
    cfg = {"model": {"hidden": 64, "act": {"name": "gelu"}}, "lr": 1e-3}
    assert m.nested_get(cfg, ["model", "hidden"]) == 64
    assert m.nested_get(cfg, ["model", "act", "name"]) == "gelu"
    assert m.nested_get(cfg, ["model", "dropout"], 0.0) == 0.0
    assert m.nested_get(cfg, ["lr", "x"]) is None
