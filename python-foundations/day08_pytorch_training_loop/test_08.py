import torch
from torch.utils.data import DataLoader


def test_dataset(m):
    X, y = m.make_circles(10)
    ds = m.ArrayDataset(X, y)
    assert len(ds) == 10
    x0, y0 = ds[0]
    assert x0.dtype == torch.float32 and x0.shape == (2,)
    assert y0.dtype == torch.long and y0.shape == ()
    xb, yb = next(iter(DataLoader(ds, batch_size=4)))
    assert xb.shape == (4, 2) and yb.shape == (4,)


def test_mlp(m):
    net = m.MLP(2, 16, 3)
    assert isinstance(net, torch.nn.Module)
    assert net(torch.zeros(5, 2)).shape == (5, 3)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == (2 * 16 + 16) + (16 * 16 + 16) + (16 * 3 + 3)


def test_set_seed(m):
    m.set_seed(1)
    a = torch.rand(3)
    m.set_seed(1)
    assert torch.equal(a, torch.rand(3))


def test_train_one_epoch_reduces_loss(m):
    m.set_seed(0)
    X, y = m.make_circles(256)
    dl = DataLoader(m.ArrayDataset(X, y), batch_size=32, shuffle=True)
    net = m.MLP(2, 32, 2)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    losses = [m.train_one_epoch(net, dl, opt, torch.nn.CrossEntropyLoss()) for _ in range(5)]
    assert isinstance(losses[0], float)
    assert losses[-1] < losses[0]


def test_accuracy_uses_eval_mode(m):
    net = torch.nn.Sequential(torch.nn.Dropout(0.99), torch.nn.Linear(2, 2))
    with torch.no_grad():
        net[1].weight.copy_(torch.eye(2))
        net[1].bias.zero_()
    X = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 50)
    y = torch.tensor([0, 1] * 50)
    dl = DataLoader(list(zip(X, y)), batch_size=10)
    assert m.accuracy(net, dl) == 1.0  # dropout must be off


def test_fit(m):
    model, hist = m.fit(epochs=30)
    assert len(hist) == 30 and set(hist[0]) == {"epoch", "train_loss", "test_acc"}
    assert hist[-1]["test_acc"] > 0.95


def test_save_and_load(m, tmp_path):
    net = m.MLP(2, 8, 2)
    fresh = m.save_and_load(net, tmp_path / "w.pt", in_dim=2, hidden=8, out_dim=2)
    x = torch.randn(4, 2)
    torch.testing.assert_close(net(x), fresh(x))
