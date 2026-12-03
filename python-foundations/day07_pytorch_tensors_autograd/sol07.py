"""Solutions for Day 7: PyTorch tensors and autograd."""
import torch


def from_numpy_f32(x):
    """numpy array -> float32 torch tensor."""
    return torch.as_tensor(x, dtype=torch.float32)


def derivative_at(f, xs):
    """Return df/dx evaluated at each point in xs (a 1-D float tensor), using autograd.

    f maps a tensor to a tensor elementwise, e.g. lambda x: x**3 + 2*x.
    """
    # Hint: clone xs with requires_grad=True, call f, then .sum().backward(), read x.grad
    x = xs.detach().clone().requires_grad_(True)
    f(x).sum().backward()
    return x.grad


def fit_linreg_manual(X, y, lr=0.1, steps=500):
    """Fit y ≈ X @ w + b by gradient descent on the MSE, WITHOUT torch.optim or nn.

    X: (n, d) float tensor, y: (n,). Return (w, b) as detached tensors of shapes (d,) and ().
    """
    # Hint: inside the loop: loss.backward(); then `with torch.no_grad():` update w and b,
    # Hint: and zero the grads (w.grad.zero_()), because gradients ACCUMULATE.
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    for _ in range(steps):
        loss = ((X @ w + b - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()
    return w.detach(), b.detach()


def fit_linreg_torch(X, y, lr=0.1, steps=500):
    """Same fit using nn.Linear, nn.MSELoss and torch.optim.SGD. Return the trained nn.Linear."""
    # Hint: the standard 4 lines: opt.zero_grad(); loss = ...; loss.backward(); opt.step()
    model = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(X).squeeze(-1), y)
        loss.backward()
        opt.step()
    return model


def logprob_and_entropy(logits, actions):
    """logits: (n, k), actions: (n,) long. Return (log pi(a_i), entropy_i), each shape (n,).

    Use torch.log_softmax and gather (or torch.distributions.Categorical).
    """
    logp = torch.log_softmax(logits, dim=-1)
    chosen = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    return chosen, entropy


def stop_gradient_demo(x):
    """Return y = x * c where c = x.detach() ** 2: the value is x**3 but dy/dx = x**2, not 3x**2.

    (detach() is how targets, baselines and reference-model log-probs are kept out of the graph.)
    """
    return x * x.detach() ** 2


def count_parameters(model):
    """Number of trainable scalars in an nn.Module (params with requires_grad)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
