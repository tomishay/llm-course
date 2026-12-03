"""Exercises for Day 7: PyTorch tensors and autograd."""
import torch


def from_numpy_f32(x):
    """numpy array -> float32 torch tensor."""
    raise NotImplementedError("TODO: your code here")


def derivative_at(f, xs):
    """Return df/dx evaluated at each point in xs (a 1-D float tensor), using autograd.

    f maps a tensor to a tensor elementwise, e.g. lambda x: x**3 + 2*x.
    """
    # Hint: clone xs with requires_grad=True, call f, then .sum().backward(), read x.grad
    raise NotImplementedError("TODO: your code here")


def fit_linreg_manual(X, y, lr=0.1, steps=500):
    """Fit y ≈ X @ w + b by gradient descent on the MSE, WITHOUT torch.optim or nn.

    X: (n, d) float tensor, y: (n,). Return (w, b) as detached tensors of shapes (d,) and ().
    """
    # Hint: inside the loop: loss.backward(); then `with torch.no_grad():` update w and b,
    # Hint: and zero the grads (w.grad.zero_()), because gradients ACCUMULATE.
    raise NotImplementedError("TODO: your code here")


def fit_linreg_torch(X, y, lr=0.1, steps=500):
    """Same fit using nn.Linear, nn.MSELoss and torch.optim.SGD. Return the trained nn.Linear."""
    # Hint: the standard 4 lines: opt.zero_grad(); loss = ...; loss.backward(); opt.step()
    raise NotImplementedError("TODO: your code here")


def logprob_and_entropy(logits, actions):
    """logits: (n, k), actions: (n,) long. Return (log pi(a_i), entropy_i), each shape (n,).

    Use torch.log_softmax and gather (or torch.distributions.Categorical).
    """
    raise NotImplementedError("TODO: your code here")


def stop_gradient_demo(x):
    """Return y = x * c where c = x.detach() ** 2: the value is x**3 but dy/dx = x**2, not 3x**2.

    (detach() is how targets, baselines and reference-model log-probs are kept out of the graph.)
    """
    raise NotImplementedError("TODO: your code here")


def count_parameters(model):
    """Number of trainable scalars in an nn.Module (params with requires_grad)."""
    raise NotImplementedError("TODO: your code here")
