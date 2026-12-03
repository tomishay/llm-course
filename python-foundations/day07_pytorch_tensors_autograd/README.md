# Day 7 · PyTorch I: tensors and autograd

**Goal:** treat tensors as "numpy that remembers how it was computed", and control what autograd sees: `requires_grad`, `backward`, `no_grad`, `detach`, zeroing grads.

**Plan (60 min):** 15 min notes · 35 min `ex07.py` · 10 min self-check + `python progress.py 7`.

> If you've used the R `torch` package: it wraps the same C++ library (libtorch), so the concepts map one to one. Watch for 0-based dims (`dim=-1` is the last axis) and `x.method()` instead of `torch_method(x)`.

## 1. numpy → torch

| numpy | torch |
|---|---|
| `np.array(x)` | `torch.tensor(x)` (copies) · `torch.as_tensor(arr)` / `torch.from_numpy(arr)` (shares memory) |
| `axis=` | `dim=` |
| `x.astype(np.float32)` | `x.float()` / `x.to(torch.float32)` |
| `x[None]`, `np.expand_dims` | `x[None]`, `x.unsqueeze(0)` |
| `x.reshape(...)` | `x.reshape(...)` / `x.view(...)` |
| `np.concatenate`, `np.stack` | `torch.cat`, `torch.stack` |
| `probs[np.arange(n), a]` | same, or `probs.gather(-1, a.unsqueeze(-1)).squeeze(-1)` |
| — | `x.to("cuda")`, `x.device`: tensors live on a device; all operands must share it |
| `float(arr)` | `t.item()` (one element) · `t.tolist()` · `t.detach().cpu().numpy()` |

Default float dtype is `float32`, and integer class labels must be `torch.long` (int64).

## 2. Autograd in five lines

```python
w = torch.tensor([1.0, 2.0], requires_grad=True)   # a leaf we want gradients for
loss = ((w * 3) ** 2).sum()                          # PyTorch records the ops (the graph)
loss.backward()                                      # fills w.grad with d loss / d w
w.grad                                               # tensor([18., 36.])
```

Rules that cause most beginner bugs:

1. **Gradients accumulate.** Each `backward()` *adds* to `.grad`. Zero them every step (`opt.zero_grad()`). Gradient accumulation over micro-batches uses this on purpose.
2. **Parameter updates must not be recorded.** Wrap manual updates in `with torch.no_grad():`, and evaluation code too (it saves memory).
3. **`detach()` cuts the graph.** The result has the same values and no gradient flows through it. You'll use it for RL targets/baselines, for reference-model log-probs in DPO/KL penalties, and for anything you log.
4. **`.backward()` needs a scalar.** Reduce with `.mean()`/`.sum()` first.
5. **In-place ops** (`x += 1`, methods ending in `_`) on tensors that autograd needs will raise errors. Prefer out-of-place ops in model code.

## 3. The canonical training step

```python
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for xb, yb in batches:
    opt.zero_grad()
    loss = loss_fn(model(xb), yb)
    loss.backward()
    opt.step()
```

Today you write it twice: by hand (to see what `opt.step()` does) and with `nn.Linear` + `optim.SGD`.

## Exercises (`ex07.py`)

`from_numpy_f32`, `derivative_at`, `fit_linreg_manual`, `fit_linreg_torch`, `logprob_and_entropy` (the policy quantities you'll use on Day 9), `stop_gradient_demo`, `count_parameters`.

## Self-check

1. You forget `w.grad.zero_()` in `fit_linreg_manual`. What happens to training, and why?
2. Why is `y = x * x.detach()**2` worth `x**3` but has gradient `x**2`? Where in RL does this "value from one place, gradient from another" pattern show up?
3. `loss.item()` vs `loss` in a Python list of training losses: why does it matter for memory?
4. What does `logits.gather(-1, actions.unsqueeze(-1))` do, shape by shape?

**Connects to:** modules and training loops (Day 8), REINFORCE (Day 9), sequence log-probs (Day 10).
