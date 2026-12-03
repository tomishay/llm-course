# Day 8 · PyTorch II: modules, data loaders, the training loop

**Goal:** write the full supervised pipeline end to end (data → `Dataset` → `DataLoader` → `nn.Module` → loop → eval → checkpoint). Every trainer you'll use (HF `Trainer`, TRL's `SFTTrainer`/`DPOTrainer`/`GRPOTrainer`) wraps exactly this loop.

**Plan (60 min):** 10 min notes · 40 min `ex08.py` · 10 min self-check + `python progress.py 8`.

## 1. `nn.Module`

```python
class MLP(nn.Module):
    def __init__(self, d_in, h, d_out):
        super().__init__()                  # must come first
        self.fc1 = nn.Linear(d_in, h)       # assigning a Module/Parameter REGISTERS it
        self.fc2 = nn.Linear(h, d_out)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

net = MLP(2, 32, 2)
net(x)                  # call the module, not .forward(): __call__ runs hooks, then forward
net.parameters()        # every registered weight, recursively: what the optimizer gets
net.state_dict()        # name -> tensor dict: what you save
net.train(); net.eval() # switches dropout/batch-norm behaviour; does NOT disable autograd
```

A plain Python list of layers is **not** registered. Use `nn.ModuleList` or `nn.Sequential`. Output **logits**: `nn.CrossEntropyLoss` applies log-softmax itself.

## 2. `Dataset` and `DataLoader`

A map-style `Dataset` is any object with `__len__` and `__getitem__` (Day 3's dunders). `DataLoader` batches, shuffles and collates items into tensors: it's Day 2's `batched` plus stacking. For variable-length sequences you'll write your own `collate_fn` (Day 11).

## 3. The loop, with the pieces people forget

```python
for epoch in range(epochs):
    model.train()
    for xb, yb in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # standard in LLM training
        opt.step()
    model.eval()
    with torch.no_grad():
        ...evaluate...
```

- Log `loss.item()`, not `loss`. Keeping tensors keeps their graphs alive.
- Seed `random`, `numpy` and `torch` for reproducibility. Full GPU determinism needs more flags; see the PyTorch "Reproducibility" notes.
- `@torch.no_grad()` works as a decorator, too.
- Save `state_dict()`, not the whole module object.

## Exercises (`ex08.py`)

`set_seed`, `ArrayDataset`, `MLP`, `train_one_epoch` (with gradient clipping), `accuracy` (eval mode, no grad), `fit` (put it together; aim for >95% test accuracy on the two-circles data), `save_and_load`. `make_circles` is provided.

## Self-check

1. Why does `test_accuracy_uses_eval_mode` fail if you forget `model.eval()`?
2. What would happen if `MLP` stored its layers in a plain Python list?
3. Where does gradient clipping go, and why not after `opt.step()`?
4. Sketch how gradient accumulation over 4 micro-batches changes the loop. (Two lines change.)

**Connects to:** the policy network (Day 9), collate functions and loss masking for SFT (Day 11).
