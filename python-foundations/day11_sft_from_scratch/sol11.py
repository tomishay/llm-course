"""Solutions for Day 11: supervised fine-tuning (SFT) from scratch on a tiny character LM."""
import torch
import torch.nn.functional as F
from torch import nn

IGNORE = -100  # the label value cross_entropy skips (same convention as Hugging Face)

DATA = [  # PROVIDED: (prompt, response) pairs
    ("france:", "paris"), ("japan:", "tokyo"), ("italy:", "rome"), ("spain:", "madrid"),
    ("kenya:", "nairobi"), ("peru:", "lima"), ("egypt:", "cairo"), ("chile:", "santiago"),
    ("norway:", "oslo"), ("cuba:", "havana"), ("india:", "delhi"), ("china:", "beijing"),
    ("ghana:", "accra"), ("nepal:", "kathmandu"), ("israel:", "jerusalem"), ("canada:", "ottawa"),
]


class CharTokenizer:
    """Character-level tokenizer. Ids 0 and 1 are reserved for <pad> and <eos>;
    characters get ids 2, 3, ... in sorted order of the characters seen in `texts`."""

    pad_id, eos_id = 0, 1

    def __init__(self, texts):
        """Build self.stoi (char -> id, starting at 2, sorted chars) and self.itos (id -> char)."""
        chars = sorted(set("".join(texts)))
        self.stoi = {c: i + 2 for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self):
        """Number of characters plus the 2 special tokens."""
        return len(self.stoi) + 2

    def encode(self, text):
        """Text -> list of ids (no <eos> added)."""
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        """Ids -> text, stopping at the first <eos> and skipping <pad>."""
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if i != self.pad_id:
                out.append(self.itos[i])
        return "".join(out)


def build_example(tok, prompt, response):
    """Return dict(input_ids=prompt+response+<eos>, labels=same but IGNORE on every prompt token).

    Both are lists of ints of equal length. The model is trained only to produce the response and <eos>.
    """
    p, r = tok.encode(prompt), tok.encode(response) + [tok.eos_id]
    return {"input_ids": p + r, "labels": [IGNORE] * len(p) + r}


def collate(examples, pad_id):
    """Right-pad a list of build_example dicts into a batch of long tensors (B, T):
    input_ids padded with pad_id, labels padded with IGNORE, attention_mask 1/0."""
    T = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), T), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), T), IGNORE, dtype=torch.long)
    attn = torch.zeros((len(examples), T), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        labels[i, :n] = torch.tensor(e["labels"])
        attn[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def sft_loss(logits, labels):
    """Causal-LM cross-entropy averaged over non-IGNORE label tokens.

    logits (B, T, V) predict the NEXT token, so shift: logits[:, :-1] vs labels[:, 1:].
    """
    # Hint: F.cross_entropy wants (N, V) and (N,): flatten with .reshape(-1, V) and .reshape(-1).
    V = logits.shape[-1]
    return F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=IGNORE)


class TinyLM(nn.Module):
    """PROVIDED. Embedding -> GRU -> Linear. A causal LM: position t only sees tokens <= t."""

    def __init__(self, vocab_size, d=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.rnn = nn.GRU(d, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids):
        h, _ = self.rnn(self.emb(input_ids))
        return self.head(h)


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=12):
    """PROVIDED. Greedy completion of a prompt string -> response string."""
    model.eval()
    ids = torch.tensor([tok.encode(prompt)])
    for _ in range(max_new_tokens):
        nxt = model(ids)[0, -1].argmax().view(1, 1)
        if nxt.item() == tok.eos_id:
            break
        ids = torch.cat([ids, nxt], dim=1)
    return tok.decode(ids[0, len(tok.encode(prompt)):].tolist())


def train_sft(data=DATA, steps=400, lr=3e-3, batch_size=8, seed=0):
    """Train a TinyLM with SFT on (prompt, response) pairs.

    Each step: sample batch_size random examples (torch.randint), collate, loss, AdamW step.
    Return (model, tok, losses) with one float loss per step.
    """
    torch.manual_seed(seed)
    tok = CharTokenizer([p + r for p, r in data])
    examples = [build_example(tok, p, r) for p, r in data]
    model = TinyLM(tok.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        model.train()
        idx = torch.randint(len(examples), (batch_size,)).tolist()
        batch = collate([examples[i] for i in idx], tok.pad_id)
        loss = sft_loss(model(batch["input_ids"]), batch["labels"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, tok, losses


def exact_match(model, tok, data=DATA):
    """Fraction of prompts whose greedy completion equals the response exactly."""
    return sum(generate(model, tok, p) == r for p, r in data) / len(data)
