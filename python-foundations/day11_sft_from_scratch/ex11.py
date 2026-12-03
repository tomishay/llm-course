"""Exercises for Day 11: supervised fine-tuning (SFT) from scratch on a tiny character LM."""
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
        raise NotImplementedError("TODO: your code here")

    @property
    def vocab_size(self):
        """Number of characters plus the 2 special tokens."""
        raise NotImplementedError("TODO: your code here")

    def encode(self, text):
        """Text -> list of ids (no <eos> added)."""
        raise NotImplementedError("TODO: your code here")

    def decode(self, ids):
        """Ids -> text, stopping at the first <eos> and skipping <pad>."""
        raise NotImplementedError("TODO: your code here")


def build_example(tok, prompt, response):
    """Return dict(input_ids=prompt+response+<eos>, labels=same but IGNORE on every prompt token).

    Both are lists of ints of equal length. The model is trained only to produce the response and <eos>.
    """
    raise NotImplementedError("TODO: your code here")


def collate(examples, pad_id):
    """Right-pad a list of build_example dicts into a batch of long tensors (B, T):
    input_ids padded with pad_id, labels padded with IGNORE, attention_mask 1/0."""
    raise NotImplementedError("TODO: your code here")


def sft_loss(logits, labels):
    """Causal-LM cross-entropy averaged over non-IGNORE label tokens.

    logits (B, T, V) predict the NEXT token, so shift: logits[:, :-1] vs labels[:, 1:].
    """
    # Hint: F.cross_entropy wants (N, V) and (N,): flatten with .reshape(-1, V) and .reshape(-1).
    raise NotImplementedError("TODO: your code here")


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
    raise NotImplementedError("TODO: your code here")


def exact_match(model, tok, data=DATA):
    """Fraction of prompts whose greedy completion equals the response exactly."""
    raise NotImplementedError("TODO: your code here")
