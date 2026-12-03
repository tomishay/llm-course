import pytest
import torch


@pytest.fixture(scope="module")
def tok(m):
    return m.CharTokenizer(["abc:", "cab"])


def test_tokenizer(m, tok):
    assert tok.vocab_size == 4 + 2
    assert tok.encode("ab:") == [3, 4, 2]
    assert tok.decode(tok.encode("cab") + [tok.eos_id] + [3, 3]) == "cab"
    assert tok.decode([0, 3, 0]) == "a"


def test_build_example(m, tok):
    ex = m.build_example(tok, "ab:", "c")
    assert ex["input_ids"] == [3, 4, 2, 5, 1]
    assert ex["labels"] == [-100, -100, -100, 5, 1]


def test_collate(m, tok):
    exs = [m.build_example(tok, "ab:", "c"), m.build_example(tok, "a:", "")]
    b = m.collate(exs, tok.pad_id)
    assert b["input_ids"].tolist() == [[3, 4, 2, 5, 1], [3, 2, 1, 0, 0]]
    assert b["labels"].tolist() == [[-100, -100, -100, 5, 1], [-100, -100, 1, -100, -100]]
    assert b["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]


def test_sft_loss_matches_manual(m):
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 5)
    labels = torch.tensor([[-100, -100, 2, 3]])
    logp = torch.log_softmax(logits, -1)
    manual = -(logp[0, 1, 2] + logp[0, 2, 3]) / 2  # logits at t predict label at t+1
    assert m.sft_loss(logits, labels).item() == pytest.approx(manual.item(), abs=1e-6)


def test_sft_loss_ignores_prompt(m):
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 5)
    a = m.sft_loss(logits, torch.tensor([[-100, -100, 2, 3]]))
    logits2 = logits.clone()
    logits2[0, 0] += 100  # position 0 predicts token 1, which is a prompt token
    assert m.sft_loss(logits2, torch.tensor([[-100, -100, 2, 3]])).item() == pytest.approx(a.item())


def test_train_sft_memorises(m):
    model, tok, losses = m.train_sft(steps=400)
    assert len(losses) == 400 and isinstance(losses[0], float)
    assert sum(losses[-20:]) / 20 < 0.3 * sum(losses[:20]) / 20
    assert m.exact_match(model, tok) >= 0.9
