import pytest
import torch


def test_chat_template(m):
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    assert m.simple_chat_template(msgs) == (
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n"
    )
    assert m.simple_chat_template(msgs[:1], add_generation_prompt=True).endswith(
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def test_pad_batch(m):
    ids, mask = m.pad_batch([[5, 6, 7], [8]], pad_id=0)
    assert ids.dtype == torch.long
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    ids, mask = m.pad_batch([[5, 6, 7], [8]], pad_id=0, side="left")
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_token_logprobs(m):
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 10)
    ids = torch.randint(0, 10, (2, 4))
    lp = m.token_logprobs(logits, ids)
    assert lp.shape == (2, 3)
    expected = torch.log_softmax(logits[1, 2], -1)[ids[1, 3]]
    assert lp[1, 2].item() == pytest.approx(expected.item(), abs=1e-6)
    assert (lp <= 0).all()


def test_sequence_logprob(m):
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7, requires_grad=True)
    ids = torch.randint(0, 7, (2, 5))
    cmask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]])
    s = m.sequence_logprob(logits, ids, cmask)
    lp = m.token_logprobs(logits, ids)
    assert s.shape == (2,)
    torch.testing.assert_close(s, torch.stack([lp[0, 1:].sum(), lp[1, :2].sum()]))
    s.sum().backward()
    assert logits.grad is not None


def test_completion_mask(m):
    _, attn = m.pad_batch([[1, 2, 3, 4], [1, 2, 3]], pad_id=0)
    cm = m.completion_mask_from_lengths([2, 1], attn)
    assert cm.tolist() == [[0, 0, 1, 1], [0, 1, 1, 0]]


def test_greedy_generate(m):
    V = 6

    def model_fn(ids):  # toy "LM": always predicts (last token + 1) mod V
        nxt = (ids + 1) % V
        return torch.nn.functional.one_hot(nxt, V).float() * 10

    assert m.greedy_generate(model_fn, [1], max_new_tokens=10, eos_id=4) == [2, 3, 4]
    assert m.greedy_generate(model_fn, [1], max_new_tokens=2, eos_id=4) == [2, 3]


def test_sample_next(m):
    logits = torch.tensor([0.0, 5.0, 1.0, 4.9])
    assert m.sample_next(logits, temperature=0) == 1
    g = torch.Generator().manual_seed(0)
    draws = {m.sample_next(logits, temperature=1.0, top_k=2, generator=g) for _ in range(200)}
    assert draws == {1, 3}
