import math

import pytest
import torch


def test_dpo_loss_at_init_is_log2(m):
    lp = torch.tensor([-5.0, -3.0])
    loss, rc, rr = m.dpo_loss(lp, lp - 1, lp, lp - 1, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2))
    torch.testing.assert_close(rc, torch.zeros(2))


def test_dpo_loss_values_and_grad(m):
    pc = torch.tensor([-1.0], requires_grad=True)
    pr = torch.tensor([-3.0], requires_grad=True)
    loss, rc, rr = m.dpo_loss(pc, pr, torch.tensor([-2.0]), torch.tensor([-2.0]), beta=0.5)
    # margin = 0.5 * ((-1 + 2) - (-3 + 2)) = 1.0
    assert loss.item() == pytest.approx(-math.log(1 / (1 + math.exp(-1.0))))
    assert rc.item() == pytest.approx(0.5) and rr.item() == pytest.approx(-0.5)
    assert not rc.requires_grad
    loss.backward()
    assert pc.grad.item() < 0 < pr.grad.item()  # descent raises chosen, lowers rejected


def test_group_advantages(m):
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 5.0, 5.0, 5.0, 5.0])
    a = m.group_advantages(r, group_size=4)
    torch.testing.assert_close(a[:4], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4, rtol=0)
    torch.testing.assert_close(a[4:], torch.zeros(4))  # no signal when all rewards are equal


def test_clipped_surrogate(m):
    old = torch.log(torch.tensor([0.5, 0.5]))
    new = torch.log(torch.tensor([0.9, 0.9])).requires_grad_(True)  # ratio 1.8
    adv = torch.tensor([1.0, -1.0])
    loss = m.clipped_surrogate(new, old, adv, clip_eps=0.2)
    # A>0: min(1.8, 1.2) = 1.2 ; A<0: min(-1.8, -1.2) = -1.8
    assert loss.item() == pytest.approx(-(1.2 - 1.8) / 2)
    loss.backward()
    assert new.grad[0].item() == 0.0  # clipped: no gradient
    assert new.grad[1].item() != 0.0


def test_kl_k3(m):
    lp = torch.tensor([-1.0, -2.0])
    torch.testing.assert_close(m.kl_k3(lp, lp), torch.zeros(2))
    assert (m.kl_k3(lp, torch.tensor([-3.0, 0.0])) > 0).all()


def test_tabular_policy_and_frozen_copy(m):
    torch.manual_seed(0)
    pol = m.TabularPolicy(3, 5)
    lp = pol.log_probs(torch.tensor([0, 2]))
    assert lp.shape == (2, 5)
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones(2))
    out = pol.logp_of(torch.tensor([0, 2]), torch.tensor([4, 1]))
    torch.testing.assert_close(out, torch.stack([lp[0, 4], lp[1, 1]]))
    ref = m.frozen_copy(pol)
    assert all(not p.requires_grad for p in ref.parameters())
    assert all(p.requires_grad for p in pol.parameters())
    assert ref.logits.data_ptr() != pol.logits.data_ptr()


def test_train_dpo(m):
    torch.manual_seed(0)
    pol = m.TabularPolicy(4, 6)
    prompts = torch.tensor([0, 1, 2, 3])
    chosen, rejected = torch.tensor([1, 2, 3, 4]), torch.tensor([0, 0, 0, 0])
    before = pol.logp_of(prompts, chosen).detach()
    losses = m.train_dpo(pol, prompts, chosen, rejected, steps=200)
    assert losses[0] == pytest.approx(math.log(2), abs=1e-6)
    assert losses[-1] < 0.2
    after_c, after_r = pol.logp_of(prompts, chosen), pol.logp_of(prompts, rejected)
    assert (after_c > before).all() and (after_c > after_r).all()


def test_train_grpo(m):
    torch.manual_seed(0)
    # 6 "arithmetic prompts"; response k means "the answer is k"; reward 1 iff correct
    answers = torch.tensor([3, 7, 1, 9, 0, 5])
    pol = m.TabularPolicy(6, 10)
    hist = m.train_grpo(pol, lambda p, r: (r == answers[p]).float(), num_prompts=6, group_size=8, steps=150)
    assert len(hist) == 150
    assert hist[0] < 0.3 and sum(hist[-10:]) / 10 > 0.9
    greedy = pol.log_probs(torch.arange(6)).argmax(-1)
    assert torch.equal(greedy, answers)
