"""Exercises for Day 12: preference optimisation (DPO) and group-relative RL (GRPO), as tensor code."""
import copy

import torch
import torch.nn.functional as F
from torch import nn


def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1):
    """DPO loss from sequence log-probs (each a (B,) tensor, Day 10's sequence_logprob).

    logits = beta * ((pol_chosen - ref_chosen) - (pol_rejected - ref_rejected))
    loss   = mean(-logsigmoid(logits))
    Also return the implicit rewards beta * (pol - ref) for chosen and rejected, DETACHED (for logging).
    Return (loss, chosen_rewards, rejected_rewards).
    """
    raise NotImplementedError("TODO: your code here")


def group_advantages(rewards, group_size, eps=1e-6):
    """GRPO advantages. rewards: (num_prompts * group_size,), grouped consecutively per prompt.

    A_i = (r_i - mean(group)) / (std(group) + eps), std with unbiased=False. Same shape as rewards.
    """
    # Hint: reshape to (num_prompts, group_size), use keepdim=True, reshape back.
    raise NotImplementedError("TODO: your code here")


def clipped_surrogate(logp_new, logp_old, advantages, clip_eps=0.2):
    """PPO/GRPO clipped objective, as a loss to MINIMISE:

    ratio = exp(logp_new - logp_old)
    loss  = -mean( min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) )
    logp_old and advantages carry no gradient.
    """
    raise NotImplementedError("TODO: your code here")


def kl_k3(logp, logp_ref):
    """Per-sample KL(pi || pi_ref) estimate used by GRPO ("k3"): exp(d) - d - 1, d = logp_ref - logp.

    Always >= 0, and 0 when the two log-probs are equal. logp_ref carries no gradient.
    """
    raise NotImplementedError("TODO: your code here")


class TabularPolicy(nn.Module):
    """A toy 'LLM': for each of num_prompts prompts, a categorical over num_candidates responses.

    One learnable logit per (prompt, response). Initialise logits with torch.randn * 0.1.
    """

    def __init__(self, num_prompts, num_candidates):
        """self.logits = nn.Parameter(torch.randn(num_prompts, num_candidates) * 0.1)."""
        raise NotImplementedError("TODO: your code here")

    def log_probs(self, prompt_idx):
        """prompt_idx: (n,) long -> (n, num_candidates) log-probs."""
        raise NotImplementedError("TODO: your code here")

    def logp_of(self, prompt_idx, responses):
        """log pi(response_i | prompt_i) for each i -> (n,)."""
        raise NotImplementedError("TODO: your code here")


def frozen_copy(model):
    """Deep copy of a module with requires_grad=False on every parameter (the reference model)."""
    raise NotImplementedError("TODO: your code here")


def train_dpo(policy, prompts, chosen, rejected, beta=0.1, steps=200, lr=0.1):
    """Full-batch DPO on preference triples (each a (B,) long tensor). Returns the list of losses.

    The reference model is a frozen copy of the policy taken BEFORE training.
    """
    raise NotImplementedError("TODO: your code here")


def train_grpo(policy, reward_fn, num_prompts, group_size=8, steps=100, lr=0.1, beta_kl=0.01, seed=0):
    """GRPO with one gradient step per batch (so logp_old = logp.detach() and the ratio is 1).

    Each step: for every prompt sample group_size responses from the policy (torch.multinomial),
    rewards = reward_fn(prompt_idx, responses) -> float tensor, advantages = group_advantages,
    loss = clipped_surrogate + beta_kl * mean(kl_k3 vs. a frozen initial reference).
    Return the list of mean rewards per step.
    """
    raise NotImplementedError("TODO: your code here")
