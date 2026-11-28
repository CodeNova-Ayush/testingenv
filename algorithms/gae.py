"""Generalized Advantage Estimation (GAE) with strict termination/truncation handling."""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    trunc_bootstrap_values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized GAE `(T, N)` distinguishing termination vs time-limit truncation.

    Rules:
      - If `terminated[t, n]` is True: bootstrap = 0.0 and stop advantage propagation.
      - Else if `truncated[t, n]` is True: bootstrap = `trunc_bootstrap_values[t, n]`
        and stop advantage propagation across the episode reset boundary.
      - Else continuing: bootstrap = `values[t + 1, n]` (or `next_value[n]` at `t == T - 1`),
        and propagate GAE trace with `gamma * gae_lambda`.
    """
    t_len, n_envs = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(n_envs, dtype=rewards.dtype, device=rewards.device)

    term_b = terminated.bool()
    trunc_b = truncated.bool() & (~term_b)

    for t in reversed(range(t_len)):
        base_next = next_value if t == t_len - 1 else values[t + 1]
        next_val = torch.where(term_b[t], torch.zeros_like(base_next), base_next)
        next_val = torch.where(trunc_b[t], trunc_bootstrap_values[t], next_val)

        nonterminal = (~(term_b[t] | trunc_b[t])).to(rewards.dtype)
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns
