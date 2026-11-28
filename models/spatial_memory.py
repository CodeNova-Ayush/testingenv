"""Ego-centric recurrent spatial memory (`models/spatial_memory.py`).

Supports three cleanly ablatable regimes:
  1. Feedforward (`use_gru=False`): no temporal state.
  2. GRU-only (`use_gru=True, use_episodic_memory=False`): compressed recurrent state.
  3. GRU + bounded episodic memory attention (`use_gru=True, use_episodic_memory=True`):
     maintains a fixed-size ring buffer of recent latent snapshots per environment
     and retrieves relevant history via masked scaled dot-product attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SpatialMemoryState:
    gru_hidden: torch.Tensor  # (1, B, H)
    mem_buffer: torch.Tensor | None = None  # (B, M, H)
    mem_valid: torch.Tensor | None = None  # (B, M) bool
    mem_ptr: torch.Tensor | None = None  # (B,) int64

    def detach(self) -> "SpatialMemoryState":
        return SpatialMemoryState(
            gru_hidden=self.gru_hidden.detach(),
            mem_buffer=None if self.mem_buffer is None else self.mem_buffer.detach(),
            mem_valid=None if self.mem_valid is None else self.mem_valid.detach(),
            mem_ptr=None if self.mem_ptr is None else self.mem_ptr.detach(),
        )


class SpatialMemoryCore(nn.Module):
    """Recurrent GRU + optional bounded episodic memory retrieval module."""

    def __init__(
        self,
        *,
        input_dim: int = 256,
        hidden_dim: int = 256,
        use_gru: bool = True,
        use_episodic_memory: bool = False,
        memory_slots: int = 16,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_gru = bool(use_gru)
        self.use_episodic_memory = bool(use_episodic_memory) and self.use_gru
        self.memory_slots = int(memory_slots)

        if self.use_gru:
            self.gru = nn.GRU(input_dim, hidden_dim, batch_first=False)
            self.out_norm = nn.LayerNorm(hidden_dim)
        else:
            self.ff = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )

        if self.use_episodic_memory:
            self.mem_q = nn.Linear(hidden_dim, hidden_dim)
            self.mem_k = nn.Linear(input_dim, hidden_dim)
            self.mem_v = nn.Linear(input_dim, hidden_dim)
            self.mem_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )

    def initial_state(self, batch_size: int, device: torch.device | str) -> SpatialMemoryState:
        gru_h = torch.zeros(1, batch_size, self.hidden_dim, dtype=torch.float32, device=device)
        if not self.use_episodic_memory:
            return SpatialMemoryState(gru_hidden=gru_h)
        mem_buf = torch.zeros(batch_size, self.memory_slots, self.input_dim, dtype=torch.float32, device=device)
        mem_val = torch.zeros(batch_size, self.memory_slots, dtype=torch.bool, device=device)
        mem_ptr = torch.zeros(batch_size, dtype=torch.long, device=device)
        return SpatialMemoryState(gru_hidden=gru_h, mem_buffer=mem_buf, mem_valid=mem_val, mem_ptr=mem_ptr)

    @staticmethod
    def _reset_state(state: SpatialMemoryState, done_mask: torch.Tensor | None) -> SpatialMemoryState:
        if done_mask is None:
            return state
        done = done_mask.bool()
        if not done.any():
            return state
        keep_f = (~done).float()
        gru_h = state.gru_hidden * keep_f.view(1, -1, 1)
        if state.mem_buffer is None:
            return SpatialMemoryState(gru_hidden=gru_h)
        mem_buf = state.mem_buffer * keep_f.view(-1, 1, 1)
        mem_val = state.mem_valid & (~done).unsqueeze(-1)
        mem_ptr = torch.where(done, torch.zeros_like(state.mem_ptr), state.mem_ptr)
        return SpatialMemoryState(gru_hidden=gru_h, mem_buffer=mem_buf, mem_valid=mem_val, mem_ptr=mem_ptr)

    def forward_step(
        self,
        fused: torch.Tensor,
        state: SpatialMemoryState | None = None,
        done_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, SpatialMemoryState]:
        """Process a single timestep `(B, input_dim)` and return `(B, hidden_dim), next_state`."""
        bsz = fused.shape[0]
        if state is None:
            state = self.initial_state(bsz, fused.device)
        state = self._reset_state(state, done_mask)

        if not self.use_gru:
            return self.ff(fused), state

        out, next_h = self.gru(fused.unsqueeze(0), state.gru_hidden)
        ctx = self.out_norm(out.squeeze(0))

        if not self.use_episodic_memory:
            return ctx, SpatialMemoryState(gru_hidden=next_h)

        # Retrieve from prior episodic slots (if any valid slot exists)
        mem_buf = state.mem_buffer
        mem_val = state.mem_valid
        mem_ptr = state.mem_ptr
        has_mem = mem_val.any(dim=1)  # (B,)

        safe_val = mem_val.clone()
        empty_rows = ~has_mem
        if empty_rows.any():
            safe_val[empty_rows, 0] = True

        q = self.mem_q(ctx).unsqueeze(1)  # (B, 1, H)
        k = self.mem_k(mem_buf)  # (B, M, H)
        v = self.mem_v(mem_buf)  # (B, M, H)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(~safe_val.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)
        retrieved = torch.matmul(attn, v).squeeze(1) * has_mem.unsqueeze(-1).float()

        combined = ctx + self.mem_gate(torch.cat([ctx, retrieved], dim=-1))

        # Write detached fused snapshot into ring buffer at mem_ptr (functional update for autograd safety)
        slot_mask = torch.nn.functional.one_hot(mem_ptr % self.memory_slots, num_classes=self.memory_slots)
        slot_bool = slot_mask.bool()
        next_buf = torch.where(slot_bool.unsqueeze(-1), fused.detach().unsqueeze(1), mem_buf)
        next_val = mem_val | slot_bool
        next_ptr = (mem_ptr + 1) % self.memory_slots

        return combined, SpatialMemoryState(
            gru_hidden=next_h,
            mem_buffer=next_buf,
            mem_valid=next_val,
            mem_ptr=next_ptr,
        )

    def forward_sequence(
        self,
        fused_seq: torch.Tensor,
        init_state: SpatialMemoryState | None = None,
        done_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, SpatialMemoryState]:
        """Process `(T, B, input_dim)` preserving temporal order and exact episode boundaries.

        `done_seq[t]` (if provided) indicates whether env `b` was reset BEFORE timestep `t`.
        """
        t_len, bsz, _ = fused_seq.shape
        if not self.use_gru:
            flat = self.ff(fused_seq.reshape(t_len * bsz, -1))
            state = init_state if init_state is not None else self.initial_state(bsz, fused_seq.device)
            return flat.view(t_len, bsz, self.hidden_dim), state

        state = init_state if init_state is not None else self.initial_state(bsz, fused_seq.device)
        if not self.use_episodic_memory and (done_seq is None or not bool(done_seq.any().item())):
            # Fast vectorized C++ GRU pass when no episode resets occur inside the chunk
            out_seq, next_h = self.gru(fused_seq, state.gru_hidden)
            return self.out_norm(out_seq), SpatialMemoryState(gru_hidden=next_h)

        outputs = []
        for t in range(t_len):
            d_t = done_seq[t] if done_seq is not None else None
            out_t, state = self.forward_step(fused_seq[t], state, done_mask=d_t)
            outputs.append(out_t)
        return torch.stack(outputs, dim=0), state
