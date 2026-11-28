"""Unit tests for Developer 1 sensory encoders, fusion, preprocessor, and spatial memory."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from doom_env import observation_space

from models import (
    CircularRayEncoder,
    EntityAttentionEncoder,
    MultimodalFusion,
    ObservationPreprocessor,
    SpatialMemoryCore,
    VisualEncoder,
    VitalsEncoder,
)


def test_observation_preprocessor_single_batched_and_nan():
    raw = observation_space().sample()
    raw["visible_entities"]["mask"][:] = 0
    raw["visible_entities"]["mask"][:3] = 1
    raw["visible_entities"]["entity_type"][3:] = 0
    raw["visible_entities"]["features"][3:] = 0.0

    prep = ObservationPreprocessor(include_rgb=True, include_depth=True)
    t_single = prep.to_tensors(raw, "cpu", batched=False)
    assert t_single["ray_distance"].shape == (1, 64)
    assert t_single["rgb"].shape == (1, 3, 120, 160)
    assert t_single["depth"].shape == (1, 1, 120, 160)

    raw_nan = dict(raw)
    raw_nan["vitals"] = raw["vitals"].copy()
    raw_nan["vitals"][0] = np.nan
    with pytest.warns(RuntimeWarning):
        t_clean = prep.to_tensors(raw_nan, "cpu", batched=False)
    assert torch.all(torch.isfinite(t_clean["vitals"]))

    strict_prep = ObservationPreprocessor(strict=True)
    with pytest.raises(ValueError, match="NaN"):
        strict_prep.encode_numpy(raw_nan, batched=False)


def test_circular_ray_encoder_wrap_and_grad():
    enc = CircularRayEncoder(output_dim=128)
    dist = torch.rand(4, 64, requires_grad=True)
    hit = torch.randint(0, 6, (4, 64))
    out = enc(dist, hit)
    assert out.shape == (4, 128)
    assert torch.all(torch.isfinite(out))
    out.sum().backward()
    assert dist.grad is not None and torch.all(torch.isfinite(dist.grad))


def test_entity_encoder_empty_one_full_and_permutation_invariance():
    enc = EntityAttentionEncoder(output_dim=96)
    enc.eval()

    # 0 entities (all masked) -> must not produce NaN
    f0 = torch.randn(2, 32, 5)
    t0 = torch.zeros(2, 32, dtype=torch.long)
    m0 = torch.zeros(2, 32)
    out0 = enc(f0, t0, m0)
    assert out0.shape == (2, 96) and torch.all(torch.isfinite(out0))

    # 1 entity
    m1 = torch.zeros(1, 32)
    m1[0, 0] = 1.0
    t1 = torch.zeros(1, 32, dtype=torch.long)
    t1[0, 0] = 4
    out1 = enc(torch.randn(1, 32, 5), t1, m1)
    assert out1.shape == (1, 96) and torch.all(torch.isfinite(out1))

    # 32 entities & permutation invariance across slots
    f32 = torch.randn(1, 32, 5)
    t32 = torch.randint(1, 12, (1, 32))
    m32 = torch.ones(1, 32)
    perm = torch.randperm(32)
    out_a = enc(f32, t32, m32)
    out_b = enc(f32[:, perm, :], t32[:, perm], m32[:, perm])
    torch.testing.assert_close(out_a, out_b, atol=1e-5, rtol=1e-5)


def test_vitals_encoder_categorical_weapon_and_shapes():
    enc = VitalsEncoder(output_dim=64)
    v = torch.zeros(3, 17)
    v[:, 0] = 1.0
    v[0, 2] = 0.0
    v[1, 2] = 3.0 / 7.0
    v[2, 2] = 7.0 / 7.0
    out = enc(v)
    assert out.shape == (3, 64)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("use_rgb,use_depth", [(False, False), (True, False), (False, True), (True, True)])
def test_visual_and_fusion_modalities(use_rgb: bool, use_depth: bool):
    vis = VisualEncoder(use_rgb=use_rgb, use_depth=use_depth, output_dim=64)
    fus = MultimodalFusion(ray_dim=128, entity_dim=96, vitals_dim=64, visual_dim=vis.output_dim, fusion_dim=256)
    rgb = torch.rand(2, 3, 120, 160) if use_rgb else None
    depth = torch.rand(2, 1, 120, 160) if use_depth else None
    vis_emb = vis(rgb, depth)
    out = fus(torch.randn(2, 128), torch.randn(2, 96), torch.randn(2, 64), vis_emb)
    assert out.shape == (2, 256)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("use_gru,use_ep", [(False, False), (True, False), (True, True)])
def test_spatial_memory_reset_and_sequence(use_gru: bool, use_ep: bool):
    mem = SpatialMemoryCore(input_dim=256, hidden_dim=128, use_gru=use_gru, use_episodic_memory=use_ep, memory_slots=8)
    s0 = mem.initial_state(2, "cpu")
    x = torch.randn(5, 2, 256)
    done = torch.zeros(5, 2, dtype=torch.bool)
    done[2, 0] = True  # reset only env 0 at t=2

    seq_out, final_s = mem.forward_sequence(x, s0, done_seq=done)
    assert seq_out.shape == (5, 2, 128)
    assert torch.all(torch.isfinite(seq_out))

    # Verify vectorized GRU fast-path (done_seq=None) matches step-by-step forward_step
    if use_gru and not use_ep:
        vec_out, vec_s = mem.forward_sequence(x, s0, done_seq=None)
        step_outs = []
        cur_s = s0
        for t in range(5):
            o_t, cur_s = mem.forward_step(x[t], cur_s)
            step_outs.append(o_t)
        torch.testing.assert_close(vec_out, torch.stack(step_outs, dim=0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vec_s.gru_hidden, cur_s.gru_hidden, atol=1e-5, rtol=1e-5)

    # Verify independent env reset does not zero env 1's memory
    if use_gru:
        s_step = mem.initial_state(2, "cpu")
        _, s_after = mem.forward_step(x[0], s_step)
        reset_s = mem._reset_state(s_after, torch.tensor([True, False]))
        assert torch.all(reset_s.gru_hidden[:, 0] == 0.0)
        assert not torch.all(reset_s.gru_hidden[:, 1] == 0.0)
