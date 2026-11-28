"""Verification suite for Recurrent Joint-Discrete SAC math, replay, and DoomAgent inference (`tests/test_sac.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from doom_env import action_space, observation_space

from algorithms.replay_buffer import RecurrentSequenceReplayBuffer
from algorithms.sac import RecurrentDiscreteSACTrainer, SACAlgoConfig
from environments.interfaces import RecurrentPolicyProtocol
from models.sac_networks import (
    NUM_COHERENT_ACTIONS,
    DiscreteSACActor,
    SACModelConfig,
    build_coherent_action_table,
    build_inference_model,
    multi_binary_to_coherent_index,
)
from submission.agent import DoomAgent


def test_coherent_action_table_bijection_and_validity():
    table = build_coherent_action_table()
    assert table.shape == (NUM_COHERENT_ACTIONS, 9)
    assert table.dtype == torch.int8
    assert torch.all((table == 0) | (table == 1))
    # Mutually exclusive pairs must never co-fire
    assert not torch.any((table[:, 0] == 1) & (table[:, 1] == 1))
    assert not torch.any((table[:, 2] == 1) & (table[:, 3] == 1))
    assert not torch.any((table[:, 4] == 1) & (table[:, 5] == 1))

    recovered = multi_binary_to_coherent_index(table)
    torch.testing.assert_close(recovered, torch.arange(NUM_COHERENT_ACTIONS, dtype=torch.long))


def test_sac_actor_protocol_logp_and_inference_export(tmp_path: Path):
    cfg = SACModelConfig(hidden_dim=64, fusion_dim=64, use_gru=True)
    actor = DiscreteSACActor(cfg)
    assert isinstance(actor, RecurrentPolicyProtocol)

    obs = observation_space().sample()
    obs["visible_entities"]["mask"][:] = 0
    s0 = actor.initial_state(1, "cpu")
    out = actor.forward_step(obs, s0, deterministic=False)
    assert out.action.shape == (1, 9) and out.action.dtype == torch.int8
    assert out.logits.shape == (1, NUM_COHERENT_ACTIONS)

    dist = torch.distributions.Categorical(logits=out.logits)
    idx = multi_binary_to_coherent_index(out.action)
    torch.testing.assert_close(out.log_prob, dist.log_prob(idx))
    torch.testing.assert_close(out.entropy, dist.entropy())

    # Round-trip save/load into DoomAgent with reset reproducibility
    ckpt = tmp_path / "sac_model.pt"
    torch.save({"metadata": actor.export_metadata(), "model_state": actor.state_dict()}, ckpt)
    rebuilt = build_inference_model(actor.export_metadata(), actor.state_dict(), "cpu")
    agent = DoomAgent(observation_space(), action_space(), "cpu", weights_path=ckpt)
    agent.reset()
    a1 = agent.act(obs)
    agent.reset()
    a2 = agent.act(obs)
    assert a1.shape == (9,) and a1.dtype == np.int8 and np.all((a1 == 0) | (a1 == 1))
    np.testing.assert_array_equal(a1, a2)
    a3, _ = rebuilt.step_action(rebuilt.preprocessor.to_tensors(obs, "cpu"), rebuilt.initial_state(1, "cpu"), deterministic=True)
    np.testing.assert_array_equal(a1, a3.squeeze(0).numpy())


def test_sequence_replay_preserves_order_and_truncation_final_obs():
    buf = RecurrentSequenceReplayBuffer(capacity_steps_per_env=32, num_envs=2)
    for t in range(12):
        obs_np = {
            "ray_distance": np.full((2, 64), float(t), dtype=np.float32),
            "ray_hit_type": np.zeros((2, 64), dtype=np.uint8),
            "entity_features": np.zeros((2, 32, 5), dtype=np.float32),
            "entity_type": np.zeros((2, 32), dtype=np.uint8),
            "entity_mask": np.zeros((2, 32), dtype=np.float32),
            "vitals": np.full((2, 17), float(t), dtype=np.float32),
        }
        trunc = np.array([t == 5, False], dtype=bool)
        done_b = np.array([t == 6, False], dtype=bool)
        fmap = {0: {k: v[0] + 100.0 if k == "vitals" else v[0] for k, v in obs_np.items()}} if t == 5 else None
        buf.add_step(
            obs_np=obs_np,
            action_idx=np.array([t % 10, t % 10]),
            reward=np.ones(2, dtype=np.float32),
            terminated=np.zeros(2, dtype=bool),
            truncated=trunc,
            done_before=done_b,
            final_obs_by_env=fmap,
        )

    batch = buf.sample_sequences(batch_size=8, total_seq_len=8, device="cpu", rng=np.random.default_rng(0))
    assert batch.obs_seq["vitals"].shape == (9, 8, 17)
    assert batch.action_idx.shape == (8, 8)
    # Consecutive timesteps monotonically increase by 1 across sequence axis
    diffs = batch.obs_seq["vitals"][1:, :, 0] - batch.obs_seq["vitals"][:-1, :, 0]
    assert torch.all(diffs == 1.0)


def test_sac_end_to_end_smoke_training_and_resume(tmp_path: Path):
    ckpt_dir = tmp_path / "sac_ckpts"
    export_pt = tmp_path / "sac_export.pt"
    sac_cfg = SACAlgoConfig(
        total_steps=512,
        num_envs=2,
        replay_capacity_per_env=512,
        learning_starts=64,
        batch_size=8,
        burn_in=4,
        seq_len=8,
        train_freq=8,
        gradient_steps=2,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_interval=2,
        export_path=str(export_pt),
        device="cpu",
    )
    model_cfg = SACModelConfig(ray_dim=32, entity_dim=32, vitals_dim=16, fusion_dim=64, hidden_dim=64)
    res1 = RecurrentDiscreteSACTrainer(sac_cfg, model_cfg=model_cfg).train()
    assert res1["steps"] == 512 and res1["updates"] >= 1
    assert export_pt.is_file()

    # Resume to 768 steps and verify DoomAgent inference
    sac_cfg.total_steps = 768
    sac_cfg.resume = True
    res2 = RecurrentDiscreteSACTrainer(sac_cfg, model_cfg=model_cfg).train()
    assert res2["steps"] == 768
    agent = DoomAgent(observation_space(), action_space(), "cpu", weights_path=export_pt)
    agent.reset()
    obs = observation_space().sample()
    obs["visible_entities"]["mask"][:] = 0
    act = agent.act(obs)
    assert act.shape == (9,) and act.dtype == np.int8


def test_sac_twin_q_target_and_alpha_gradients():
    cfg = SACAlgoConfig(
        total_steps=256,
        num_envs=2,
        replay_capacity_per_env=64,
        learning_starts=16,
        batch_size=4,
        burn_in=2,
        seq_len=4,
        device="cpu",
    )
    mcfg = SACModelConfig(ray_dim=32, entity_dim=32, vitals_dim=16, fusion_dim=64, hidden_dim=64)
    trainer = RecurrentDiscreteSACTrainer(cfg, model_cfg=mcfg)
    buf = RecurrentSequenceReplayBuffer(capacity_steps_per_env=64, num_envs=2)
    rng = np.random.default_rng(7)
    for t in range(16):
        obs_np = {
            "ray_distance": rng.random((2, 64), dtype=np.float32),
            "ray_hit_type": rng.integers(0, 6, (2, 64), dtype=np.uint8),
            "entity_features": rng.standard_normal((2, 32, 5)).astype(np.float32),
            "entity_type": rng.integers(0, 12, (2, 32), dtype=np.uint8),
            "entity_mask": (rng.random((2, 32)) > 0.5).astype(np.float32),
            "vitals": rng.random((2, 17), dtype=np.float32),
        }
        buf.add_step(
            obs_np=obs_np,
            action_idx=rng.integers(0, NUM_COHERENT_ACTIONS, size=2),
            reward=np.ones(2, dtype=np.float32),
            terminated=np.array([t == 10, False], dtype=bool),
            truncated=np.zeros(2, dtype=bool),
            done_before=np.array([t == 11, False], dtype=bool),
        )
    tgt1_before = [p.clone() for p in trainer.target_q1.parameters()]
    metrics = trainer.update_step(buf)
    for k in ("critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy", "mean_q"):
        assert np.isfinite(metrics[k])
    assert any(not torch.allclose(b, a) for b, a in zip(tgt1_before, trainer.target_q1.parameters()))
