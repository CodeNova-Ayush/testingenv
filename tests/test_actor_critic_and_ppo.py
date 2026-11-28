"""Tests for Actor-Critic, GAE, RecurrentRolloutBuffer, RND Curiosity, and Dev-1 PPO integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from doom_env import action_space, observation_space
from torch.distributions import Bernoulli

from algorithms import PPOAlgoConfig, RNDConfig, RNDCuriosity, RecurrentRolloutBuffer, compute_gae
from environments.interfaces import RecurrentPolicyProtocol
from models import ActorCriticConfig, DoomMindActorCritic, build_inference_model
from submission.agent import DoomAgent
from training.train import TrainConfig, run_training


def _dummy_obs_batch(bsz: int) -> dict[str, torch.Tensor]:
    return {
        "ray_distance": torch.rand(bsz, 64),
        "ray_hit_type": torch.randint(0, 6, (bsz, 64)),
        "entity_features": torch.randn(bsz, 32, 5),
        "entity_type": torch.randint(0, 12, (bsz, 32)),
        "entity_mask": (torch.rand(bsz, 32) > 0.5).float(),
        "vitals": torch.rand(bsz, 17),
    }


def test_actor_critic_protocol_bernoulli_and_inference_export():
    model = DoomMindActorCritic(ActorCriticConfig(hidden_dim=128, use_gru=True, use_episodic_memory=True))
    assert isinstance(model, RecurrentPolicyProtocol)

    obs = observation_space().sample()
    obs["visible_entities"]["mask"][:] = 0
    s0 = model.initial_state(1, "cpu")
    out = model.forward_step(obs, s0, deterministic=False)
    assert out.action.shape == (1, 9) and out.action.dtype == torch.int8
    assert out.logits.shape == (1, 9)
    assert out.value.shape == (1,)

    # Verify exact 9-D Bernoulli joint log_prob and entropy
    dist = Bernoulli(logits=out.logits)
    torch.testing.assert_close(out.log_prob, dist.log_prob(out.action.float()).sum(dim=-1))
    torch.testing.assert_close(out.entropy, dist.entropy().sum(dim=-1))

    # Build inference model round-trip
    meta = model.export_metadata()
    rebuilt = build_inference_model(meta, model.state_dict(), "cpu")
    l1, _ = model.step_logits(model.preprocessor.to_tensors(obs, "cpu"), s0)
    l2, _ = rebuilt.step_logits(rebuilt.preprocessor.to_tensors(obs, "cpu"), rebuilt.initial_state(1, "cpu"))
    torch.testing.assert_close(l1, l2)


def test_gae_termination_vs_truncation_bootstrap():
    rewards = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    values = torch.tensor([[0.5], [0.5], [1.0], [1.5]])
    terminated = torch.tensor([[False], [True], [False], [False]])
    truncated = torch.tensor([[False], [False], [True], [False]])
    trunc_boot = torch.tensor([[0.0], [0.0], [10.0], [0.0]])
    next_val = torch.tensor([2.0])
    gamma, lam = 0.99, 0.95

    adv, ret = compute_gae(rewards, values, terminated, truncated, trunc_boot, next_val, gamma, lam)
    exp3 = 4.0 + gamma * 2.0 - 1.5
    exp2 = 3.0 + gamma * 10.0 - 1.0  # bootstraps from trunc_boot, does NOT propagate from step 3
    exp1 = 2.0 + 0.0 - 0.5            # terminal: bootstrap 0
    exp0 = (1.0 + gamma * 0.5 - 0.5) + gamma * lam * exp1

    torch.testing.assert_close(adv.squeeze(-1), torch.tensor([exp0, exp1, exp2, exp3]))
    torch.testing.assert_close(ret, adv + values)


def test_rollout_buffer_preserves_sequence_order():
    buf = RecurrentRolloutBuffer(rollout_steps=8, num_envs=2, device="cpu")
    model = DoomMindActorCritic(ActorCriticConfig(hidden_dim=64))
    state = model.initial_state(2, "cpu")
    for t in range(8):
        obs_t = _dummy_obs_batch(2)
        obs_t["vitals"][:, 0] = float(t)  # tag timestep into vitals[0]
        buf.add(
            obs_t=obs_t,
            action=torch.zeros(2, 9, dtype=torch.int8),
            log_prob=torch.zeros(2),
            value=torch.zeros(2),
            reward=torch.ones(2),
            terminated=torch.zeros(2, dtype=torch.bool),
            truncated=torch.zeros(2, dtype=torch.bool),
            trunc_bootstrap_value=torch.zeros(2),
            done_before=torch.zeros(2, dtype=torch.bool),
            state_before=state,
        )
    chunks = list(buf.iter_sequence_chunks(seq_len=4, num_minibatches=2))
    assert len(chunks) == 4  # 2 chunks x 2 minibatches
    for ch in chunks:
        times = ch.obs_seq["vitals"][:, 0, 0].tolist()
        assert times == [0.0, 1.0, 2.0, 3.0] or times == [4.0, 5.0, 6.0, 7.0]


def test_rnd_curiosity_frozen_target_and_normalization():
    rnd = RNDCuriosity(RNDConfig(enabled=True, coef=0.05, warmup_steps=0))
    target_before = [p.clone() for p in rnd.target.parameters()]
    pred_before = [p.clone() for p in rnd.predictor.parameters()]

    obs = _dummy_obs_batch(16)
    rew = rnd.compute_intrinsic_reward(obs, global_step=100)
    assert rew.shape == (16,) and torch.all(rew >= 0.0) and torch.all(torch.isfinite(rew))

    loss = rnd.update_predictor(obs)
    assert np.isfinite(loss)
    for b, a in zip(target_before, rnd.target.parameters()):
        torch.testing.assert_close(b, a)
    assert any(not torch.allclose(b, a) for b, a in zip(pred_before, rnd.predictor.parameters()))

    state = rnd.export_state()
    rnd2 = RNDCuriosity(RNDConfig(enabled=True, coef=0.05, warmup_steps=0))
    rnd2.load_exported_state(state)
    assert rnd2.rms.mean == rnd.rms.mean


def test_dev1_end_to_end_smoke_training_resume_and_doom_agent(tmp_path: Path):
    ckpt_dir = tmp_path / "dev1_ckpts"
    export_pt = tmp_path / "dev1_model.pt"

    cfg1 = TrainConfig(
        total_steps=256,
        num_envs=2,
        rollout_steps=64,
        checkpoint_dir=str(ckpt_dir),
        export_path=str(export_pt),
        trainer="dev1",
        seed=42,
        device="cpu",
    )
    res1 = run_training(cfg1)
    assert res1["steps"] == 256
    assert res1["architecture"] == "doom_mind_recurrent_v1"
    assert export_pt.is_file()

    # Resume to 384 steps
    cfg2 = TrainConfig(
        total_steps=384,
        num_envs=2,
        rollout_steps=64,
        checkpoint_dir=str(ckpt_dir),
        export_path=str(export_pt),
        trainer="dev1",
        resume=True,
        seed=42,
        device="cpu",
    )
    res2 = run_training(cfg2)
    assert res2["steps"] == 384

    # Load into official DoomAgent offline
    agent = DoomAgent(observation_space(), action_space(), "cpu", weights_path=export_pt)
    agent.reset()
    obs = observation_space().sample()
    obs["visible_entities"]["mask"][:] = 0
    act = agent.act(obs)
    assert act.shape == (9,) and act.dtype == np.int8 and np.all((act == 0) | (act == 1))


def test_async_workers_with_reward_shaper(tmp_path: Path):
    """Regression test: SubprocVectorDoomEnv (async_workers=True) with DoomRewardShaper must pickle cleanly."""
    cfg = TrainConfig(
        total_steps=128,
        num_envs=2,
        rollout_steps=64,
        async_workers=True,
        checkpoint_dir=str(tmp_path / "async_ckpts"),
        export_path=str(tmp_path / "async_model.pt"),
        trainer="dev1",
        seed=7,
        device="cpu",
    )
    res = run_training(cfg)
    assert res["steps"] == 128


def test_structured_action_head_and_agent_step(tmp_path: Path):
    cfg = ActorCriticConfig(hidden_dim=128, use_gru=True, action_mode="structured")
    model = DoomMindActorCritic(cfg)
    obs = observation_space().sample()
    obs["visible_entities"]["mask"][:] = 0

    s0 = model.initial_state(1, "cpu")
    out = model.forward_step(obs, s0, deterministic=False)
    assert out.logits.shape == (1, 12)
    assert out.action.shape == (1, 9) and out.action.dtype == torch.int8
    # Mutually exclusive movement/turn axes
    a = out.action[0]
    assert not (a[0] == 1 and a[1] == 1)
    assert not (a[2] == 1 and a[3] == 1)
    assert not (a[4] == 1 and a[5] == 1)

    # Sequence consistency check
    obs_seq = {k: v.unsqueeze(0).repeat(4, 1, *([1] * (v.ndim - 1))) for k, v in model.preprocessor.to_tensors(obs, "cpu").items()}
    act_seq = out.action.unsqueeze(0).repeat(4, 1, 1)
    logp, ent, val, _ = model.forward_sequence(obs_seq, s0, torch.zeros(4, 1, dtype=torch.bool), act_seq)
    assert logp.shape == (4, 1) and ent.shape == (4, 1) and val.shape == (4, 1)
    torch.testing.assert_close(logp[0], out.log_prob)

    # Round-trip save/load into DoomAgent
    ckpt = tmp_path / "structured.pt"
    torch.save({"metadata": model.export_metadata(), "model_state": model.state_dict()}, ckpt)
    agent = DoomAgent(observation_space(), action_space(), "cpu", weights_path=ckpt)
    agent.reset()
    act_det = agent.act(obs)
    assert act_det.shape == (9,) and act_det.dtype == np.int8
    assert not (act_det[0] == 1 and act_det[1] == 1)
    assert not (act_det[2] == 1 and act_det[3] == 1)
    assert not (act_det[4] == 1 and act_det[5] == 1)
