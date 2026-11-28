# DOOM-MIND Neural Architecture (Developer 1)

## 1. Overview & Tensor Flow

`DoomMindActorCritic` ([models/actor_critic.py](file:///Users/ayushmishra/Downloads/YUGAANTER%20PROJECT/models/actor_critic.py)) is a custom ego-centric, multimodal, recurrent Actor-Critic network operating strictly on official `doom_env` observations (`CONTRACT_VERSION = 1.0.0-draft`).

```text
rays (distance (B,64), hit_type (B,64)) ─────────▶ CircularRayEncoder ─────▶ (B, 128) ──┐
entities (feat (B,32,5), type (B,32), mask (B,32)) ▶ EntityAttentionEncoder ▶ (B, 96) ───┼─▶ MultimodalFusion ─▶ (B, 256)
vitals ((B, 17)) ────────────────────────────────▶ VitalsEncoder ──────────▶ (B, 64) ───┘          │
rgb/depth (optional (B,3/1,120,160)) ────────────▶ VisualEncoder (0 or 64) ──────────────┘          ▼
                                                                                            SpatialMemoryCore (GRU ± Episodic) ─▶ (B, 256)
                                                                                                   │
                                                                                   ┌───────────────┴───────────────┐
                                                                                   ▼                               ▼
                                                                         actor_head -> (B, 9)           critic_head -> (B,)
                                                                     (9 independent Bernoulli logits)     (scalar state value)
```

## 2. Observation Schema & Normalization (`models/observation_preprocessor.py`)

| Field | Raw Space | Preprocessing | Output Shape / Dtype |
| --- | --- | --- | --- |
| `rays.distance` | `Box(0, 1, (64,), float32)` | `nan_to_num`, clip `[0, 1]` | `(B, 64) float32` |
| `rays.hit_type` | `MultiDiscrete([6]*64)` | clip `[0, 5]` (`0` none, `1` wall, `2` door, `3` locked, `4` enemy, `5` item) | `(B, 64) int64` |
| `visible_entities.features` | `Box(-inf, inf, (32,5), float32)` | dist `[0,4]`, sin/cos `[-1,1]`, rel_vel `/20` clipped `[-5,5]`, zeroed by mask | `(B, 32, 5) float32` |
| `visible_entities.entity_type` | `MultiDiscrete([12]*32)` | clip `[0, 11]`, zeroed (`0=pad`) when `mask == 0` | `(B, 32) int64` |
| `visible_entities.mask` | `MultiBinary(32)` | binary `{0.0, 1.0}` | `(B, 32) float32` |
| `vitals` | `Box(-inf, inf, (17,), float32)` | HP/armor `/100`, weapon `/7`, ammos `/100`, 6 keys `{0,1}`, ego vel `/20` | `(B, 17) float32` |
| `rgb` / `depth` (optional) | `(120,160,3/1) uint8` | transpose NHWC→NCHW, divide by `255.0` | `(B, 3/1, 120, 160) float32` |

## 3. Component Modules

- **Ray Encoder (`models/ray_encoder.py`)**: Projects distance (`1 -> 16`) + embeds hit types (`Embedding(6, 16)`), applies a stem + 2 residual circular Conv1D blocks (`padding_mode="circular"`, preserving 0°↔360° wrap-around continuity), pools into 8 directional sectors (`45°` each) + global mean/max → `128-D`.
- **Entity Encoder (`models/entity_encoder.py`)**: Embeds 12 entity classes (`padding_idx=0`), combines with 5 continuous features via a 2-layer MLP (`64-D` tokens), runs masked 4-head self-attention + learned query pooling over valid slots (`mask == 1`), and uses an explicit learned `empty_scene_emb` fallback when 0 entities are visible to prevent `softmax(-inf)` NaNs → `96-D`.
- **Vitals Encoder (`models/vitals_encoder.py`)**: Embeds discrete `selected_weapon` (`Embedding(8, 8)`) separately from continuous health, armor, ammo, velocities, and 6 binary key flags → `64-D`.
- **Optional Visual Encoder (`models/visual_encoder.py`)**: Modular 3-layer strided CNN + GroupNorm + SiLU supporting spatial-only, depth, RGB, or RGB+depth modes (`64-D` when enabled).
- **Multimodal Fusion (`models/fusion.py`)**: Projects each active modality to `96-D`, computes learned sigmoid modality gates, and applies a residual MLP → `256-D`.
- **Spatial Memory (`models/spatial_memory.py`)**: Supports `use_gru=False` (feedforward ablation), `use_gru=True` (`GRU(256, 256)`), and `use_episodic_memory=True` (16-slot ring buffer queried via scaled dot-product attention). Both GRU state and episodic buffers reset per environment index whenever `done_mask` fires.
- **Actor-Critic & Action Space (`models/actor_critic.py`)**: Orthogonal initialization (`gain=0.01` on actor logits, `1.0` on critic), 9 independent `Bernoulli(logits=...)` dimensions (`MultiBinary(9)`), deterministic inference via `logits > 0.0`, and `build_inference_model` hook for `submission/model.py`.
