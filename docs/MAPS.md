# DOOM-MIND Map Collection & Procedural Generation

## Overview

The competition provides only `maps/two_rooms.wad` as a smoke-test map. DOOM-MIND builds a validated 66-map multi-source training, validation, and held-out test suite tracked in `maps/map_manifest.json`.

## Map Sources & Licenses

| Source | Count | License | Split Allocation |
| --- | --- | --- | --- |
| DOOM-MIND Procedural UDMF (`environments/procedural_maps.py`) | 50 | MIT (original) | 30 `train` (seeds 1000+), 10 `val` (seeds 5000+), 10 `test` (seeds 9000+) |
| ViZDoom Scenarios (`vizdoom://scenarios/*.wad`) | 9 | MIT | 6 `train`, 3 `val` |
| Freedoom Phase 2 (`builtin://freedoom2.wad:MAP01-06`) | 6 | BSD-3-Clause | 3 `train`, 2 `val`, 1 `test` |
| Official Template (`maps/two_rooms.wad`) | 1 | Template | `smoke` only |

## Procedural UDMF Generator (Obsidian Alternative)

Rather than requiring an external compiled C++ Obsidian binary across macOS ARM64 and Colab Linux, `environments/procedural_maps.py` implements a deterministic pure-Python ZDoom UDMF compiler using `doom_env.wad.write_wad` and Freedoom2 textures bundled with ViZDoom.

- Every generated map has < 20 sectors (well under ViZDoom's 2,048 sector limit).
- Every generated map is verified solvable by grid BFS (`verify_grid_solvable`) prior to WAD emission.
- Train, validation, and test seed ranges are strictly disjoint (`1000+`, `5000+`, `9000+`), with varied cell sizes (`64`-`128`), themes, room topologies, door placements, keycard colors (Red/Blue/Yellow), and enemy/item distributions.

## Categories

- **Category A (`combat`)**: Arenas with cover pillars, varied enemy classes (`Zombieman`, `ShotgunGuy`, `Imp`, `Demon`, `Cacodemon`), weapons, armor, and exits.
- **Category B (`navigation`)**: Procedural DFS mazes with controlled loops, dead ends, breadcrumb items, and exits.
- **Category C (`exploration`)**: Multi-room interconnected layouts with push-doors (`special=12`) and side supply rooms.
- **Category D (`progression`)**: Branching hub-and-spoke layouts with keycards in side wings and matching locked doors (`special=13`, lock `129/130/131`) guarding the exit, requiring exploration + backtracking.
- **Category E (`gauntlet`)**: Multi-wing complexes combining Red + Blue sequential keycards, locked doors, ambushes, resource scarcity, and exit vaults.

## Validation

Every entry in `maps/map_manifest.json` was validated by `environments/map_validator.py` (`66/66 passed`, `0 failed`). Regenerate and re-validate at any time with:
```bash
python -m environments.map_registry
```
