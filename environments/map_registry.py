"""Training and validation map registry, manifest persistence, and curated suite builder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .map_validator import validate_map
from .procedural_maps import generate_map_spec, write_grid_wad

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "maps" / "map_manifest.json"
ENV_MANIFEST_PATH = REPO_ROOT / "environments" / "map_manifest.json"

CATEGORY_DIR = {
    "combat": "combat",
    "navigation": "navigation",
    "exploration": "exploration",
    "progression": "progression",
    "gauntlet": "gauntlet",
}


@dataclass
class MapEntry:
    map_id: str
    wad_path: str
    map_name: str
    category: str
    difficulty: int
    split: str
    episode_ticks: int = 2100
    seed: int | None = None
    source: str = ""
    license: str = ""
    validation_status: str = "unvalidated"
    num_sectors: int = 0
    num_doors: int = 0
    num_locked_doors: int = 0
    generation_metadata: dict[str, Any] = field(default_factory=dict)


class MapRegistry:
    """Queryable manifest of validated DOOM-MIND training, validation, and test maps."""

    def __init__(self, entries: list[MapEntry] | None = None):
        self.entries: list[MapEntry] = list(entries or [])
        self._by_id: dict[str, MapEntry] = {e.map_id: e for e in self.entries}

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MANIFEST_PATH, *, check_sync: bool = True) -> "MapRegistry":
        p = Path(path)
        if not p.is_file() and path == DEFAULT_MANIFEST_PATH and ENV_MANIFEST_PATH.is_file():
            p = ENV_MANIFEST_PATH
        if (
            check_sync
            and p.resolve() in (DEFAULT_MANIFEST_PATH.resolve(), ENV_MANIFEST_PATH.resolve())
            and DEFAULT_MANIFEST_PATH.is_file()
            and ENV_MANIFEST_PATH.is_file()
        ):
            if DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8") != ENV_MANIFEST_PATH.read_text(encoding="utf-8"):
                raise RuntimeError(
                    "Manifest mismatch between maps/map_manifest.json and environments/map_manifest.json. "
                    "Re-run `python -m environments.map_registry` to resynchronize."
                )
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = [MapEntry(**item) for item in data.get("maps", [])]
        return cls(entries)

    def save(self, path: str | Path = DEFAULT_MANIFEST_PATH, *, sync_env_copy: bool = True) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "count": len(self.entries),
            "maps": [asdict(e) for e in self.entries],
        }
        text = json.dumps(payload, indent=2) + "\n"
        p.write_text(text, encoding="utf-8")
        if sync_env_copy and p.resolve() != ENV_MANIFEST_PATH.resolve():
            ENV_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
            ENV_MANIFEST_PATH.write_text(text, encoding="utf-8")
        return p

    def add(self, entry: MapEntry) -> None:
        self._by_id[entry.map_id] = entry
        self.entries = list(self._by_id.values())

    def get(self, map_id: str) -> MapEntry:
        return self._by_id[map_id]

    def filter(
        self,
        *,
        categories: list[str] | tuple[str, ...] | None = None,
        splits: list[str] | tuple[str, ...] | None = None,
        min_difficulty: int = 1,
        max_difficulty: int = 5,
        validated_only: bool = True,
        sources: list[str] | tuple[str, ...] | None = None,
    ) -> list[MapEntry]:
        out = []
        for e in self.entries:
            if validated_only and e.validation_status != "passed":
                continue
            if categories is not None and e.category not in categories:
                continue
            if splits is not None and e.split not in splits:
                continue
            if not (min_difficulty <= e.difficulty <= max_difficulty):
                continue
            if sources is not None and e.source not in sources:
                continue
            out.append(e)
        return out

    def sample(
        self,
        rng: np.random.Generator,
        **filter_kwargs,
    ) -> MapEntry:
        candidates = self.filter(**filter_kwargs)
        if not candidates:
            raise ValueError(f"No maps match filter {filter_kwargs}")
        return candidates[int(rng.integers(0, len(candidates)))]

    def summary(self) -> dict[str, Any]:
        by_cat: dict[str, int] = {}
        by_split: dict[str, int] = {}
        passed = 0
        for e in self.entries:
            by_cat[e.category] = by_cat.get(e.category, 0) + 1
            by_split[e.split] = by_split.get(e.split, 0) + 1
            if e.validation_status == "passed":
                passed += 1
        return {
            "total": len(self.entries),
            "validated_passed": passed,
            "by_category": by_cat,
            "by_split": by_split,
        }

    def verify_integrity(self) -> list[str]:
        """Check manifest entries for missing WADs, duplicate paths/IDs, and cross-split seed overlaps."""
        from .env_factory import resolve_wad_path

        errors: list[str] = []
        seen_ids: set[str] = set()
        seen_specs: set[tuple[str, str]] = set()
        seeds_by_split: dict[str, set[int]] = {}

        for e in self.entries:
            if e.map_id in seen_ids:
                errors.append(f"Duplicate map_id: {e.map_id}")
            seen_ids.add(e.map_id)

            spec = (e.wad_path, e.map_name.upper())
            if spec in seen_specs:
                errors.append(f"Duplicate map path+lump: {spec}")
            seen_specs.add(spec)

            try:
                resolve_wad_path(e.wad_path)
            except FileNotFoundError:
                errors.append(f"Missing WAD file for {e.map_id}: {e.wad_path}")

            if e.seed is not None:
                seeds_by_split.setdefault(e.split, set()).add(e.seed)

        splits = sorted(seeds_by_split)
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s1, s2 = splits[i], splits[j]
                overlap = seeds_by_split[s1] & seeds_by_split[s2]
                if overlap:
                    errors.append(f"Seed overlap between {s1} and {s2}: {sorted(overlap)[:5]}")
        return errors


def build_curated_map_suite(
    *,
    train_per_category: int = 6,
    val_per_category: int = 2,
    test_per_category: int = 2,
    validate_all: bool = True,
) -> MapRegistry:
    """Generate procedural maps across Categories A-E, register built-in ViZDoom & Freedoom2
    maps with strict train/val/test seed separation, validate every entry, and save manifest.
    """
    registry = MapRegistry()

    # 1. Official starter test map (smoke only, never used as held-out evaluation claim)
    registry.add(
        MapEntry(
            map_id="smoke_two_rooms",
            wad_path="maps/two_rooms.wad",
            map_name="MAP01",
            category="exploration",
            difficulty=1,
            split="smoke",
            episode_ticks=2100,
            source="Official Starter Template",
            license="Template License",
        )
    )

    # 2. Freely licensed ViZDoom scenario WADs (MIT License, bundled in vizdoom package)
    vizdoom_entries = [
        ("vd_basic", "vizdoom://scenarios/basic.wad", "combat", 1, "train", 600),
        ("vd_defend_line", "vizdoom://scenarios/defend_the_line.wad", "combat", 2, "train", 1400),
        ("vd_defend_center", "vizdoom://scenarios/defend_the_center.wad", "combat", 3, "train", 1400),
        ("vd_deadly_corridor", "vizdoom://scenarios/deadly_corridor.wad", "combat", 3, "val", 1400),
        ("vd_take_cover", "vizdoom://scenarios/take_cover.wad", "combat", 2, "train", 1400),
        ("vd_predict_pos", "vizdoom://scenarios/predict_position.wad", "combat", 2, "val", 1000),
        ("vd_health_gather", "vizdoom://scenarios/health_gathering.wad", "navigation", 1, "train", 1400),
        ("vd_health_supreme", "vizdoom://scenarios/health_gathering_supreme.wad", "navigation", 2, "train", 1400),
        ("vd_my_way_home", "vizdoom://scenarios/my_way_home.wad", "exploration", 2, "val", 2100),
    ]
    for mid, wpath, cat, diff, split, ticks in vizdoom_entries:
        registry.add(
            MapEntry(
                map_id=mid,
                wad_path=wpath,
                map_name="MAP01",
                category=cat,
                difficulty=diff,
                split=split,
                episode_ticks=ticks,
                source="ViZDoom Scenarios",
                license="MIT",
            )
        )

    # 3. Freely licensed Freedoom2 maps (BSD-3-Clause, bundled in vizdoom package)
    freedoom_entries = [
        ("fd2_map01", "MAP01", "exploration", 2, "train", 2800),
        ("fd2_map02", "MAP02", "progression", 3, "train", 3500),
        ("fd2_map03", "MAP03", "gauntlet", 4, "train", 4200),
        ("fd2_map04", "MAP04", "progression", 3, "val", 3500),
        ("fd2_map05", "MAP05", "gauntlet", 4, "val", 4200),
        ("fd2_map06", "MAP06", "gauntlet", 5, "test", 4200),
    ]
    for mid, mname, cat, diff, split, ticks in freedoom_entries:
        registry.add(
            MapEntry(
                map_id=mid,
                wad_path="builtin://freedoom2.wad",
                map_name=mname,
                category=cat,
                difficulty=diff,
                split=split,
                episode_ticks=ticks,
                source="Freedoom Phase 2",
                license="BSD-3-Clause",
            )
        )

    # 4. Procedural UDMF WADs (strictly separated seed ranges: train=1000+, val=5000+, test=9000+)
    split_cfg = [
        ("train", 1000, train_per_category),
        ("val", 5000, val_per_category),
        ("test", 9000, test_per_category),
    ]
    default_ticks = {
        "combat": 1800,
        "navigation": 2100,
        "exploration": 2800,
        "progression": 3500,
        "gauntlet": 4200,
    }
    for cat_idx, cat in enumerate(CATEGORY_DIR):
        for split, base_seed, count in split_cfg:
            for k in range(count):
                seed = base_seed + cat_idx * 100 + k
                difficulty = 1 + (k % 4) if cat != "gauntlet" else 2 + (k % 4)
                difficulty = min(5, difficulty)
                spec = generate_map_spec(cat, seed=seed, difficulty=difficulty, split=split)
                rel_path = f"maps/{CATEGORY_DIR[cat]}/{split}_{cat}_{k:02d}_s{seed}.wad"
                write_grid_wad(
                    REPO_ROOT / rel_path,
                    spec.grid,
                    cell_size=spec.cell_size,
                    player_angle=spec.player_angle,
                    theme_idx=spec.theme_idx,
                )
                registry.add(
                    MapEntry(
                        map_id=f"proc_{cat}_{split}_{k:02d}",
                        wad_path=rel_path,
                        map_name="MAP01",
                        category=cat,
                        difficulty=difficulty,
                        split=split,
                        episode_ticks=default_ticks[cat],
                        seed=seed,
                        source="DOOM-MIND Procedural UDMF",
                        license="MIT",
                        generation_metadata={
                            "cell_size": spec.cell_size,
                            "theme_idx": spec.theme_idx,
                            "grid_shape": [len(spec.grid), len(spec.grid[0])],
                            **(spec.metadata or {}),
                        },
                    )
                )

    if validate_all:
        for entry in registry.entries:
            res = validate_map(entry.wad_path, entry.map_name, smoke_steps=8, episode_ticks=80)
            entry.validation_status = "passed" if res.valid else "failed"
            entry.num_sectors = res.num_sectors
            entry.num_doors = res.num_doors
            entry.num_locked_doors = res.num_locked_doors
            if not res.valid:
                entry.generation_metadata["validation_errors"] = res.errors

    registry.save(DEFAULT_MANIFEST_PATH)
    return registry


if __name__ == "__main__":
    reg = build_curated_map_suite()
    print(json.dumps(reg.summary(), indent=2))
