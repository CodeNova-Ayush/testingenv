"""Resumable checkpoint manager supporting local and Google Drive directories."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CheckpointMetadata:
    step: int
    update: int
    episodes: int
    stage_id: int
    val_score: float = -1e9
    architecture: str = "baseline"
    config: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        states["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            states["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return states


def _restore_rng_states(states: dict[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    try:
        import torch

        if "torch_cpu" in states:
            torch.set_rng_state(states["torch_cpu"])
        if "torch_cuda" in states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["torch_cuda"])
    except ImportError:
        pass


class CheckpointManager:
    """Saves/restores latest, periodic, and best-validation checkpoints.

    Supports both PyTorch `.pt` bundles and pure-NumPy `.npz`+JSON bundles so
    smoke tests run even in environments without PyTorch installed.
    """

    def __init__(self, checkpoint_dir: str | Path, *, keep_last_k: int = 3):
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = keep_last_k
        self.best_score: float = -1e9

        best_meta = self.dir / "best_meta.json"
        if best_meta.is_file():
            try:
                self.best_score = float(json.loads(best_meta.read_text()).get("val_score", -1e9))
            except Exception:
                pass

    def save(
        self,
        *,
        model_state: Any,
        optimizer_state: Any,
        curriculum_state: dict[str, Any] | None,
        metadata: CheckpointMetadata,
        is_best: bool | None = None,
    ) -> Path:
        try:
            import torch

            use_torch = True
        except ImportError:
            use_torch = False

        payload = {
            "model_state": model_state,
            "optimizer_state": optimizer_state,
            "curriculum_state": curriculum_state,
            "metadata": asdict(metadata),
            "rng_states": _capture_rng_states(),
        }

        ext = ".pt" if use_torch else ".pkl"
        step_path = self.dir / f"ckpt_step_{metadata.step:09d}{ext}"
        latest_path = self.dir / f"latest{ext}"
        best_path = self.dir / f"best{ext}"

        if use_torch:
            torch.save(payload, step_path)
        else:
            import pickle

            with open(step_path, "wb") as f:
                pickle.dump(payload, f)

        shutil.copy2(step_path, latest_path)
        (self.dir / "latest_meta.json").write_text(json.dumps(asdict(metadata), indent=2) + "\n")

        if is_best is None:
            is_best = metadata.val_score > self.best_score
        if is_best:
            self.best_score = metadata.val_score
            shutil.copy2(step_path, best_path)
            (self.dir / "best_meta.json").write_text(json.dumps(asdict(metadata), indent=2) + "\n")

        self._prune_old(ext)
        return step_path

    def _prune_old(self, ext: str) -> None:
        if self.keep_last_k <= 0:
            return
        periodic = sorted(self.dir.glob(f"ckpt_step_*{ext}"))
        for old in periodic[: max(0, len(periodic) - self.keep_last_k)]:
            old.unlink(missing_ok=True)

    def latest_path(self) -> Path | None:
        for ext in (".pt", ".pkl"):
            p = self.dir / f"latest{ext}"
            if p.is_file():
                return p
        return None

    def load(self, path: str | Path | None = None, *, map_location: str = "cpu") -> dict[str, Any]:
        target = Path(path) if path is not None else self.latest_path()
        if target is None or not target.is_file():
            raise FileNotFoundError(f"No checkpoint found in {self.dir}")
        try:
            if target.suffix == ".pt":
                import torch

                payload = torch.load(target, map_location=map_location, weights_only=False)
            else:
                import pickle

                with open(target, "rb") as f:
                    payload = pickle.load(f)
        except Exception as exc:
            raise RuntimeError(f"Corrupted or unreadable checkpoint at {target}: {exc}") from exc
        if not isinstance(payload, dict) or "model_state" not in payload or "metadata" not in payload:
            raise RuntimeError(f"Invalid checkpoint structure in {target}: missing required keys")
        _restore_rng_states(payload.get("rng_states"))
        return payload

    def export_inference_weights(self, model_state: Any, out_path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Export lightweight inference-only weights (no optimizer/buffer/RNG blobs)."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        bundle = {"model_state": model_state, "metadata": metadata or {}}
        if out.suffix in (".pt", ".pth"):
            import torch

            torch.save(bundle, out)
        elif out.suffix == ".npz":
            if not isinstance(model_state, dict):
                raise TypeError("NumPy .npz export requires a dict of ndarrays")
            np.savez(out, **model_state)
        else:
            import pickle

            with open(out, "wb") as f:
                pickle.dump(bundle, f)
        return out
