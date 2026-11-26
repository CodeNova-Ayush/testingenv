"""Generalization & ablation comparison utilities for DOOM-MIND."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.evaluate import evaluate_checkpoint


def compare_splits(
    *,
    seeds: tuple[int, ...] = (0,),
    max_maps_per_split: int = 5,
    device: str = "cpu",
    weights_path: str | None = None,
) -> dict[str, Any]:
    """Compare agent metrics across train, validation, and held-out test splits."""
    out: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        res = evaluate_checkpoint(
            splits=(split,),
            seeds=seeds,
            max_maps=max_maps_per_split,
            device=device,
            weights_path=weights_path,
        )
        out[split] = {
            "overall": res["overall"],
            "by_category": res["by_category"],
        }
    return out


ABLATION_VARIANTS = (
    "Basic spatial PPO",
    "PPO + GRU",
    "PPO + GRU + curiosity",
    "PPO + GRU + episodic memory",
    "Final proposed architecture",
)


def format_ablation_table(results_by_variant: dict[str, dict[str, Any]]) -> str:
    """Format a Markdown comparison table across model variants using measured metrics only."""
    header = (
        "| Variant | Exit Rate (mean±std) | Kills (mean±std) | Keys (mean) | "
        "Unique Cells (mean) | Latency p95 (ms) |\n"
        "| --- | --- | --- | --- | --- | --- |"
    )
    rows = [header]
    for name in ABLATION_VARIANTS:
        overall = results_by_variant.get(name, {}).get("overall")
        if not overall:
            rows.append(f"| {name} | pending | pending | pending | pending | pending |")
            continue
        er = overall.get("exit_reached", {})
        kl = overall.get("kills", {})
        ky = overall.get("keys_collected", {})
        uc = overall.get("unique_cells", {})
        lt = overall.get("p95_latency_ms", {})
        rows.append(
            f"| {name} | {er.get('mean', 0.0):.3f}±{er.get('std', 0.0):.3f} | "
            f"{kl.get('mean', 0.0):.2f}±{kl.get('std', 0.0):.2f} | "
            f"{ky.get('mean', 0.0):.2f} | {uc.get('mean', 0.0):.1f} | {lt.get('mean', 0.0):.2f} |"
        )
    return "\n".join(rows)


def save_generalization_report(report: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return p
