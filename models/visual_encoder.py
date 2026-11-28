"""Optional lightweight CNN visual encoders for RGB and depth (`models/visual_encoder.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_conv_tower(in_channels: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, 16, kernel_size=5, stride=4, padding=2),  # 120x160 -> 30x40
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 30x40 -> 15x20
        nn.GroupNorm(4, 32),
        nn.SiLU(),
        nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),  # 15x20 -> 8x10
        nn.GroupNorm(4, 48),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((2, 3)),  # -> 48 * 6 = 288
        nn.Flatten(),
        nn.Linear(48 * 6, out_dim),
        nn.LayerNorm(out_dim),
        nn.SiLU(),
    )


class VisualEncoder(nn.Module):
    """Modular optional RGB and/or depth visual encoder.

    Supports four configurations:
      - spatial-only (`use_rgb=False, use_depth=False`): outputs `None` (zero compute)
      - depth-only (`use_depth=True`)
      - rgb-only (`use_rgb=True`)
      - rgb + depth (`use_rgb=True, use_depth=True`)
    """

    def __init__(self, *, use_rgb: bool = False, use_depth: bool = False, output_dim: int = 64):
        super().__init__()
        self.use_rgb = bool(use_rgb)
        self.use_depth = bool(use_depth)
        self.output_dim = output_dim if (self.use_rgb or self.use_depth) else 0

        self.rgb_net = _make_conv_tower(3, output_dim) if self.use_rgb else None
        self.depth_net = _make_conv_tower(1, output_dim) if self.use_depth else None
        if self.use_rgb and self.use_depth:
            self.combine = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.LayerNorm(output_dim),
                nn.SiLU(),
            )
        else:
            self.combine = None

    def forward(
        self,
        rgb: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not self.use_rgb and not self.use_depth:
            return None
        feats = []
        if self.use_rgb:
            if rgb is None:
                raise ValueError("VisualEncoder configured with use_rgb=True, but rgb=None")
            feats.append(self.rgb_net(rgb))
        if self.use_depth:
            if depth is None:
                raise ValueError("VisualEncoder configured with use_depth=True, but depth=None")
            feats.append(self.depth_net(depth))
        if len(feats) == 1:
            return feats[0]
        return self.combine(torch.cat(feats, dim=-1))
