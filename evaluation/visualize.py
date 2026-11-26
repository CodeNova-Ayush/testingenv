"""Visual playback and video/GIF recording utility for DOOM-MIND `DoomAgent`.

Examples:
    # Save an upscaled MP4 (or GIF) of the agent playing a map
    uv run python -m evaluation.visualize --map maps/two_rooms.wad --out /tmp/doom_play.mp4

    # Watch live in a desktop window (macOS/Linux with display)
    uv run python -m evaluation.visualize --map maps/progression/val_progression_00_s5300.wad --live
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from doom_env import action_space as official_action_space
from doom_env import observation_space as official_observation_space
from doom_env import spaces as S

from environments.env_factory import make_doom_env, safe_close
from environments.interfaces import validate_action_array
from submission.agent import DoomAgent


def _active_buttons(action: np.ndarray) -> str:
    return ",".join(S.BUTTONS[i] for i, v in enumerate(action) if int(v) == 1) or "NOOP"


def run_visual_episode(
    wad: str = "maps/two_rooms.wad",
    map_name: str = "MAP01",
    *,
    episode_ticks: int = 1400,
    seed: int = 0,
    device: str = "cpu",
    weights_path: str | None = None,
    live: bool = False,
    out_video: str | None = "/tmp/doom_play.mp4",
    fps: int = 12,
    scale: int = 4,
) -> dict:
    """Run one episode of `DoomAgent` through `doom_env`, displaying live and/or saving video."""
    agent = (
        DoomAgent(official_observation_space(), official_action_space(), device, weights_path=weights_path)
        if weights_path is not None
        else DoomAgent(official_observation_space(), official_action_space(), device)
    )
    env = make_doom_env(wad, map_name, episode_ticks=episode_ticks, render_buffers=True)

    frames: list[np.ndarray] = []
    pygame_mod = None
    screen = None

    try:
        obs, _ = env.reset(seed=seed)
        agent.reset()
        frames.append(obs["rgb"].copy())

        if live:
            import pygame

            pygame_mod = pygame
            pygame.init()
            screen = pygame.display.set_mode((S.SCREEN_WIDTH * scale, S.SCREEN_HEIGHT * scale))
            pygame.display.set_caption(f"DOOM-MIND | {wad}:{map_name}")

        step = 0
        while True:
            action = validate_action_array(agent.act(obs), env.action_space.shape)
            obs, _, term, trunc, info = env.step(action)
            step += 1
            frames.append(obs["rgb"].copy())

            if live and pygame_mod is not None and screen is not None:
                for event in pygame_mod.event.get():
                    if event.type == pygame_mod.QUIT:
                        term = True
                        break
                surf = pygame_mod.surfarray.make_surface(np.transpose(obs["rgb"], (1, 0, 2)))
                scaled = pygame_mod.transform.scale(surf, (S.SCREEN_WIDTH * scale, S.SCREEN_HEIGHT * scale))
                screen.blit(scaled, (0, 0))
                priv = env.privileged_state()
                pygame_mod.display.set_caption(
                    f"DOOM-MIND | step={step} HP={priv['health']:.0f} kills={priv['kills']} "
                    f"keys={int(np.sum(priv['keys']))} act={_active_buttons(action)}"
                )
                pygame_mod.display.flip()
                time.sleep(1.0 / max(1, fps))

            if term or trunc:
                break

        final_priv = env.privileged_state()
    finally:
        safe_close(env)
        if pygame_mod is not None:
            pygame_mod.quit()

    saved_path = None
    if out_video:
        out = Path(out_video)
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to export MP4/GIF video; install ffmpeg or pass --no-video")
        raw_bytes = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
        w_out, h_out = S.SCREEN_WIDTH * scale, S.SCREEN_HEIGHT * scale
        cmd = [
            ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{S.SCREEN_WIDTH}x{S.SCREEN_HEIGHT}",
            "-r", str(fps),
            "-i", "-",
            "-vf", f"scale={w_out}:{h_out}:flags=neighbor",
        ]
        if out.suffix.lower() == ".gif":
            cmd.append(str(out))
        else:
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)])
        subprocess.run(cmd, input=raw_bytes, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        saved_path = str(out)

    return {
        "wad": wad,
        "map_name": map_name,
        "steps": len(frames) - 1,
        "kills": int(final_priv["kills"]),
        "health": float(final_priv["health"]),
        "keys": int(np.sum(final_priv["keys"])),
        "exit_reached": bool(final_priv["exit_reached"]),
        "video_path": saved_path,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Watch DoomAgent play DOOM live or export MP4/GIF")
    ap.add_argument("--map", default="maps/two_rooms.wad", help="WAD[:MAP] spec")
    ap.add_argument("--ticks", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--live", action="store_true", help="Open a live pygame playback window")
    ap.add_argument("--out", default="/tmp/doom_play.mp4", help="Output .mp4 or .gif path")
    ap.add_argument("--no-video", action="store_true", help="Skip saving video file")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args(argv)

    wad, _, map_name = args.map.partition(":")
    res = run_visual_episode(
        wad=wad,
        map_name=map_name or "MAP01",
        episode_ticks=args.ticks,
        seed=args.seed,
        device=args.device,
        weights_path=args.weights,
        live=args.live,
        out_video=None if args.no_video else args.out,
        fps=args.fps,
    )
    print(res)


if __name__ == "__main__":
    main()
