"""Benchmark trained BC speedrun bot across 20 seeds and save fastest MP4."""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional

import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import DEFAULT_WAD, DOOM_TICS_PER_SEC, DoomEnv
from features import FeatureExtractor
from routes import WaypointTracker, get_route
from train_bc import SpeedrunMLP


def evaluate_speedrun(
    wad: str = DEFAULT_WAD,
    map_name: str = "E1M1",
    model_path: str = "data/models/e1m1.pt",
    seeds: int = 20,
    seed_start: int = 1000,
    skill: int = 1,
    frame_repeat: int = 2,
    video_out: Optional[str] = "data/videos/e1m1.mp4",
    use_thresh_override: Optional[float] = None,
    attack_thresh_override: Optional[float] = None,
) -> Dict[str, float]:
    torch.set_num_threads(1)
    route = get_route(map_name)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    hidden_dims = ckpt.get("hidden_dims", [ckpt["hidden_dim"], ckpt["hidden_dim"]])
    model = SpeedrunMLP(
        input_dim=ckpt["input_dim"],
        hidden_dims=hidden_dims,
        num_buttons=ckpt["num_buttons"],
        dropout=0.05 if "hidden_dims" in ckpt else 0.0,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = ckpt["mean"]
    std = ckpt["std"]
    thresholds = ckpt.get("thresholds", np.full(ckpt["num_buttons"], 0.5, dtype=np.float32)).copy()
    if use_thresh_override is not None:
        thresholds[6] = float(use_thresh_override)
    if attack_thresh_override is not None and len(thresholds) > 7:
        thresholds[7] = float(attack_thresh_override)

    clear_times: List[float] = []
    stuck_counts: List[int] = []
    sr40_ratios: List[float] = []
    inf_times_ms: List[float] = []

    best_time = float("inf")
    best_frames: List[np.ndarray] = []

    with DoomEnv(
        wad=wad,
        map_name=route.map_name,
        skill=skill,
        frame_repeat=frame_repeat,
        window_visible=False,
        record_frames=bool(video_out),
        max_steps=route.max_steps,
    ) as env:
        tracker = WaypointTracker(route)
        features = FeatureExtractor(map_center=route.map_center, map_scale=route.map_scale)

        for i in range(seeds):
            seed = seed_start + i
            obs = env.reset(seed=seed)
            tracker.reset()
            features.reset()

            frames: List[np.ndarray] = []
            ep_stuck = 0
            ep_sr40 = 0
            ep_steps = 0
            done = False
            info = {"cleared": False, "time_sec": 0.0, "dead": False}

            while not done:
                if obs["screen_buffer"] is not None:
                    frames.append(obs["screen_buffer"])

                gv = obs["game_variables"]
                kills = float(gv[7]) if len(gv) > 7 else 0.0
                wp_xy = tracker.update(float(gv[0]), float(gv[1]), float(gv[2]), kills=kills)
                wp_progress = tracker.idx / max(len(route.waypoints) - 1, 1)
                vec = features.extract(
                    gv,
                    obs["depth_buffer"],
                    wp_xy,
                    obs["steps_since_use"],
                    labels=obs.get("labels"),
                    enemy_depth_max=0.75 if route.boss_loop is not None else 0.35,
                    wp_progress=wp_progress,
                )
                if vec[15] > 0.5:
                    ep_stuck += 1

                vec_in = vec[: ckpt["input_dim"]]
                t_inf0 = time.perf_counter()
                with torch.inference_mode():
                    x_in = torch.from_numpy(((vec_in - mean) / std)[None, :])
                    probs = torch.sigmoid(model(x_in)).squeeze(0).numpy()
                inf_times_ms.append((time.perf_counter() - t_inf0) * 1000.0)

                act = (probs >= thresholds).astype(np.float32)
                if act[0] > 0.5 and (act[2] > 0.5 or act[3] > 0.5):
                    ep_sr40 += 1

                obs, _rew, done, info = env.step(act)
                ep_steps += 1

            sr40_pct = 100.0 * ep_sr40 / max(ep_steps, 1)
            sr40_ratios.append(sr40_pct)
            stuck_counts.append(ep_stuck)

            status = "CLEAR" if info["cleared"] else ("DEAD" if info["dead"] else "TIMEOUT")
            print(
                f"Seed {seed}: {status:<7} | time={info['time_sec']:5.2f}s | "
                f"stuck_steps={ep_stuck:3d} | SR40={sr40_pct:4.1f}%"
            )

            if info["cleared"]:
                clear_times.append(info["time_sec"])
                if info["time_sec"] < best_time:
                    best_time = info["time_sec"]
                    best_frames = frames

    clear_rate = 100.0 * len(clear_times) / max(seeds, 1)
    mean_clear = float(np.mean(clear_times)) if clear_times else float("nan")
    best_clear = float(np.min(clear_times)) if clear_times else float("nan")
    mean_stuck = float(np.mean(stuck_counts))
    mean_sr40 = float(np.mean(sr40_ratios))
    mean_inf_ms = float(np.mean(inf_times_ms))

    print(f"\n=== {route.map_name} Speedrun Benchmark Summary ===")
    print(f"Seeds Evaluated     : {seeds} ({seed_start}..{seed_start + seeds - 1})")
    print(f"Clear Rate (%)      : {clear_rate:.1f}% ({len(clear_times)}/{seeds})")
    print(f"Mean Clear Time (s) : {mean_clear:.2f}s")
    print(f"Best Clear Time (s) : {best_clear:.2f}s")
    print(f"Mean Stuck Steps    : {mean_stuck:.1f}")
    print(f"Mean SR40 Usage (%) : {mean_sr40:.1f}%")
    print(f"Inference Latency   : {mean_inf_ms:.4f} ms/step")

    if video_out and best_frames:
        os.makedirs(os.path.dirname(os.path.abspath(video_out)), exist_ok=True)
        fps = DOOM_TICS_PER_SEC / float(frame_repeat)
        imageio.mimsave(video_out, best_frames, fps=fps)
        print(f"Saved fastest run MP4 ({best_clear:.2f}s, {len(best_frames)} frames @ {fps:.1f} fps) -> {video_out}")
    elif video_out:
        print("No completed runs to save as MP4.")

    return {
        "clear_rate": clear_rate,
        "mean_clear": mean_clear,
        "best_clear": best_clear,
        "mean_stuck": mean_stuck,
        "mean_sr40": mean_sr40,
        "latency_ms": mean_inf_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Ultimate Doom BC speedrun bot.")
    parser.add_argument("--wad", type=str, default=DEFAULT_WAD)
    parser.add_argument("--map", type=str, default="E1M1")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--skill", type=int, default=1)
    parser.add_argument("--frame-repeat", type=int, default=2)
    parser.add_argument("--video-out", type=str, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--use-thresh", type=float, default=None)
    parser.add_argument("--attack-thresh", type=float, default=None)
    args = parser.parse_args()

    slug = args.map.strip().lower()
    model_path = args.model or f"data/models/{slug}.pt"
    video_out = None if args.no_video else (args.video_out or f"data/videos/{slug}.mp4")

    evaluate_speedrun(
        wad=args.wad,
        map_name=args.map,
        model_path=model_path,
        seeds=args.seeds,
        seed_start=args.seed_start,
        skill=args.skill,
        frame_repeat=args.frame_repeat,
        video_out=video_out,
        use_thresh_override=args.use_thresh,
        attack_thresh_override=args.attack_thresh,
    )


if __name__ == "__main__":
    main()
