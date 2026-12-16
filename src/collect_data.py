"""Collect (17-D state, 8-D action) speedrun datasets via teacher or human play."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import DEFAULT_WAD, DoomEnv
from features import FeatureExtractor
from routes import SpeedrunTeacher, WaypointTracker, get_route


def collect_teacher(
    wad: str,
    map_name: str,
    episodes: int,
    skill: int,
    frame_repeat: int,
    seed_start: int,
    out_path: str,
    noise_prob: float = 0.03,
    keep_percentile: float = 100.0,
) -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed_start)
    route = get_route(map_name)

    ep_records = []
    cleared_count = 0
    clear_times = []

    with DoomEnv(
        wad=wad,
        map_name=route.map_name,
        skill=skill,
        frame_repeat=frame_repeat,
        window_visible=False,
        max_steps=route.max_steps,
    ) as env:
        tracker = WaypointTracker(route)
        features = FeatureExtractor(map_center=route.map_center, map_scale=route.map_scale)
        teacher = SpeedrunTeacher(route, use_sr40=True)

        for ep in range(episodes):
            seed = seed_start + ep
            obs = env.reset(seed=seed)
            tracker.reset()
            features.reset()
            teacher.reset()

            sr40_side = 1
            ep_noise = noise_prob if (ep % 2 == 1) else 0.0

            ep_x, ep_y = [], []
            done = False
            info = {"cleared": False, "time_sec": 0.0}

            while not done:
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
                depth_5 = vec[6:11]
                stuck = bool(vec[15] > 0.5)
                enemy_in_crosshair = bool(vec[17] > 0.5)
                nearest_enemy_dx = float(vec[18])

                act = teacher.act(
                    gv,
                    depth_5,
                    tracker.current,
                    tracker.is_final,
                    obs["steps_since_use"],
                    stuck,
                    sr40_side=sr40_side,
                    enemy_in_crosshair=enemy_in_crosshair,
                    nearest_enemy_dx=nearest_enemy_dx,
                    nearest_enemy_depth=features.last_nearest_enemy_depth,
                )

                ep_x.append(vec)
                ep_y.append(act)

                exec_act = act.copy()
                if ep_noise > 0.0 and rng.random() < ep_noise:
                    turn_bit = 4 if rng.random() < 0.5 else 5
                    exec_act[turn_bit] = 1.0 - exec_act[turn_bit]

                obs, _rew, done, info = env.step(exec_act)

            if info["cleared"]:
                cleared_count += 1
                clear_times.append(info["time_sec"])
                ep_records.append((ep, info["time_sec"], ep_x, ep_y))

    if not ep_records:
        raise RuntimeError(f"No cleared teacher episodes collected for {map_name}!")

    cutoff = float(np.percentile(clear_times, keep_percentile)) if keep_percentile < 100.0 else float("inf")
    all_x, all_y, all_ep = [], [], []
    kept_times = []
    for ep_id, t_sec, ep_x, ep_y in ep_records:
        if t_sec <= cutoff:
            kept_times.append(t_sec)
            all_x.extend(ep_x)
            all_y.extend(ep_y)
            all_ep.extend([ep_id] * len(ep_x))

    X = np.asarray(all_x, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.float32)
    episode_ids = np.asarray(all_ep, dtype=np.int32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, episode_ids=episode_ids)

    elapsed = time.perf_counter() - t0
    mean_t = float(np.mean(kept_times)) if kept_times else 0.0
    best_t = float(np.min(kept_times)) if kept_times else 0.0
    print(
        f"[collect_data:{route.map_name}:teacher] cleared={cleared_count}/{episodes} | "
        f"kept={len(kept_times)} (<=p{keep_percentile:.0f}: {cutoff:.2f}s) | "
        f"frames={len(X)} | mean_clear={mean_t:.2f}s | best={best_t:.2f}s | "
        f"saved={out_path} in {elapsed:.2f}s"
    )


def collect_human(
    wad: str,
    map_name: str,
    episodes: int,
    skill: int,
    frame_repeat: int,
    seed_start: int,
    out_path: str,
) -> None:
    """Record human keyboard play in ViZDoom SPECTATOR mode."""
    route = get_route(map_name)
    all_x, all_y, all_ep = [], [], []
    with DoomEnv(
        wad=wad,
        map_name=route.map_name,
        skill=skill,
        frame_repeat=frame_repeat,
        window_visible=True,
        spectator=True,
        max_steps=3000,
    ) as env:
        tracker = WaypointTracker(route)
        features = FeatureExtractor(map_center=route.map_center, map_scale=route.map_scale)

        for ep in range(episodes):
            obs = env.reset(seed=seed_start + ep)
            tracker.reset()
            features.reset()
            ep_x, ep_y = [], []
            done = False
            info = {"cleared": False, "time_sec": 0.0}

            print(f"[human:{route.map_name}] Episode {ep + 1}/{episodes} started.")
            while not done:
                gv = obs["game_variables"]
                kills = float(gv[7]) if len(gv) > 7 else 0.0
                wp_xy = tracker.update(float(gv[0]), float(gv[1]), float(gv[2]), kills=kills)
                vec = features.extract(gv, obs["depth_buffer"], wp_xy, obs["steps_since_use"])

                next_obs, act_list, done, info = env.advance_spectator()
                ep_x.append(vec)
                ep_y.append(np.asarray(act_list, dtype=np.float32))
                obs = next_obs

            print(f"[human:{route.map_name}] Episode {ep + 1} finished: cleared={info['cleared']} time={info['time_sec']:.2f}s")
            all_x.extend(ep_x)
            all_y.extend(ep_y)
            all_ep.extend([ep] * len(ep_x))

    X = np.asarray(all_x, dtype=np.float32)
    y = np.asarray(all_y, dtype=np.float32)
    episode_ids = np.asarray(all_ep, dtype=np.int32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, episode_ids=episode_ids)
    print(f"[collect_data:human] saved {len(X)} frames to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Ultimate Doom speedrun dataset.")
    parser.add_argument("--wad", type=str, default=DEFAULT_WAD)
    parser.add_argument("--map", type=str, default="E1M1")
    parser.add_argument("--mode", choices=["teacher", "human"], default="teacher")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--skill", type=int, default=1)
    parser.add_argument("--frame-repeat", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--noise-prob", type=float, default=0.03)
    parser.add_argument("--keep-percentile", type=float, default=80.0)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_path = args.out or f"data/datasets/{args.map.strip().lower()}.npz"
    if args.mode == "teacher":
        collect_teacher(
            wad=args.wad,
            map_name=args.map,
            episodes=args.episodes,
            skill=args.skill,
            frame_repeat=args.frame_repeat,
            seed_start=args.seed_start,
            out_path=out_path,
            noise_prob=args.noise_prob,
            keep_percentile=args.keep_percentile,
        )
    else:
        collect_human(
            wad=args.wad,
            map_name=args.map,
            episodes=args.episodes,
            skill=args.skill,
            frame_repeat=args.frame_repeat,
            seed_start=args.seed_start,
            out_path=out_path,
        )


if __name__ == "__main__":
    main()
