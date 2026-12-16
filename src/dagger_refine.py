"""DAgger refinement loop (optional): run BC policy, label stuck/failed frames with teacher, retrain."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import DEFAULT_WAD, DoomEnv
from features import FeatureExtractor
from routes import SpeedrunTeacher, WaypointTracker, get_route
from train_bc import SpeedrunMLP, train_bc_model


def dagger_refine(
    wad: str = DEFAULT_WAD,
    map_name: str = "E1M1",
    data_path: str = "data/datasets/e1m1.npz",
    model_path: str = "data/models/e1m1.pt",
    episodes: int = 15,
    skill: int = 1,
    frame_repeat: int = 2,
    seed_start: int = 500,
    epochs: int = 35,
    keep_percentile: float = 80.0,
    use_thresh: float | None = None,
    attack_thresh: float | None = None,
) -> None:
    t0 = time.perf_counter()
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
    if use_thresh is not None:
        thresholds[6] = float(use_thresh)
    if attack_thresh is not None and len(thresholds) > 7:
        thresholds[7] = float(attack_thresh)

    existing = np.load(data_path)
    X_old = existing["X"].astype(np.float32)
    y_old = existing["y"].astype(np.float32)
    ep_old = existing["episode_ids"].astype(np.int32)
    data_dim = int(X_old.shape[1])
    next_ep_id = int(ep_old.max()) + 1 if len(ep_old) > 0 else 0

    cleared_eps = []
    cleared = 0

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
            obs = env.reset(seed=seed_start + ep)
            tracker.reset()
            features.reset()
            teacher.reset()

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

                teacher_act = teacher.act(
                    gv,
                    depth_5,
                    tracker.current,
                    tracker.is_final,
                    obs["steps_since_use"],
                    stuck,
                    sr40_side=1,
                    enemy_in_crosshair=enemy_in_crosshair,
                    nearest_enemy_dx=nearest_enemy_dx,
                    nearest_enemy_depth=features.last_nearest_enemy_depth,
                )

                vec_in = vec[: ckpt["input_dim"]]
                with torch.inference_mode():
                    x_in = torch.from_numpy(((vec_in - mean) / std)[None, :])
                    probs = torch.sigmoid(model(x_in)).squeeze(0).numpy()
                bc_act = (probs >= thresholds).astype(np.float32)

                ep_x.append(vec[:data_dim])
                ep_y.append(teacher_act)

                obs, _rew, done, info = env.step(bc_act)

            if info["cleared"]:
                cleared += 1
                cleared_eps.append((float(info["time_sec"]), ep_x, ep_y))

    new_x, new_y, new_ep = [], [], []
    kept = 0
    if cleared_eps:
        cutoff = float(np.percentile([t for t, _, _ in cleared_eps], keep_percentile))
        for t_sec, ep_x, ep_y in cleared_eps:
            if t_sec <= cutoff:
                kept += 1
                new_x.extend(ep_x)
                new_y.extend(ep_y)
                new_ep.extend([next_ep_id] * len(ep_x))
                next_ep_id += 1

    print(
        f"[dagger_refine:{route.map_name}] rollout cleared={cleared}/{episodes} | "
        f"kept={kept} (p{keep_percentile:.0f}) | "
        f"collected {len(new_x)} frames in {time.perf_counter() - t0:.2f}s"
    )

    if new_x:
        X_merged = np.concatenate([X_old, np.asarray(new_x, dtype=np.float32)], axis=0)
        y_merged = np.concatenate([y_old, np.asarray(new_y, dtype=np.float32)], axis=0)
        ep_merged = np.concatenate([ep_old, np.asarray(new_ep, dtype=np.int32)], axis=0)
        np.savez_compressed(data_path, X=X_merged, y=y_merged, episode_ids=ep_merged)
        print(f"[dagger_refine] aggregated dataset size={len(X_merged)} -> retraining BC...")
        train_bc_model(data_path=data_path, out_path=model_path, epochs=epochs)
    else:
        print("[dagger_refine] 0 corrective frames needed; skipping retrain.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DAgger refinement on Ultimate Doom BC model.")
    parser.add_argument("--wad", type=str, default=DEFAULT_WAD)
    parser.add_argument("--map", type=str, default="E1M1")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--skill", type=int, default=1)
    parser.add_argument("--frame-repeat", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--keep-percentile", type=float, default=80.0)
    parser.add_argument("--use-thresh", type=float, default=None)
    parser.add_argument("--attack-thresh", type=float, default=None)
    args = parser.parse_args()

    slug = args.map.strip().lower()
    dagger_refine(
        wad=args.wad,
        map_name=args.map,
        data_path=args.data or f"data/datasets/{slug}.npz",
        model_path=args.model or f"data/models/{slug}.pt",
        episodes=args.episodes,
        skill=args.skill,
        frame_repeat=args.frame_repeat,
        seed_start=args.seed_start,
        epochs=args.epochs,
        keep_percentile=args.keep_percentile,
        use_thresh=args.use_thresh,
        attack_thresh=args.attack_thresh,
    )


if __name__ == "__main__":
    main()
