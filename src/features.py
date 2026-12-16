"""20-D speedrun pattern vector extractor from ViZDoom state + depth_buffer + labels."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Optional, Sequence, Tuple

import numpy as np

FEATURE_DIM = 20


def compute_5sector_depth(depth_buffer: np.ndarray) -> np.ndarray:
    """Compute 5 horizontal depth clearances (20th percentile of 35%..65% band)."""
    h, w = depth_buffer.shape
    y0 = int(h * 0.35)
    y1 = int(h * 0.65)
    band = depth_buffer[y0:y1, :]
    sector_w = w // 5
    vals = np.empty(5, dtype=np.float32)
    for i in range(5):
        x0 = i * sector_w
        x1 = (i + 1) * sector_w if i < 4 else w
        vals[i] = np.percentile(band[:, x0:x1], 20) / 255.0
    return vals


def compute_enemy_in_crosshair(
    labels: Optional[Sequence[Any]],
    depth_buffer: Optional[np.ndarray],
    max_depth: float = 0.35,
) -> float:
    """Return 1.0 if a living monster overlaps center band (38%..62%) at depth < max_depth."""
    if not labels or depth_buffer is None:
        return 0.0
    h, w = depth_buffer.shape
    cx0 = w * 0.38
    cx1 = w * 0.62
    for lbl in labels:
        if getattr(lbl, "object_category", "") != "Monster":
            continue
        lx0 = max(0, int(lbl.x))
        ly0 = max(0, int(lbl.y))
        lx1 = min(w, int(lbl.x + lbl.width))
        ly1 = min(h, int(lbl.y + lbl.height))
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        if lx1 > cx0 and lx0 < cx1:
            med_depth = float(np.median(depth_buffer[ly0:ly1, lx0:lx1])) / 255.0
            if med_depth < max_depth:
                return 1.0
    return 0.0


def compute_nearest_enemy_info(
    labels: Optional[Sequence[Any]],
    depth_buffer: Optional[np.ndarray],
    max_depth: float = 0.50,
) -> Tuple[float, float]:
    """Return (signed_dx in [-1, 1], med_depth in [0, 1]) for closest living monster < max_depth."""
    if not labels or depth_buffer is None:
        return 0.0, 1.0
    h, w = depth_buffer.shape
    best_depth = max_depth
    best_dx = 0.0
    found = False
    for lbl in labels:
        if getattr(lbl, "object_category", "") != "Monster":
            continue
        lx0 = max(0, int(lbl.x))
        ly0 = max(0, int(lbl.y))
        lx1 = min(w, int(lbl.x + lbl.width))
        ly1 = min(h, int(lbl.y + lbl.height))
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        med_depth = float(np.median(depth_buffer[ly0:ly1, lx0:lx1])) / 255.0
        if med_depth < best_depth:
            best_depth = med_depth
            cx = 0.5 * (lx0 + lx1)
            best_dx = float(np.clip((cx - 0.5 * w) / (0.5 * w), -1.0, 1.0))
            found = True
    return (best_dx, best_depth) if found else (0.0, 1.0)


class FeatureExtractor:
    """Stateful 19-D pattern vector builder (tracks recent positions for stuck flag)."""

    def __init__(
        self,
        stuck_window: int = 8,
        stuck_thresh: float = 12.0,
        map_center: Tuple[float, float] = (2000.0, -3600.0),
        map_scale: Tuple[float, float] = (1000.0, 1200.0),
    ) -> None:
        self.stuck_window = int(stuck_window)
        self.stuck_thresh = float(stuck_thresh)
        self.cx, self.cy = float(map_center[0]), float(map_center[1])
        self.sx, self.sy = max(float(map_scale[0]), 1.0), max(float(map_scale[1]), 1.0)
        self.pos_history: Deque[Tuple[float, float]] = deque(maxlen=self.stuck_window)
        self.last_nearest_enemy_depth: float = 1.0

    def reset(self) -> None:
        self.pos_history.clear()
        self.last_nearest_enemy_depth = 1.0

    def extract(
        self,
        game_variables: np.ndarray,
        depth_buffer: np.ndarray,
        waypoint_xy: Tuple[float, float],
        steps_since_use: int,
        labels: Optional[Sequence[Any]] = None,
        enemy_depth_max: float = 0.35,
        wp_progress: float = 0.0,
    ) -> np.ndarray:
        """Return 20-D float32 feature vector for the current frame."""
        x, y, _z, angle_deg, vx, vy, _hp = game_variables[:7]

        self.pos_history.append((float(x), float(y)))
        if len(self.pos_history) >= self.stuck_window:
            ox, oy = self.pos_history[0]
            disp = math.hypot(float(x) - ox, float(y) - oy)
            stuck_flag = 1.0 if disp < self.stuck_thresh else 0.0
        else:
            stuck_flag = 0.0

        # 0..1: Normalized player (x, y) centered on the current map's playfield
        x_norm = (float(x) - self.cx) / self.sx
        y_norm = (float(y) - self.cy) / self.sy

        # 2..3: Normalized velocity (vx, vy)
        vx_norm = float(vx) / 20.0
        vy_norm = float(vy) / 20.0

        # 4..5: Heading sin(yaw), cos(yaw)
        yaw = math.radians(float(angle_deg))
        sin_yaw = math.sin(yaw)
        cos_yaw = math.cos(yaw)

        # 6..10: 5-sector horizontal depth clearances
        depth_5 = compute_5sector_depth(depth_buffer)

        # 11..13: Waypoint relative vector in player's local frame + normalized distance
        dx = float(waypoint_xy[0]) - float(x)
        dy = float(waypoint_xy[1]) - float(y)
        dist = math.hypot(dx, dy)
        dx_local = (dx * cos_yaw + dy * sin_yaw) / 500.0
        dy_local = (-dx * sin_yaw + dy * cos_yaw) / 500.0
        dist_norm = min(dist / 500.0, 2.0)

        # 14: door_ahead flag (center sector close + USE not pressed recently)
        door_ahead = 1.0 if (depth_5[2] < 0.16 and steps_since_use >= 16) else 0.0

        # 16: normalized steps_since_use (cooldown readiness for USE)
        use_ready_norm = min(float(steps_since_use) / 20.0, 1.0)

        # 17: enemy_in_crosshair flag
        enemy_in_crosshair = compute_enemy_in_crosshair(labels, depth_buffer, max_depth=enemy_depth_max)

        # 18: nearest_enemy_dx (signed horizontal offset [-1, +1] for closest monster)
        nearest_enemy_dx, nearest_enemy_depth = compute_nearest_enemy_info(
            labels, depth_buffer, max_depth=max(0.50, enemy_depth_max)
        )
        self.last_nearest_enemy_depth = nearest_enemy_depth

        return np.array(
            [
                x_norm,
                y_norm,
                vx_norm,
                vy_norm,
                sin_yaw,
                cos_yaw,
                depth_5[0],
                depth_5[1],
                depth_5[2],
                depth_5[3],
                depth_5[4],
                dx_local,
                dy_local,
                dist_norm,
                door_ahead,
                stuck_flag,
                use_ready_norm,
                enemy_in_crosshair,
                nearest_enemy_dx,
                float(np.clip(wp_progress, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
