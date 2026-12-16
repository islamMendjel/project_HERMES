"""Shared waypoint, route spec, tracker, and SR40 teacher for Ultimate Doom."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    radius: float = 44.0
    sr40_ok: bool = True
    near_door_or_exit: bool = False
    wait_z_above: float | None = None
    wait_z_below: float | None = None
    no_attack: bool = False


@dataclass(frozen=True)
class RouteSpec:
    map_name: str
    waypoints: List[Waypoint]
    door_and_exit_coords: List[Tuple[float, float]]
    map_center: Tuple[float, float]
    map_scale: Tuple[float, float]
    pacifist: bool = True
    max_steps: int = 1500
    use_reactive_aim: bool = True
    aim_depth: float = 0.18
    boss_loop: Tuple[int, int, int] | None = None  # (start_idx, end_idx, required_kills)


class WaypointTracker:
    """Tracks progress along a map's speedrun waypoint list."""

    def __init__(self, route: RouteSpec) -> None:
        self.route = route
        self.waypoints = route.waypoints
        self.idx = 0
        self._arena_entry_kills: float | None = None

    def reset(self) -> None:
        self.idx = 0
        self._arena_entry_kills = None

    def update(self, x: float, y: float, z: float = 0.0, kills: float = 0.0) -> Tuple[float, float]:
        """Advance waypoint if within radius (and optional Z-height / boss-loop condition)."""
        bl = self.route.boss_loop
        if bl is not None:
            s_idx, e_idx, req_kills = bl
            if self.idx >= s_idx and self._arena_entry_kills is None:
                self._arena_entry_kills = float(kills)
            if (
                s_idx <= self.idx <= e_idx
                and self._arena_entry_kills is not None
                and (kills - self._arena_entry_kills) >= req_kills
            ):
                self.idx = e_idx + 1

        while self.idx < len(self.waypoints) - 1:
            wp = self.waypoints[self.idx]
            if wp.wait_z_above is not None and z < wp.wait_z_above:
                break
            if wp.wait_z_below is not None and z > wp.wait_z_below:
                break
            if math.hypot(wp.x - x, wp.y - y) < wp.radius:
                if (
                    bl is not None
                    and self.idx == bl[1]
                    and self._arena_entry_kills is not None
                    and (kills - self._arena_entry_kills) < bl[2]
                ):
                    self.idx = bl[0]
                    break
                self.idx += 1
            else:
                break
        cur = self.waypoints[self.idx]
        return (cur.x, cur.y)

    @property
    def current(self) -> Waypoint:
        return self.waypoints[self.idx]

    @property
    def is_final(self) -> bool:
        return self.idx == len(self.waypoints) - 1


def _wrap_angle_deg(diff: float) -> float:
    return (diff + 180.0) % 360.0 - 180.0


class SpeedrunTeacher:
    """Rule-based SR40 speedrun teacher for any RouteSpec (8-button action space)."""

    def __init__(self, route: RouteSpec, use_sr40: bool = True, use_cooldown: int = 16) -> None:
        self.route = route
        self.use_sr40 = use_sr40
        self.use_cooldown = int(use_cooldown)
        self._attack_tick = 0
        self._prev_health: Optional[float] = None
        self._recent_hit_steps = 0
        self._boss_strafe_side = 1
        self._barrel_clear_steps = 0

    def reset(self) -> None:
        self._attack_tick = 0
        self._prev_health = None
        self._recent_hit_steps = 0
        self._boss_strafe_side = 1
        self._barrel_clear_steps = 0

    def act(
        self,
        game_variables: np.ndarray,
        depth_5: np.ndarray,
        waypoint: Waypoint,
        is_final: bool,
        steps_since_use: int,
        stuck: bool,
        sr40_side: int = 1,
        enemy_in_crosshair: bool = False,
        nearest_enemy_dx: float = 0.0,
        nearest_enemy_depth: float = 1.0,
    ) -> np.ndarray:
        """Compute 8-button binary action [FWD, BACK, LEFT, RIGHT, TURN_L, TURN_R, USE, ATTACK]."""
        x, y, z, ang_deg = map(float, game_variables[:4])
        health = float(game_variables[6]) if len(game_variables) > 6 else 100.0
        if self._prev_health is not None and health < self._prev_health:
            self._recent_hit_steps = 8
        else:
            self._recent_hit_steps = max(0, self._recent_hit_steps - 1)
        self._prev_health = health
        dx = waypoint.x - x
        dy = waypoint.y - y
        dist = math.hypot(dx, dy)
        target_ang = math.degrees(math.atan2(dy, dx)) % 360.0

        action = np.zeros(8, dtype=np.float32)

        # Wait on a lift if current waypoint requires Z-height transition
        waiting_lift = (
            (waypoint.wait_z_above is not None and z < waypoint.wait_z_above)
            or (waypoint.wait_z_below is not None and z > waypoint.wait_z_below)
        )
        if self.route.door_and_exit_coords:
            nearest_door = min(
                self.route.door_and_exit_coords,
                key=lambda pt: math.hypot(pt[0] - x, pt[1] - y),
            )
            dist_to_door = math.hypot(nearest_door[0] - x, nearest_door[1] - y)
            door_ang = math.degrees(math.atan2(nearest_door[1] - y, nearest_door[0] - x)) % 360.0
            door_diff = abs(_wrap_angle_deg(door_ang - ang_deg))
        else:
            dist_to_door = 9999.0
            door_diff = 180.0

        sr40_cutoff = 64.0 if self.route.map_name in ("E1M1", "E1M2", "E1M3") else 96.0
        sr40_active = (
            self.use_sr40
            and waypoint.sr40_ok
            and not waiting_lift
            and dist > sr40_cutoff
            and dist_to_door > sr40_cutoff
            and not stuck
        )
        desired_ang = (target_ang - sr40_side * 36.0) % 360.0 if sr40_active else target_ang
        diff = _wrap_angle_deg(desired_ang - ang_deg)

        in_boss_loop = self.route.boss_loop is not None and waypoint.radius >= 60.0
        boss_enemy_visible = in_boss_loop and nearest_enemy_depth < 0.75

        if in_boss_loop:
            if boss_enemy_visible:
                # Override waypoint yaw with nearest_enemy_dx
                if nearest_enemy_dx < -0.06:
                    action[4] = 1.0  # TURN_LEFT
                elif nearest_enemy_dx > 0.06:
                    action[5] = 1.0  # TURN_RIGHT
            else:
                # Active Baron search: turn left while strafing to reacquire Barons
                action[4] = 1.0

            # True 2D local-frame orbit toward current boss_loop corner waypoint
            tx = waypoint.x - x
            ty = waypoint.y - y
            ang_rad = math.radians(ang_deg)
            cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)
            dx_local = tx * cos_a + ty * sin_a
            dy_local = -tx * sin_a + ty * cos_a
            if dx_local > 20.0:
                action[0] = 1.0
            elif dx_local < -20.0:
                action[1] = 1.0
            if dy_local > 20.0:
                action[2] = 1.0
            elif dy_local < -20.0:
                action[3] = 1.0
        else:
            dx_max = 0.95 if (self.route.aim_depth > 0.25 and waypoint.radius >= 60.0) else 0.50
            reactive_aim = (
                not self.route.pacifist
                and self.route.use_reactive_aim
                and not waypoint.no_attack
                and not waypoint.near_door_or_exit
                and not enemy_in_crosshair
                and 0.08 < abs(nearest_enemy_dx) < dx_max
                and (
                    nearest_enemy_depth < self.route.aim_depth
                    or (self._recent_hit_steps > 0 and nearest_enemy_depth < max(0.28, self.route.aim_depth))
                )
            )
            if reactive_aim:
                if nearest_enemy_dx < -0.08:
                    action[4] = 1.0  # TURN_LEFT
                elif nearest_enemy_dx > 0.08:
                    action[5] = 1.0  # TURN_RIGHT
            else:
                if diff > 7.0:
                    action[4] = 1.0  # TURN_LEFT
                elif diff < -7.0:
                    action[5] = 1.0  # TURN_RIGHT

            direct_diff = _wrap_angle_deg(target_ang - ang_deg)
            if not (waiting_lift and dist < 32.0):
                if abs(direct_diff) < 60.0:
                    action[0] = 1.0  # MOVE_FORWARD

            if sr40_active and abs(diff) < 35.0:
                action[2 if sr40_side > 0 else 3] = 1.0
            elif abs(direct_diff) > 14.0 and abs(direct_diff) < 60.0 and not waiting_lift:
                action[2 if direct_diff > 0 else 3] = 1.0

        # Unstuck recovery if pinned against a corner/monster (skip in boss_loop to avoid cancelling strafe/turn)
        if stuck and not waiting_lift and not in_boss_loop:
            if depth_5[2] < 0.04:
                action[0] = 0.0
                action[1] = 1.0
            if depth_5[0] + depth_5[1] > depth_5[3] + depth_5[4]:
                action[2] = 1.0
                action[4] = 1.0
            else:
                action[3] = 1.0
                action[5] = 1.0

        direct_diff = _wrap_angle_deg(target_ang - ang_deg)
        # Early USE on approach: <52 units from door/switch midpoint, facing the door/switch
        if self.route.map_name in ("E1M1", "E1M2", "E1M3"):
            use_range = 68.0
        elif self.route.map_name == "E1M9":
            use_range = 62.0
        else:
            use_range = 52.0
        if (
            (
                (dist_to_door < use_range and door_diff < 38.0)
                or (is_final and dist < 64.0 and abs(direct_diff) < 35.0)
            )
            and steps_since_use >= self.use_cooldown
        ):
            action[6] = 1.0

        # Safe barrel-room detonation disabled when _barrel_clear_steps == -1; skip pause to outrun Pinkies
        if False and (
            self.route.boss_loop is not None
            and waypoint.no_attack
            and 15.0 < x < 65.0
            and self._barrel_clear_steps < 10
        ):
            self._barrel_clear_steps += 1
            action[:] = 0.0
            barrel_ang = math.degrees(math.atan2(-192.0 - y, 176.0 - x))
            bdiff = _wrap_angle_deg(barrel_ang - ang_deg)
            if bdiff > 2.0:
                action[4] = 1.0
            elif bdiff < -2.0:
                action[5] = 1.0
            if self._barrel_clear_steps % 3 == 1:
                action[7] = 1.0
            return action

        # Pacifist maps keep ATTACK=0; boss_loop restricts ATTACK to close/mid range (< 0.36, |dx| < 0.14)
        boss_fire = in_boss_loop and nearest_enemy_depth < 0.36 and abs(nearest_enemy_dx) < 0.14
        if not self.route.pacifist and not waypoint.no_attack and (boss_fire or (not in_boss_loop and enemy_in_crosshair)):
            mod = 2 if in_boss_loop else 3
            if self._attack_tick == 0:
                action[7] = 1.0
            self._attack_tick = (self._attack_tick + 1) % mod
        else:
            self._attack_tick = 0

        return action
