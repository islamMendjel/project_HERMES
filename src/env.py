"""Headless-friendly ViZDoom multi-level wrapper for The Ultimate Doom (DOOM.WAD)."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import vizdoom as vzd

BUTTON_NAMES = [
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "USE",
    "ATTACK",
]

VIZDOOM_BUTTONS = [
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
    vzd.Button.USE,
    vzd.Button.ATTACK,
]

GAME_VARS = [
    vzd.GameVariable.POSITION_X,
    vzd.GameVariable.POSITION_Y,
    vzd.GameVariable.POSITION_Z,
    vzd.GameVariable.ANGLE,
    vzd.GameVariable.VELOCITY_X,
    vzd.GameVariable.VELOCITY_Y,
    vzd.GameVariable.HEALTH,
    vzd.GameVariable.KILLCOUNT,
]

DOOM_TICS_PER_SEC = 35.0
DEFAULT_WAD = "/home/senku/senku/2M-STIC/Farou/TP/Doom-Speedrun/DOOM.WAD"


class DoomEnv:
    """Thin, fast ViZDoom wrapper for Ultimate Doom speedrunning (E1M1..E4M9)."""

    def __init__(
        self,
        wad: str = DEFAULT_WAD,
        map_name: str = "E1M1",
        skill: int = 1,
        frame_repeat: int = 2,
        seed: Optional[int] = None,
        window_visible: bool = False,
        record_frames: bool = False,
        max_steps: int = 1500,
        spectator: bool = False,
    ) -> None:
        self.wad = str(wad)
        self.map_name = str(map_name).upper()
        self.skill = int(skill)
        self.frame_repeat = int(frame_repeat)
        self.record_frames = bool(record_frames)
        self.max_steps = int(max_steps)
        self.spectator = bool(spectator)

        self.game = vzd.DoomGame()
        cfg_path = os.path.join(vzd.scenarios_path, "freedoom1.cfg")
        self.game.load_config(cfg_path)
        self.game.set_doom_game_path(self.wad)
        self.game.set_doom_map(self.map_name)
        self.game.set_doom_skill(self.skill)
        self.game.set_window_visible(window_visible)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_depth_buffer_enabled(True)
        self.game.set_labels_buffer_enabled(True)
        # Keep render_hud identical between headless collection and MP4 recording
        # so depth_buffer clearances never shift at eval time.
        self.game.set_render_hud(window_visible)
        self.game.set_automap_buffer_enabled(False)
        self.game.set_audio_buffer_enabled(False)

        if self.spectator:
            self.game.set_mode(vzd.Mode.SPECTATOR)
        else:
            self.game.set_mode(vzd.Mode.PLAYER)

        self.game.clear_available_buttons()
        for btn in VIZDOOM_BUTTONS:
            self.game.add_available_button(btn)

        self.game.clear_available_game_variables()
        for var in GAME_VARS:
            self.game.add_available_game_variable(var)

        if seed is not None:
            self.game.set_seed(int(seed))

        self.game.init()

        self.step_count = 0
        self.last_tic = 0
        self.steps_since_use = 100

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """Start a new episode and return the initial observation dict."""
        if seed is not None:
            self.game.set_seed(int(seed))
        self.game.new_episode()
        self.step_count = 0
        self.last_tic = self.game.get_episode_time()
        self.steps_since_use = 100
        return self._get_obs()

    def _get_obs(self) -> Dict[str, Any]:
        state = self.game.get_state()
        if state is None:
            return {
                "game_variables": np.zeros(len(GAME_VARS), dtype=np.float32),
                "depth_buffer": np.zeros((240, 320), dtype=np.uint8),
                "screen_buffer": None,
                "labels": [],
                "steps_since_use": self.steps_since_use,
            }
        return {
            "game_variables": np.asarray(state.game_variables, dtype=np.float32),
            "depth_buffer": state.depth_buffer,
            "screen_buffer": state.screen_buffer if self.record_frames else None,
            "labels": list(state.labels) if state.labels is not None else [],
            "steps_since_use": self.steps_since_use,
        }

    def step(
        self, action: np.ndarray | list[int] | list[float]
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute an 8-button binary action vector for `frame_repeat` tics."""
        act_list = [int(bool(a)) for a in action]
        pre_tic = self.game.get_episode_time()

        if act_list[6]:
            self.steps_since_use = 0
        else:
            self.steps_since_use += 1

        reward = float(self.game.make_action(act_list, self.frame_repeat))
        self.step_count += 1

        finished = self.game.is_episode_finished()
        dead = self.game.is_player_dead()
        total_reward = float(self.game.get_total_reward())

        cur_tic = self.game.get_episode_time()
        if finished and not dead and cur_tic == 0:
            self.last_tic = pre_tic + self.frame_repeat
        else:
            self.last_tic = cur_tic

        cleared = bool(finished and not dead and total_reward > 0.0)
        done = bool(finished or self.step_count >= self.max_steps)

        obs = self._get_obs() if not finished else {
            "game_variables": np.zeros(len(GAME_VARS), dtype=np.float32),
            "depth_buffer": np.zeros((240, 320), dtype=np.uint8),
            "screen_buffer": None,
            "labels": [],
            "steps_since_use": self.steps_since_use,
        }
        info = {
            "cleared": cleared,
            "dead": dead,
            "tics": self.last_tic,
            "time_sec": self.last_tic / DOOM_TICS_PER_SEC,
            "steps": self.step_count,
            "total_reward": total_reward,
        }
        return obs, reward, done, info

    def advance_spectator(self) -> Tuple[Dict[str, Any], list[int], bool, Dict[str, Any]]:
        """Advance one step in SPECTATOR mode and return obs + human action."""
        pre_tic = self.game.get_episode_time()
        self.game.advance_action(self.frame_repeat)
        raw_act = self.game.get_last_action()
        act_list = [int(bool(x)) for x in raw_act]
        if act_list[6]:
            self.steps_since_use = 0
        else:
            self.steps_since_use += 1
        self.step_count += 1

        finished = self.game.is_episode_finished()
        dead = self.game.is_player_dead()
        total_reward = float(self.game.get_total_reward())
        cur_tic = self.game.get_episode_time()
        self.last_tic = (pre_tic + self.frame_repeat) if (finished and not dead and cur_tic == 0) else cur_tic
        cleared = bool(finished and not dead and total_reward > 0.0)
        done = bool(finished or self.step_count >= self.max_steps)
        obs = self._get_obs() if not finished else {
            "game_variables": np.zeros(len(GAME_VARS), dtype=np.float32),
            "depth_buffer": np.zeros((240, 320), dtype=np.uint8),
            "screen_buffer": None,
            "labels": [],
            "steps_since_use": self.steps_since_use,
        }
        info = {
            "cleared": cleared,
            "dead": dead,
            "tics": self.last_tic,
            "time_sec": self.last_tic / DOOM_TICS_PER_SEC,
            "steps": self.step_count,
            "total_reward": total_reward,
        }
        return obs, act_list, done, info

    def close(self) -> None:
        self.game.close()

    def __enter__(self) -> "DoomEnv":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# Backwards-compatible alias
DoomE1M1Env = DoomEnv
