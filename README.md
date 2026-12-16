# Project HERMES — CPU-Native Doom (1993) Speedrunning Agent

**Autonomous Speedrunning in *The Ultimate Doom* (1993) via Rule-Based Geometry, Real-Time Pattern Recognition & Behavioral Cloning (Episode 1: `E1M1–E1M9`)**

> **Module:** Artificial Intelligence & Pattern Recognition (TP) · **Program:** Master II STIC
> **Authors:** Mendjel Mohammed Islam & Yahya Chehida — *Université 8 Mai 1945 – Guelma*

---

## Overview

Rather than relying on GPU-intensive end-to-end Reinforcement Learning from raw RGB pixels, **Project HERMES** combines three classical AI paradigms into a single reproducible, CPU-native pipeline running on authentic `DOOM.WAD` via **ViZDoom** and **PyTorch**:

1. **Rule-Based Expert Teacher (`src/routes/`):** Parses static `DOOM.WAD` geometry (`THINGS`, `LINEDEFS`, `VERTEXES`, `SECTORS`) and executes real speedrun mechanics — **SR40 strafe-running**, `68`-unit door pre-tapping (ahead of Doom's `64`-unit `USERANGE`), pulsed targeted combat, and 2D arena orbiting on the `E1M8` boss fight.
2. **Real-Time Pattern Recognition (`src/features.py`):** Compresses depth and semantic label buffers at every step (`frame_repeat = 2`) into a compact **20-dimensional** state vector instead of raw pixels.
3. **Filtered Behavioral Cloning & DAgger (`src/train_bc.py`, `src/dagger_refine.py`):** Retains only the fastest `p80`/`p75` cleared demonstrations, trains an 8-button multi-label `SpeedrunMLP`, and applies cleared-rollout `p80` DAgger (strictly discarding death frames) to fix covariate shift.

```text
DOOM.WAD Geometry ──▶ Pattern Recognition ──▶ p80/p75 Filtered Runs ──▶ SpeedrunMLP (8 Keys)
 (Rule-Based Teacher)      (20-D State)          (Clean Dataset)          (+ Filtered DAgger)
```

---

## Iterative Pattern Recognition (17-D → 20-D)

| Vector | Added Features | Failure Mode Solved |
|---|---|---|
| **17-D · Base Navigation** | Normalized `(x, y)`, `(vx, vy)`, `sin/cos(yaw)`, 5-sector depth (`depth_5[0..4]`), relative waypoint, door/stuck flags & USE cooldown | Core corridor clearance, route tracking & door timing |
| **18-D · Crosshair Target** | `enemy_in_crosshair` (central 38%–62% horizontal band, depth < 0.35) from `labels_buffer` | Replaced blind firing; lifted E1M3 from 25% to 100% during development |
| **19-D · Threat Direction** | `nearest_enemy_dx ∈ [-1.0, +1.0]` (signed horizontal offset to closest living monster) | Reactive aiming & E1M8 Baron of Hell tracking |
| **20-D · Phase Progress** | `wp_progress = wp_idx / max(N_wp - 1, 1) ∈ [0.0, 1.0]` | Eliminated coordinate-space state aliasing on multi-keycard loops (E1M5–E1M7, E1M9) |

---

## Episode 1 Benchmark Results (E1M1–E1M9)

Evaluated deterministically across 20 fixed seeds (1000..1019) on authentic `DOOM.WAD` (`--skill 1`, CPU-only):

| Map | Architecture / Mode | Clear Rate | Mean Time | Best Time | SR40 Usage | CPU Latency |
|---|---|---|---|---|---|---|
| E1M1 | 20-D 128×128×64 (Pacifist) | 100.0% (20/20) | 21.77 s | 19.69 s | 51.6% | 0.48 ms/step |
| E1M2 | 20-D 128×128×64 (Pacifist) | 70.0% (14/20) | 54.29 s | 51.11 s | 38.0% | 0.53 ms/step |
| E1M3 | 20-D 128×128×64 (Combat) | 80.0% (16/20) | 86.15 s | 80.37 s | 44.5% | 0.53 ms/step |
| E1M4 | 19-D 64×64 (Combat + DAgger) | 80.0% (16/20) | 60.14 s | 56.43 s | 24.0% | 0.30 ms/step |
| E1M5 | 19-D 64×64 (Combat + DAgger) | 70.0% (14/20) | 112.32 s | 105.69 s | 24.9% | 0.31 ms/step |
| E1M6 | 19-D 64×64 (Combat) | 10.0% (2/20) | 198.40 s | 198.31 s | 25.5% | 0.32 ms/step |
| E1M7 | 19-D 64×64 (Combat) | 10.0% (2/20) | 195.17 s | 188.66 s | 19.2% | 0.30 ms/step |
| E1M8 | 19-D 64×64 (Boss Combat) | 30.0% (6/20) | 149.42 s | 137.23 s | 42.1% | 0.31 ms/step |
| E1M9 | 20-D 128×128×64 (Combat + DAgger) | 35.0% (7/20) | 151.59 s | 142.43 s | 27.0% | 0.51 ms/step |

### Key Findings

- **Sub-Millisecond CPU Inference:** 0.30–0.53 ms/step across all 9 maps — over 100× faster than Doom's 17.5 Hz (57.1 ms/step) real-time decision rate.
- **Student Surpassing Teacher (E1M9):** Combining 20-D `wp_progress`, 128×128×64 MLP, and 1-pass p80 DAgger achieved 35.0% (7/20) and a 142.43 s best time — outperforming its own rule-based teacher (20.0%, 4/20, 143.63 s).
- **Long-Horizon Limit (E1M6–E1M7):** Legacy 19-D 64×64 checkpoints without `wp_progress` or DAgger drop to 10% on 3-minute, ~100-waypoint maps due to compounding error.

---

## Quickstart

**Prerequisite:** Place your own legally obtained retail `DOOM.WAD` in the repository root (excluded from Git).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Watch a trained AI speedrun live (E1M1)
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 1 --watch

# Run the 20-seed benchmark & export fastest MP4
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 20 --skill 1
```

---

## Documentation

- [Technical Report](docs/Documentation.pdf)
- [Presentation Slides](docs/DOOM.pptx)
- [Slide-by-Slide Study Notes & Glossary](docs/Presentation-Recap.md)
- [Living Research Protocol](project_HERMES.md)
