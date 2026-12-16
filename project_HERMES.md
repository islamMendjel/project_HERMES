<div align="center">

# Project HERMES

![HERMES Demo](preview.gif)

```
 _   _ _____ ____  __  __ _____ ____
| | | | ____|  _ \|  \/  | ____/ ___|
| |_| |  _| | |_) | |\/| |  _| \___ \
|  _  | |___|  _ <| |  | | |___ ___) |
|_| |_|_____|_| \_\_|  |_|_____|____/
```

**CPU-Native Doom (1993) Speedrunning Agent**

*Rule-Based Geometry · Real-Time Pattern Recognition · Behavioral Cloning*

[![Python](https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-DOOM.WAD-red?style=for-the-badge)](https://vizdoom.farama.org)
[![Inference](https://img.shields.io/badge/Inference-0.30--0.53%20ms%2Fstep-brightgreen?style=for-the-badge)]()
[![GPU](https://img.shields.io/badge/GPU-Not%20Required-orange?style=for-the-badge)]()

</div>

---

## What is Project HERMES?

**Project HERMES** is an autonomous speedrunning agent for *The Ultimate Doom* (1993), covering **Episode 1 (`E1M1`–`E1M9`)**. Instead of end-to-end Reinforcement Learning from raw RGB pixels on a GPU, HERMES combines three classical AI paradigms into a single reproducible, **CPU-native** pipeline running on the authentic `DOOM.WAD` through **ViZDoom** and **PyTorch**.

> **Module:** Artificial Intelligence & Pattern Recognition (TP) · **Program:** Master II STIC
> **Authors:** Mendjel Mohammed Islam & Yahya Chehida — *Université 8 Mai 1945 – Guelma*

---

## 🧠 The Three-Stage Pipeline

```
DOOM.WAD Geometry ──▶ Pattern Recognition ──▶ p80/p75 Filtered Runs ──▶ SpeedrunMLP (8 Keys)
 (Rule-Based Teacher)      (20-D State)          (Clean Dataset)          (+ Filtered DAgger)
```

| Stage | Module | What it does |
|---|---|---|
| **1. Rule-Based Expert Teacher** | `src/routes/` | Parses static `DOOM.WAD` geometry (`THINGS`, `LINEDEFS`, `VERTEXES`, `SECTORS`) and executes real speedrun mechanics: **SR40 strafe-running**, `68`-unit door pre-tapping (ahead of Doom's `64`-unit `USERANGE`), pulsed targeted combat, and 2D arena orbiting for the `E1M8` boss fight |
| **2. Real-Time Pattern Recognition** | `src/features.py` | Compresses the depth and semantic label buffers at every step (`frame_repeat = 2`) into a compact **20-dimensional** state vector instead of raw pixels |
| **3. Filtered Behavioral Cloning & DAgger** | `src/train_bc.py` · `src/dagger_refine.py` | Keeps only the fastest `p80`/`p75` cleared demonstrations, trains an 8-button multi-label `SpeedrunMLP`, then applies cleared-rollout `p80` DAgger (strictly discarding death frames) to fix covariate shift |

---

## ✨ Features

### 🏃 Real Speedrun Mechanics

- **SR40 strafe-running** reproduced from the rule-based teacher
- **Door pre-tapping at 68 units**, just ahead of Doom's 64-unit `USERANGE`
- **Pulsed targeted combat** instead of blind firing
- **2D arena orbiting** for the `E1M8` boss fight

### 🔍 Iterative Pattern Recognition (17-D → 20-D)

| Vector | Added Features | Failure Mode Solved |
|---|---|---|
| **17-D · Base Navigation** | Normalized `(x, y)`, `(vx, vy)`, `sin/cos(yaw)`, 5-sector depth (`depth_5[0..4]`), relative waypoint, door/stuck flags & USE cooldown | Core corridor clearance, route tracking & door timing |
| **18-D · Crosshair Target** | `enemy_in_crosshair` (central 38%–62% horizontal band, depth < 0.35) from `labels_buffer` | Replaced blind firing; lifted E1M3 from 25% to 100% during development |
| **19-D · Threat Direction** | `nearest_enemy_dx ∈ [-1.0, +1.0]` (signed horizontal offset to the closest living monster) | Reactive aiming & E1M8 Baron of Hell tracking |
| **20-D · Phase Progress** | `wp_progress = wp_idx / max(N_wp - 1, 1) ∈ [0.0, 1.0]` | Eliminated coordinate-space state aliasing on multi-keycard loops (E1M5–E1M7, E1M9) |

### ⚡ CPU-Native by Design

- No GPU, no raw-pixel CNN, no end-to-end RL
- Sub-millisecond inference: **0.30–0.53 ms/step** across all 9 maps
- Over **100× faster** than Doom's 17.5 Hz (57.1 ms/step) real-time decision rate

---

## 📊 Episode 1 Benchmark Results

Evaluated deterministically across **20 fixed seeds (1000..1019)** on authentic `DOOM.WAD` (`--skill 1`, CPU-only):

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

### 🔑 Key Findings

- **Sub-Millisecond CPU Inference:** 0.30–0.53 ms/step on every map, far below the 57.1 ms/step budget of Doom's real-time loop.
- **Student Surpassing Teacher (E1M9):** Combining 20-D `wp_progress`, a 128×128×64 MLP, and 1-pass p80 DAgger reached **35.0% (7/20)** with a **142.43 s** best time, outperforming its own rule-based teacher (20.0%, 4/20, 143.63 s).
- **Long-Horizon Limit (E1M6–E1M7):** Legacy 19-D 64×64 checkpoints without `wp_progress` or DAgger fall to 10% on 3-minute, ~100-waypoint maps because of compounding error.

---

## 🏗️ Architecture

```
project_HERMES/
├── src/
│   ├── routes/              # Rule-based expert teacher (WAD geometry, SR40, door taps, combat)
│   ├── features.py          # 20-D real-time pattern recognition
│   ├── train_bc.py          # Filtered behavioral cloning (SpeedrunMLP, 8 buttons)
│   ├── dagger_refine.py     # Cleared-rollout p80 DAgger
│   └── eval_speedrun.py     # 20-seed benchmark, live watch mode, MP4 export
├── data/
│   └── models/              # Trained checkpoints
├── docs/
│   ├── Documentation.pdf    # Technical report
│   ├── DOOM.pptx            # Presentation slides
│   └── Presentation-Recap.md# Slide-by-slide study notes & glossary
├── project_HERMES.md        # Living research protocol
├── requirements.txt
└── preview.gif
```

---

## 🔨 Build & Install

### Requirements

- Python 3 with `venv`
- A legally obtained retail **`DOOM.WAD`** (not distributed with this repository)
- CPU only; no GPU needed

> Place your own `DOOM.WAD` in the repository root. It is excluded from Git.

### Setup

```bash
git clone https://github.com/islamMendjel/project_HERMES.git
cd project_HERMES

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Watch a trained AI speedrun live (E1M1)
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 1 --watch

# Run the 20-seed benchmark & export the fastest MP4
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 20 --skill 1
```

Swap `--map E1M1` for any map from `E1M1` to `E1M9`.

---

## 📚 Documentation

| Resource | Link |
|---|---|
| Technical Report | [`docs/Documentation.pdf`](docs/Documentation.pdf) |
| Presentation Slides | [`docs/DOOM.pptx`](docs/DOOM.pptx) |
| Slide-by-Slide Study Notes & Glossary | [`docs/Presentation-Recap.md`](docs/Presentation-Recap.md) |
| Living Research Protocol | [`project_HERMES.md`](project_HERMES.md) |

---

## ⚠️ Disclaimer

Academic project built for the *Artificial Intelligence & Pattern Recognition* module. *DOOM* and `DOOM.WAD` belong to id Software / their respective owners; this repository does not include any game assets.

---

<div align="center">

Built by <div align="center">

# Project HERMES

![HERMES Demo](preview.gif)

```
 _   _ _____ ____  __  __ _____ ____
| | | | ____|  _ \|  \/  | ____/ ___|
| |_| |  _| | |_) | |\/| |  _| \___ \
|  _  | |___|  _ <| |  | | |___ ___) |
|_| |_|_____|_| \_\_|  |_|_____|____/
```

**CPU-Native Doom (1993) Speedrunning Agent**

*Rule-Based Geometry · Real-Time Pattern Recognition · Behavioral Cloning*

[![Python](https://img.shields.io/badge/Language-Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-DOOM.WAD-red?style=for-the-badge)](https://vizdoom.farama.org)
[![Inference](https://img.shields.io/badge/Inference-0.30--0.53%20ms%2Fstep-brightgreen?style=for-the-badge)]()
[![GPU](https://img.shields.io/badge/GPU-Not%20Required-orange?style=for-the-badge)]()

</div>

---

## What is Project HERMES?

**Project HERMES** is an autonomous speedrunning agent for *The Ultimate Doom* (1993), covering **Episode 1 (`E1M1`–`E1M9`)**. Instead of end-to-end Reinforcement Learning from raw RGB pixels on a GPU, HERMES combines three classical AI paradigms into a single reproducible, **CPU-native** pipeline running on the authentic `DOOM.WAD` through **ViZDoom** and **PyTorch**.

> **Module:** Artificial Intelligence & Pattern Recognition (TP) · **Program:** Master II STIC
> **Authors:** Mendjel Mohammed Islam & Yahya Chehida — *Université 8 Mai 1945 – Guelma*

---

## 🧠 The Three-Stage Pipeline

```
DOOM.WAD Geometry ──▶ Pattern Recognition ──▶ p80/p75 Filtered Runs ──▶ SpeedrunMLP (8 Keys)
 (Rule-Based Teacher)      (20-D State)          (Clean Dataset)          (+ Filtered DAgger)
```

| Stage | Module | What it does |
|---|---|---|
| **1. Rule-Based Expert Teacher** | `src/routes/` | Parses static `DOOM.WAD` geometry (`THINGS`, `LINEDEFS`, `VERTEXES`, `SECTORS`) and executes real speedrun mechanics: **SR40 strafe-running**, `68`-unit door pre-tapping (ahead of Doom's `64`-unit `USERANGE`), pulsed targeted combat, and 2D arena orbiting for the `E1M8` boss fight |
| **2. Real-Time Pattern Recognition** | `src/features.py` | Compresses the depth and semantic label buffers at every step (`frame_repeat = 2`) into a compact **20-dimensional** state vector instead of raw pixels |
| **3. Filtered Behavioral Cloning & DAgger** | `src/train_bc.py` · `src/dagger_refine.py` | Keeps only the fastest `p80`/`p75` cleared demonstrations, trains an 8-button multi-label `SpeedrunMLP`, then applies cleared-rollout `p80` DAgger (strictly discarding death frames) to fix covariate shift |

---

## ✨ Features

### 🏃 Real Speedrun Mechanics

- **SR40 strafe-running** reproduced from the rule-based teacher
- **Door pre-tapping at 68 units**, just ahead of Doom's 64-unit `USERANGE`
- **Pulsed targeted combat** instead of blind firing
- **2D arena orbiting** for the `E1M8` boss fight

### 🔍 Iterative Pattern Recognition (17-D → 20-D)

| Vector | Added Features | Failure Mode Solved |
|---|---|---|
| **17-D · Base Navigation** | Normalized `(x, y)`, `(vx, vy)`, `sin/cos(yaw)`, 5-sector depth (`depth_5[0..4]`), relative waypoint, door/stuck flags & USE cooldown | Core corridor clearance, route tracking & door timing |
| **18-D · Crosshair Target** | `enemy_in_crosshair` (central 38%–62% horizontal band, depth < 0.35) from `labels_buffer` | Replaced blind firing; lifted E1M3 from 25% to 100% during development |
| **19-D · Threat Direction** | `nearest_enemy_dx ∈ [-1.0, +1.0]` (signed horizontal offset to the closest living monster) | Reactive aiming & E1M8 Baron of Hell tracking |
| **20-D · Phase Progress** | `wp_progress = wp_idx / max(N_wp - 1, 1) ∈ [0.0, 1.0]` | Eliminated coordinate-space state aliasing on multi-keycard loops (E1M5–E1M7, E1M9) |

### ⚡ CPU-Native by Design

- No GPU, no raw-pixel CNN, no end-to-end RL
- Sub-millisecond inference: **0.30–0.53 ms/step** across all 9 maps
- Over **100× faster** than Doom's 17.5 Hz (57.1 ms/step) real-time decision rate

---

## 📊 Episode 1 Benchmark Results

Evaluated deterministically across **20 fixed seeds (1000..1019)** on authentic `DOOM.WAD` (`--skill 1`, CPU-only):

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

### 🔑 Key Findings

- **Sub-Millisecond CPU Inference:** 0.30–0.53 ms/step on every map, far below the 57.1 ms/step budget of Doom's real-time loop.
- **Student Surpassing Teacher (E1M9):** Combining 20-D `wp_progress`, a 128×128×64 MLP, and 1-pass p80 DAgger reached **35.0% (7/20)** with a **142.43 s** best time, outperforming its own rule-based teacher (20.0%, 4/20, 143.63 s).
- **Long-Horizon Limit (E1M6–E1M7):** Legacy 19-D 64×64 checkpoints without `wp_progress` or DAgger fall to 10% on 3-minute, ~100-waypoint maps because of compounding error.

---

## 🏗️ Architecture

```
project_HERMES/
├── src/
│   ├── routes/              # Rule-based expert teacher (WAD geometry, SR40, door taps, combat)
│   ├── features.py          # 20-D real-time pattern recognition
│   ├── train_bc.py          # Filtered behavioral cloning (SpeedrunMLP, 8 buttons)
│   ├── dagger_refine.py     # Cleared-rollout p80 DAgger
│   └── eval_speedrun.py     # 20-seed benchmark, live watch mode, MP4 export
├── data/
│   └── models/              # Trained checkpoints
├── docs/
│   ├── Documentation.pdf    # Technical report
│   ├── DOOM.pptx            # Presentation slides
│   └── Presentation-Recap.md# Slide-by-slide study notes & glossary
├── project_HERMES.md        # Living research protocol
├── requirements.txt
└── preview.gif
```

---

## 🔨 Build & Install

### Requirements

- Python 3 with `venv`
- A legally obtained retail **`DOOM.WAD`** (not distributed with this repository)
- CPU only; no GPU needed

> Place your own `DOOM.WAD` in the repository root. It is excluded from Git.

### Setup

```bash
git clone https://github.com/islamMendjel/project_HERMES.git
cd project_HERMES

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
# Watch a trained AI speedrun live (E1M1)
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 1 --watch

# Run the 20-seed benchmark & export the fastest MP4
python src/eval_speedrun.py --map E1M1 --wad ./DOOM.WAD --seeds 20 --skill 1
```

Swap `--map E1M1` for any map from `E1M1` to `E1M9`.

---

## 📚 Documentation

| Resource | Link |
|---|---|
| Technical Report | [`docs/Documentation.pdf`](docs/Documentation.pdf) |
| Presentation Slides | [`docs/DOOM.pptx`](docs/DOOM.pptx) |
| Slide-by-Slide Study Notes & Glossary | [`docs/Presentation-Recap.md`](docs/Presentation-Recap.md) |
| Living Research Protocol | [`project_HERMES.md`](project_HERMES.md) |

---

## ⚠️ Disclaimer

Academic project built for the *Artificial Intelligence & Pattern Recognition* module. *DOOM* and `DOOM.WAD` belong to id Software / their respective owners; this repository does not include any game assets.

---

<div align="center">

Built by [Mendjel Mohammed Islam](https://github.com/islamMendjel) & [Chehida Yehya](https://github.com/YehyaCh002)

*CPU-native · Rule-based teacher · Behavioral cloning · Zero GPU*

</div>
