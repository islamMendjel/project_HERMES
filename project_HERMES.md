# Project HERMES: Experimental Research Protocol & Living Lab Notebook

## Hybrid Neuro-Symbolic AI for Mastering DOOM (1993) E1M1 on Nightmare! Difficulty

* **Project Name:** Project HERMES *(Named after Hermes, the Greek god of speed, agility, and transitions — reflecting fluid, high-speed tactical mastery of E1M1)*
* **Institution:** Université 8 Mai 1945 - Guelma, Département d'Informatique — Master 2 STIC (Artificial Intelligence Module, 2026)
* **Authors:** Mendjel Mohammed Islam (Group 3) & Chehida Yehya (Group 2)
* **Date:** December 4, 2026
* **Status:** v1.0 — Pre-Execution Protocol & Master Execution Guide

---

## Section 1: Abstract, Problem Statement & Research Objectives

### 1.1 Abstract

This research presents an end-to-end experimental protocol and execution framework for training an autonomous first-person shooter (FPS) agent capable of mastering Level `E1M1` (*Hangar*) of **DOOM (1993)** under **Skill 5 (`Nightmare!`)** conditions—the engine's most punitive operating mode characterized by fast-moving projectiles, aggressive enemy reaction times, and continuous monster respawning.

Conventional Deep Reinforcement Learning (DRL) agents trained from random initializations frequently exhibit sub-optimal behaviors in complex 3D environments, including wall-hugging loops, erratic camera twitching, or overly passive survival strategies. To overcome these limitations under strict consumer CPU hardware constraints, this study introduces the **Project HERMES Hybrid Neuro-Symbolic Architecture**.

The **Project HERMES** pipeline integrates three paradigm layers:

1. **Supervised Visual Behavioral Cloning (BC):** Leveraging a human expert demonstration dataset to pre-train spatial feature representations and smooth control priors.
2. **Curriculum Proximal Policy Optimization (PPO):** Utilizing multi-modal perception inputs (visual frame-stacking coupled with real-time depth maps) to adapt policy execution from *Ultra-Violence* (Skill 4) to *Nightmare!* (Skill 5).
3. **Symbolic Tactical Reflex Layer:** Providing deterministic rule-based overrides for door interaction, weapon management, and stuck-state recovery.

### 1.2 Project Goal ("Beast Mode" Criteria)

The primary objective is to engineer an autonomous agent (**HERMES**) capable of achieving human-expert operational efficiency ("Beast Mode") on `E1M1` *Nightmare!* under CPU-bound execution. Success is defined by three strict criteria:

* **Completion Reliability:** Achieving a consistent clear rate on `E1M1` (*Hangar*) on Skill 5 (*Nightmare!*) from spawn to the exit switch across $50$ locked-seed evaluation trials.
* **Fluid Combat & Navigation Style:** Execution of advanced movement mechanics including authentic SR40 straferunning, dynamic circle-strafing during projectile engagements, rapid sweeping of blind corners without robotic camera jitter, active threat elimination, and trigger discipline.
* **Scientific Rigor & Reproducibility:** Implementation of explicit episode-level train/val/test data splits, quantitative metrics across both supervised and reinforcement learning phases, a controlled multi-agent benchmark, and component ablation analyses.

### 1.3 Scientific Hypotheses

* **Hypothesis H1 (Imitation Warm-Start):** Initializing a PPO policy network with weights derived from Supervised Behavioral Cloning on human expert gameplay significantly reduces sample complexity during RL training and yields lower camera trajectory jitter compared to policies trained from random initialization.
* **Hypothesis H2 (Multi-Modal Spatial Perception):** Concatenating ViZDoom's depth buffer to stacked grayscale frames improves spatial navigation through narrow doorways and reduces wall-collision duration under tight neural architecture parameter constraints.
* **Hypothesis H3 (Neuro-Symbolic Superiority):** Augmenting a deep reinforcement learning policy with a lightweight symbolic tactical reflex layer produces superior `E1M1` *Nightmare!* clear rates, kill-to-damage ratios, and completion times relative to standalone Rule-Based Finite State Machines (FSM) or pure Behavioral Cloning policies.

---

## Section 2: Experimental Hardware & Operating Environment

To ensure complete experimental reproducibility, all training, logging, and evaluation procedures are standardized around the target execution platform detailed in Table 2.1.

### Table 2.1: Experimental System Specification & Runtime Parameters

| Component / Subsystem | Target Specification & Allocation Boundaries |
| :--- | :--- |
| **System Model** | HP ProBook 445 G7 |
| **Processor (CPU)** | AMD Ryzen 5 4500U (6 Cores / 6 Threads, Zen 2, Base $2.3\text{ GHz}$, Boost $4.0\text{ GHz}$) |
| **Graphics Hardware (iGPU)** | AMD Radeon Vega 6 Integrated Graphics (Training constrained to CPU PyTorch) |
| **System Memory (RAM)** | $16\text{ GB}$ DDR4-$3200\text{ MHz}$ (Strict peak training allocation: $< 2.5\text{ GB}$ RAM) |
| **Storage Infrastructure** | $256\text{ GB}$ NVMe SSD (Total workspace + dataset + checkpoint footprint: $< 3.0\text{ GB}$) |
| **Operating System** | Arch Linux (`x86_64`, Linux Kernel `7.3.5-arch1-1`) |
| **Execution Environment** | Hyprland (Wayland), Zsh, Kitty Terminal, Isolated Python `venv` |
| **Thermal & Process Protocol** | Max $4$ PyTorch CPU threads (`torch.set_num_threads(4)`), $4$ parallel `SubprocVecEnv` workers across $6$ cores. Package thermal ceiling $< 75^\circ\text{C}$ via `/etc/tmpfiles.d/ryzen-cool.conf`. Headless rendering (`window_visible=False`). Automatic checkpointing every $25{,}000$ timesteps. |

---

## Section 3: Software & Algorithmic Technology Stack

The project software environment utilizes pinned package revisions to guarantee stability and compatibility across headless rendering, deep learning, and vector environment bindings.

### Table 3.1: Core Software Dependencies

| Software Layer | Package Name | Version | Functional Scope |
| :--- | :--- | :--- | :--- |
| **Runtime Language** | Python | `3.12` / `3.13` | Primary application runtime |
| **Simulation Engine** | `vizdoom` | `1.3.3` | Headless DOOM engine wrapper & spectator interface |
| **Game Asset File** | `doom1.wad` | 1993 Shareware | Canonical `E1M1` environment file ($\approx 4.2\text{ MB}$) |
| **RL API Standard** | `gymnasium` | `1.4.0` | Standardized environment `step`/`reset` interface |
| **RL Framework** | `stable-baselines3` | `2.9.2` | Vectorized PPO implementation with `MultiDiscrete` support |
| **Deep Learning** | `torch` | `2.15.0+cpu` | CPU-optimized tensor computation engine |
| **Data & Vision** | `opencv-python`, `numpy` | Latest Stable | Image transforms, frame-stacking, normalization |
| **Analytics & Logging** | `tensorboard`, `scikit-learn` | Latest Stable | Scalar telemetry, loss curves, confusion matrices |

### 3.1 Environment Provisioning Script

```bash
# 1. Update system packages and install OpenAL for optional audio capture
sudo pacman -Syu --needed openal cmake gcc git

# 2. Initialize Python virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Upgrade core packaging tools
pip install --upgrade pip setuptools wheel

# 4. Install CPU-only PyTorch binary to preserve disk footprint (~2GB savings)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 5. Install ViZDoom, Gymnasium, Stable-Baselines3, and supporting libraries
pip install vizdoom==1.3.3 gymnasium==1.4.0 "stable-baselines3[extra]==2.9.2"
pip install opencv-python numpy scikit-learn matplotlib seaborn "imageio[ffmpeg]" tensorboard
```

---

## Section 4: Formal Problem Formulation & Hybrid Architecture

### 4.1 Environment Configuration

The problem is modeled as a Partially Observable Markov Decision Process (POMDP) operating under the following parameters:

* **Map:** `E1M1` (*Hangar*) loaded from `doom1.wad`.
* **Curriculum Schedule:** Phase A on Skill 4 (*Ultra-Violence*); Phase B on Skill 5 (*Nightmare!*).
* **Control Cadence:** Base engine tick rate of $35\text{ tics/s}$ with frame skip $k = 2$, yielding an effective decision rate of $17.5\text{ decisions/s}$.
* **Engine Modifiers:** Native `ALWAYS_RUN` modifier permanently enabled to support high-velocity movement.
* **Termination Conditions:** Episode ends upon exit switch activation (Victory), player death (Defeat), or reaching a maximum horizon of $T = 4{,}200\text{ tics}$ ($120\text{ s}$ wall-clock time).

### 4.2 Multi-Modal Observation Space

The state observation $O_t$ at decision step $t$ consists of visual, depth, and scalar telemetry streams:

$$O_t = \{ I_{\text{visual}}, \; I_{\text{depth}}, \; \mathbf{v}_{\text{tactical}} \}$$

1. **Visual Tensor ($I_{\text{visual}}$):** Stack of $4$ consecutive grayscale frames of shape $(4, 64, 64)$, normalized to $[0.0, 1.0]$.
2. **Depth Tensor ($I_{\text{depth}}$):** Single real-time ViZDoom depth buffer frame of shape $(1, 64, 64)$, normalized to $[0.0, 1.0]$, concatenated with the visual stack to yield a spatial tensor of shape $(5, 64, 64)$.
3. **Tactical Scalar Vector ($\mathbf{v}_{\text{tactical}} \in \mathbb{R}^7$):**

$$\mathbf{v}_{\text{tactical}} = \left[ \frac{\text{Health}}{100}, \; \frac{\text{Armor}}{100}, \; \frac{\text{Ammo}}{50}, \; \text{attack\_ready}, \; \frac{v_x}{20}, \; \frac{v_y}{20}, \; \frac{\Delta \theta_{\text{turn}}}{14} \right]$$

### 4.3 Compound Action Space

The action space is structured as `MultiDiscrete([3, 3, 5, 3])` to enable simultaneous tactical maneuvering, SR40 straferunning, smooth aiming, and combat/interaction.

#### Table 4.1: MultiDiscrete Action Sub-Axes

| Axis Index | Control Axis | Cardinality | Discrete Choice Mappings |
| :--- | :--- | :--- | :--- |
| **0** | Longitudinal Movement | $3$ | `0`: Idle, `1`: Move Forward, `2`: Move Backward |
| **1** | Lateral Strafing | $3$ | `0`: None, `1`: Strafe Left, `2`: Strafe Right |
| **2** | Granular Yaw Turning | $5$ | `0`: Hard Left ($-14^\circ$), `1`: Smooth Left ($-4^\circ$), `2`: Center ($0^\circ$), `3`: Smooth Right ($+4^\circ$), `4`: Hard Right ($+14^\circ$) |
| **3** | Combat & Interaction | $3$ | `0`: None, `1`: Attack (Fire), `2`: Use (Interact / Open Door) |

### 4.4 Compact Neural Network Architecture

To meet CPU execution constraints, the actor-critic network maintains a compact footprint ($\approx 385{,}000$ parameters):

```text
Visual/Depth Input (5, 64, 64)                Tactical Scalar Vector (7)
          │                                                │
  [Conv2d: 5->32, k=8, s=4]                       [Linear: 7 -> 32]
          │ (ReLU)                                         │ (ReLU)
  [Conv2d: 32->64, k=4, s=2]                      [Linear: 32 -> 32]
          │ (ReLU)                                         │ (ReLU)
  [Conv2d: 64->64, k=3, s=1]                               │
          │ (ReLU)                                         │
    [Flatten: 1024]                                        │
          │                                                │
          └───────────────────────┬────────────────────────┘
                                  │
                           [Concat: 1056]
                                  │
                          [Linear: 256] (ReLU)
                                  │
                  ┌───────────────┴───────────────┐
                  ▼                               ▼
       [Actor Head: MultiDiscrete]      [Critic Head: Scalar Value]
         Outputs [3, 3, 5, 3] Logits            Output Single V(s)
```

### 4.5 Shaped Reward Function Structure

The reward function $R_t$ incentivizes speed, lethality, and forward progression while penalizing passive stalling, damage sustained, wasted ammunition, and camera oscillation.

#### Table 4.2: Reward Function Components

| Event / Signal | Value / Mathematical Formula | Tactical & Behavioral Objective |
| :--- | :--- | :--- |
| **Enemy Eliminated** | $+15.0 \times \Delta\text{KILLCOUNT}$ | Rewards decisive target destruction |
| **Damage Inflicted** | $+0.35 \times \Delta\text{DAMAGECOUNT}$ | Dense feedback for accurate aiming |
| **Wasted Shot** | $-0.50$ if $(\Delta\text{AMMO} < 0 \land \Delta\text{DAMAGECOUNT} = 0)$ | Suppresses firing without an active target |
| **Waypoint Progress** | $+1.50 \times \Delta\text{WAYPOINT\_INDEX}$ | Drives continuous forward progression through `E1M1` |
| **Time Penalty** | $-0.015$ per decision step | Prevents idle waiting under *Nightmare!* monster respawns |
| **Damage Sustained** | $-0.20 \times |\Delta\text{HEALTH}|$ when $\Delta\text{HEALTH} < 0$ | Penalizes taking hits; incentivizes fireball dodging & strafing |
| **Tactical Pickup** | $+3.0$ when armor or medkit collected (if $\text{Health} < 85$) | Incentivizes resource and survival awareness |
| **Camera Oscillation** | $-0.01 \times |\theta_t - \theta_{t-1}|$ | Eliminates robotic camera twitching; enforces smooth aiming |
| **E1M1 Level Exit** | $+120.0$ (Terminal) | Primary mission victory objective |
| **Player Death** | $-30.0$ (Terminal) | Terminal penalty for survival failure |

### 4.6 Rule-Based Baseline & Symbolic Reflex Layer

* **Baseline 1 (Pure Rule-Based Tactical FSM):** Operates on deterministic state transitions (`ADVANCE_WAYPOINT`, `ENGAGE_TARGET`, `DODGE_STRAFE`, `OPEN_DOOR`, `SEEK_HEALTH`) using depth analysis and object/label coordinates.
* **Symbolic Reflex Layer (Project HERMES Neuro-Symbolic Agent):** Wraps the trained deep RL policy with three deterministic overrides:
  1. **Auto-Use Door Reflex:** Triggers `USE` when facing an interactive surface at close depth ($\text{depth} < 45\text{ units}$) with near-zero forward velocity for $3$ consecutive steps.
  2. **Weapon Switching Reflex:** Forces immediate weapon selection upon acquiring high-tier items (e.g., Shotgun).
  3. **Unstuck Recovery Routine:** Initiates a $6$-step lateral strafe maneuver if player coordinates $(x, y)$ remain within a $5$-unit radius for over $15$ consecutive decision cycles.

---

## Section 5: Project Workspace Architecture

```text
project_hermes/
├── assets/
│   └── doom1.wad
├── configs/
│   └── hermes_e1m1_nightmare.yaml
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── doom_e1m1_env.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── rule_fsm_agent.py
│   │   └── hybrid_policy.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── record_human.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_bc.py
│   │   └── train_ppo.py
│   └── evaluation/
│       ├── __init__.py
│       ├── benchmark.py
│       └── record_demo.py
├── data/
│   └── human_demos/
│       ├── manifest.csv
│       └── ep_001.npz
├── checkpoints/
│   ├── bc/
│   ├── ppo_uv/
│   └── ppo_nightmare/
├── logs/
│   ├── tensorboard/
│   └── csv/
├── results/
│   ├── plots/
│   ├── tables/
│   └── videos/
└── PROJECT_HERMES_PROTOCOL.md
```

---

## Section 6: Phased Execution Roadmap

### Phase 0: Environment Provisioning & Headless Benchmark
* **Goal:** Verify software stack compatibility and benchmark headless throughput.
* **Actions:** Execute setup commands from Section 3.1. Run a $10{,}000$-step dummy environment loop across $4$ workers.
* **Budget:** $\approx 30\text{ minutes}$ on Ryzen 5 4500U.
* **Done When:** System achieves $\ge 500\text{ FPS}$ per worker across $4$ parallel instances with CPU package temperatures $\le 68^\circ\text{C}$.

### Phase 1: Custom Gymnasium Environment & Waypoint Calibration
* **Goal:** Implement and test `doom_e1m1_env.py` with multi-modal frame stacking and waypoint tracking.
* **Actions:** Define bounding boxes for `E1M1`'s $6$ progression zones:
  1. Spawn Hallway
  2. Armor Pillar Room
  3. Zig-Zag Computer Room
  4. Central Courtyard Doorway
  5. Pre-Exit Acid Hallway
  6. Exit Switch Chamber
* **Budget:** $2\text{--}3\text{ hours}$.
* **Done When:** Random rollout tests complete $1{,}000$ steps with zero memory leaks or observation/action shape mismatches.

### Phase 2: Rule-Based Tactical FSM Baseline
* **Goal:** Construct and evaluate the deterministic FSM baseline agent.
* **Actions:** Implement `rule_fsm_agent.py`. Tune depth-threshold heuristics for obstacle avoidance and aim alignment. Execute $50$ evaluation runs on Skill 4 and Skill 5.
* **Budget:** $3\text{--}4\text{ hours}$.
* **Done When:** Baseline FSM performance metrics are logged to `results/tables/baseline_fsm.csv`.

### Phase 3: Expert Human Gameplay Dataset Collection
* **Goal:** Collect human expert demonstrations for behavioral pre-training.
* **Actions:** Launch `record_human.py` in ViZDoom spectator mode. Record $25\text{--}30$ successful `E1M1` runs ($\approx 35{,}000\text{--}50{,}000$ frame samples) into `data/human_demos/`. Split dataset **by episode ID** ($80\%$ Train, $10\%$ Val, $10\%$ Test) to prevent frame-level data leakage.
* **Budget:** $1\text{--}2\text{ hours}$.
* **Done When:** `manifest.csv` is populated with verified episode trajectory files.

### Phase 4: Supervised Behavioral Cloning Pre-Training
* **Goal:** Pre-train the compact CNN architecture using human demonstrations.
* **Actions:** Execute `train_bc.py` using multi-head cross-entropy loss with class weighting. Save weights to `checkpoints/bc/hermes_bc_v1.pt`.
* **Budget:** $1\text{--}2\text{ hours}$ ($\approx 15\text{ minutes}$ active CPU training).
* **Done When:** Validation loss stabilizes and per-head action classification accuracy exceeds $75\%$.

### Phase 5: Curriculum Deep RL Fine-Tuning (PPO)
* **Goal:** Fine-tune the policy using curriculum PPO reinforcement learning.
* **Actions:**
  * *Phase 5A (Ultra-Violence):* Load BC weights into Stable-Baselines3 PPO. Train for $150{,}000\text{--}250{,}000$ timesteps on Skill 4.
  * *Phase 5B (Nightmare!):* Transition environment to Skill 5. Train for an additional $200{,}000\text{--}350{,}000$ timesteps. Wrap final policy with the Symbolic Reflex Layer.
* **Budget:** $3\text{--}5\text{ hours}$ total (split into $25$-minute checkpointed blocks).
* **Done When:** Mean evaluation reward stabilizes and clear rate on Skill 5 meets target thresholds.

### Phase 6: Benchmark Evaluation, Ablations & Documentation
* **Goal:** Benchmark all control strategies, execute ablations, and compile final deliverables.
* **Actions:** Execute `benchmark.py` over $50$ locked-seed evaluation trials per configuration. Render side-by-side comparison videos using `record_demo.py`. Complete Section 8 tables.
* **Budget:** $2\text{--}3\text{ hours}$.
* **Done When:** All benchmark tables, ablation matrices, plots, and defense videos are saved in `results/`.

---

## Section 7: Scientific Evaluation & Ablation Protocol

### 7.1 Controlled Evaluation Parameters
* All evaluation trials run across **$50$ locked random seeds** on Skill 5 (*Nightmare!*).
* Training and evaluation seed distributions are strictly isolated.
* Evaluation logging captures frame-level actions, reward breakdowns, and trajectory telemetry.

### 7.2 Quantitative Metrics Suite
* **Supervised Metrics:** Multi-Head Cross-Entropy Loss, Top-1 Accuracy per action head, Macro $F_1$-Score, Confusion Matrices for turning and combat heads.
* **RL Metrics:** `E1M1` Clear Rate ($\%$), Mean Completion Time ($\text{s}$), Mean Kills per Episode, Shot Accuracy ($\text{Hits}/\text{Shots}$), Mean Damage Taken, Remaining Health on Clear, and **Camera Smoothness Index ($\text{CSI}$)**:

$$\text{CSI} = \frac{1}{T} \sum_{t=1}^{T} |\theta_t - \theta_{t-1}|$$

### Table 7.3: Planned Ablation Matrix

| Config ID | Architecture Description | Supervised Warm-Start | Visual Inputs | Symbolic Reflexes | Primary Evaluation Focus |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M0** | Rule-Based FSM Baseline | N/A | Depth / Labels | Full FSM | Deterministic heuristic baseline |
| **M1** | Standalone Behavioral Cloning | Yes | Visual + Depth | None | Pure imitation baseline |
| **M2** | PPO from Scratch (No BC) | No | Visual + Depth | None | Evaluates convergence gain from BC (**H1**) |
| **M3** | BC + PPO (Grayscale Only) | Yes | Grayscale Only | None | Evaluates depth channel impact (**H2**) |
| **M4** | BC + PPO (No Symbolic Layer) | Yes | Visual + Depth | None | Evaluates raw RL policy quality |
| **M5** | **Project HERMES (Full Hybrid)** | **Yes** | **Visual + Depth** | **Active** | **Evaluates full neuro-symbolic system (H3)** |

---

## Section 8: Living Experiment Lab Notebook

Update the tracking tables below directly as each phase is executed.

### Table 8.1: Phase 0 Hardware & Environment Verification Log

| Parameter / Variable | Measured Operational Value | Target Constraints | Pass / Fail |
| :--- | :--- | :--- | :--- |
| **Python Version** | `____` | `3.11+` | `[ ]` |
| **ViZDoom Version** | `____` | `1.3.3` | `[ ]` |
| **PyTorch Architecture** | `____` | CPU-only | `[ ]` |
| **4-Worker Headless FPS** | `____ FPS` | $\ge 500\text{ FPS}$ | `[ ]` |
| **Idle System Temp** | `____ °C` | $\le 45^\circ\text{C}$ | `[ ]` |
| **Peak Load Temp (10 min)** | `____ °C` | $\le 75^\circ\text{C}$ | `[ ]` |
| **Peak RAM Footprint** | `____ MB` | $\le 2{,}500\text{ MB}$ | `[ ]` |

### Table 8.2: Human Demonstration Dataset Log

| Episode ID | Skill Level | Clear? (Y/N) | Clear Time (s) | Kills | Frame Count | Dataset Partition | Notes / Observations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ep_001` | `____` | `____` | `____` | `____` | `____` | `____` | `____` |
| `ep_002` | `____` | `____` | `____` | `____` | `____` | `____` | `____` |
| `ep_003` | `____` | `____` | `____` | `____` | `____` | `____` | `____` |
| `ep_004` | `____` | `____` | `____` | `____` | `____` | `____` | `____` |
| `ep_005` | `____` | `____` | `____` | `____` | `____` | `____` | `____` |

### Table 8.3: Model Training Run Logbook

| Run ID | Execution Phase | Hyperparameter Tweaks | Total Steps / Epochs | Wall Clock Time | Peak CPU Temp | Peak RAM | Best Metric (Val Loss / Reward) | Saved Checkpoint File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `HERMES-BC-01` | BC Pre-Train | `lr=1e-3, batch=64` | 50 Epochs | `____` | `____ °C` | `____ MB` | `____` | `hermes_bc_v1.pt` |
| `HERMES-PPO-01` | PPO Skill 4 | `lr=1e-4, n_steps=2048` | 200k Steps | `____` | `____ °C` | `____ MB` | `____` | `hermes_ppo_uv.zip` |
| `HERMES-PPO-02` | PPO Skill 5 | `lr=5e-5, ent_coef=0.01` | 300k Steps | `____` | `____ °C` | `____ MB` | `____` | `hermes_ppo_nm.zip` |

### Table 8.4: Final 50-Episode Nightmare! Benchmark Comparison Table

| Agent Configuration | E1M1 Clear Rate (%) | Mean Clear Time (s) | Mean Kills / Ep | Shot Accuracy (%) | Mean Damage Taken | Camera Smoothness (CSI) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M0: Rule-Based FSM** | `____ %` | `____ s` | `____` | `____ %` | `____` | `____` |
| **M1: Pure Behavioral Cloning** | `____ %` | `____ s` | `____` | `____ %` | `____` | `____` |
| **M2: PPO from Scratch** | `____ %` | `____ s` | `____` | `____ %` | `____` | `____` |
| **M3: BC + PPO (Grayscale Only)** | `____ %` | `____ s` | `____` | `____ %` | `____` | `____` |
| **M4: BC + PPO (No Reflexes)** | `____ %` | `____ s` | `____` | `____ %` | `____` | `____` |
| **M5: Project HERMES (Full Hybrid)** | **`____ %`** | **`____ s`** | **`____`** | **`____ %`** | **`____`** | **`____`** |

### Table 8.5: Engineering Decisions, Bugs & Lessons Learned Log

| Entry Date | System Component | Issue / Anomaly Observed | Root Cause Analysis | Corrective Action Applied | Operational Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `____` | `____` | `____` | `____` | `____` | `____` |
| `____` | `____` | `____` | `____` | `____` | `____` |
| `____` | `____` | `____` | `____` | `____` | `____` |
| `____` | `____` | `____` | `____` | `____` | `____` |