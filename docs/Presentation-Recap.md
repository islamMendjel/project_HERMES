# Project Doom 1993 — 1..10 Slides [3D First-Person Shooter]

## I. Overview (Slide 1)

* **Hybrid AI system** that combines:

  1. Rule-based AI

  2. Pattern recognition

  3. Supervised neural learning

* Doom has **4 episodes**, each episode has **9 maps**:

  1. `E1M1 .... E1M9`  }

  2. `E2M1 .... E2M9`  }  All **36 maps**

  3. `E3M1 .... E3M9`  }

  4. `E4M1 .... E4M9`  }

* We focus **only on Episode 1 (`E1`)** and all its **9 maps** (`E1M1–E1M9`).

* **Goal:** Autonomous speedrunning of the entire 1st episode.

## II. Plan (Slide 2)

1. Core idea & Hybrid AI pipeline

2. Rule-based Expert Teacher

3. Iterative Pattern Recognition (`17-D -> 20-D`)

4. Dataset Filtering & Neural Training (BC)

5. Fixing errors with filtered **DAgger** (Dataset Aggregation)

6. Episode 1 results, analysis & next steps

**Flow:**
`Generating expert data` -> `Extracting patterns` -> `Training & refining neural network` -> `Proving it with 20-seed benchmarks`

## III. Core Idea & Hybrid AI Pipeline (Slide 3)

**4-Step Pipeline:**
`(1) Rule-based Teacher` -> `(2) Pattern Recognition (20-D state)` -> `(3) p80/p75 Filtered Runs` -> `(4) 8-Key Policy (+ DAgger)`

* **The Problem:** Standard RL from raw RGB screen pixels requires:

  1. Heavy GPU compute

  2. Millions of frames

  3. Slow trial-and-error learning

* **The Hybrid Solution** (combining 3 AI paradigms):

  1. **Rule-based expert** -> generates fast, accurate demonstrations.

  2. **Real-time pattern recognition** -> compresses raw game buffers into a clean `20-D` state vector.

  3. **Supervised Behavioral Cloning** (refined with DAgger) -> distills demonstrations into a lightweight neural network predicting **8 keyboard buttons at the same time**.

* **Two Play Modes:**

  * **Pacifist:** Just running (`E1M1`, `E1M2`) -> `ATTACK = 0` for maximum speed.

  * **Combat:** Fighting & targeted combat (`E1M3–E1M9`), including boss fight (`E1M8`).

> **Slide 3 Guide:**
> Standard end-to-end RL from raw RGB pixels is slow, GPU-intensive, and sample-inefficient. Instead, our pipeline combines 3 classical AI paradigms in 4 steps: (1) Rule-based Expert Teacher built from `DOOM.WAD` geometry generates speedrun demonstrations; (2) Real-time pattern recognition compresses depth & semantic buffers into a compact `20-D` state vector; (3) Percentile filtering keeps only the fastest 75%–80% of cleared runs; (4) 8-key multi-label neural policy trained with BC and filtered DAgger.

## IV. Rule-Based Expert Teacher (Slide 4)

### Overview

Slide 4 (`02 · Rule-Based Expert Teacher`) explains where your training data comes from. In supervised learning, a neural network is only as good as the demonstrations it learns from—and this slide shows how you engineered a high-precision, rule-based expert (`SpeedrunTeacher`) to generate authentic speedrun runs automatically.

### 1. Breaking Down Every Element on Slide 4

* **The Foundation — Static `DOOM.WAD` Geometry**

  * Instead of guessing routes or manually recording hundreds of runs by hand, you parsed the binary lumps inside the retail `DOOM.WAD` file (`THINGS`, `LINEDEFS`, `VERTEXES`, `SECTORS`) to extract the exact coordinates of every keycard, switch, lift, door, and exit.

  * These WAD-verified coordinates power your modular route registry (`routes/base.py` and `routes/e1m1.py..e1m9.py`), which handles waypoint tracking, door/switch pre-alignment, and timed lift waiting (`wait_z_above`).

* **Card 1 — SR40 Strafe-Running**

  * *How it works:* Combines `MOVE_FORWARD` with lateral strafing (`MOVE_LEFT` or `MOVE_RIGHT`) at an optimal yaw offset on open straightaways to maximize ground speed.

  * *Smart safety rule:* Automatically disables SR40 within `64.0` units of tight doorways or narrow nukage bridges so the agent doesn't snag on doorframes or fall into hazards.

* **Card 2 — Exact Door Pre-Tapping**

  * *How it works:* Doom's engine `USERANGE` is `64` units. Your teacher triggers `USE` slightly early—at `68.0` units with proper angular alignment—so the door begins rising before the marine reaches it.

  * *Why it matters:* The agent ducks straight under rising doors without braking or losing momentum.

* **Card 3 — Pulsed Targeted Combat**

  * *How it works:* On combat maps (`E1M3–E1M9`), the teacher fires semi-automatic weapons (Shotgun, Pistol) and the Chaingun on a pulsed duty cycle strictly when a monster is recognized in the crosshair at effective range.

  * *Why it matters:* Preserves ammunition and avoids blowing up explosive barrels at point-blank range.

* **Card 4 — 2D Boss Orbit (`E1M8`)**

  * *How it works:* Inside the Phobos Anomaly star courtyard (`E1M8`), the teacher overrides normal waypoint yaw with `nearest_enemy_dx` and executes a 2D local-frame orbit around the arena corners.

  * *Exit trigger:* It keeps orbiting and firing until both Barons of Hell die (`KILLCOUNT` delta $\ge 2$), then breaks out through the lowered `tag=666` exit wall.

### A Recap for Slide 4

> To generate clean, fast training demonstrations without recording hundreds of human runs manually, we built a rule-based expert teacher directly from the static geometry of `DOOM.WAD`—parsing `THINGS`, `LINEDEFS`, and `SECTORS` for exact keycard, door, lift, and exit coordinates. On top of those routes, our teacher encodes four authentic speedrun mechanics:
> First, **SR40 strafe-running** on open straightaways, automatically disabled within `64` units of tight doorways. Second, **exact door pre-tapping** at `68` units—just ahead of Doom's `64`-unit `USERANGE`—so the agent ducks under rising doors without stopping. Third, **pulsed targeted combat**, firing only when a monster is in the crosshair to conserve ammo. And fourth, a **2D boss orbit** on `E1M8`, circling the arena while tracking both Barons of Hell until the exit wall lowers.

## V. Iterative Pattern Recognition: 17-D -> 20-D (Slide 5)

### Overview

Slide 5 (`03 · Iterative Pattern Recognition`) is the heart of the Pattern Recognition module. Instead of feeding raw RGB frames full of visual noise (textures, lighting, HUD) into a heavy CNN, you perform lightweight geometric and semantic pattern recognition at every decision step (`frame_repeat = 2`). Crucially, the feature vector evolved iteratively from `17-D` to `20-D` to solve concrete failure modes observed while scaling across Episode 1.

### 1. Breaking Down Every Element on Slide 5

* **Iteration 1 — `17-D` Base Navigation & Depth Sensing**

  * *How it works:* Extracts normalized player position $(x, y)$ and velocity $(v_x, v_y)$, trigonometric heading encodings ($\sin(\text{yaw}), \cos(\text{yaw})$) to avoid the $0^\circ/360^\circ$ discontinuity, relative waypoint geometry, a **5-sector horizontal depth profile** (`depth_5[0..4]`) acting like 5 forward distance sensors, stuck-state indicators, door/exit proximity flags, and a `USE` cooldown timer.

  * *Why it matters:* Gives the model complete spatial awareness of corridors, corners, doorways, and wall stalls without processing raw pixels.

* **Iteration 2 — `18-D` Crosshair Target Recognition (`enemy_in_crosshair`)**

  * *How it works:* Scans ViZDoom's semantic `labels_buffer` for living monster bounding boxes overlapping the central horizontal band (`38%–62%` of screen width) within close/mid depth ($< 0.35$).

  * *Why it matters:* Replaced blind firing with true target recognition, lifting `E1M3` from `25.0%` to `100.0%` clear rate during development.

* **Iteration 3 — `19-D` Reactive Threat Localization (`nearest_enemy_dx`)**

  * *How it works:* Adds a signed scalar in $[-1.0, +1.0]$ representing the horizontal offset (left vs. right) of the closest visible living monster.

  * *Why it matters:* Enables reactive aiming toward threats and continuous boss tracking inside the `E1M8` arena.

* **Iteration 4 — `20-D` Phase Disambiguation (`wp_progress`)**

  * *How it works:* Adds normalized waypoint progress:
    $$
    \text{wp\_progress} = \frac{\text{wp\_idx}}{\max(N_{\text{wp}} - 1, 1)} \in [0.0, 1.0]
    $$

  * *Why it matters:* Eliminates **coordinate-space state aliasing**. On multi-keycard maps (`E1M5–E1M7`, `E1M9`), the agent walks down a corridor to grab a keycard and then walks back through the exact same corridor. Without `wp_progress`, both trips look identical to a memoryless network.

### A Recap for Slide 5

> Instead of feeding noisy raw RGB pixels into a CNN, we extract a compact pattern vector at every decision step—and evolved it iteratively from 17 to 20 dimensions to solve real failures.
> We started with **17-D base navigation** (position, velocity, sine/cosine heading, a 5-sector depth profile, waypoints, and door/stuck/USE flags). Next, we added **18-D `enemy_in_crosshair`** from semantic labels to replace blind firing, which lifted `E1M3` from `25%` to `100%`. Then we added **19-D `nearest_enemy_dx`** for reactive aiming and `E1M8` boss tracking. Finally, we added **20-D `wp_progress`** to eliminate state aliasing on keycard maps where the agent traverses the same corridor twice.

## VI. Dataset Filtering & Neural Training (Slide 6)

### Overview

Slide 6 (`04 · Dataset Filtering & Neural Training`) explains how you turn raw teacher runs into a clean, high-speed dataset and train the autonomous `SpeedrunMLP` neural network using supervised Behavioral Cloning.

### 1. Breaking Down Every Element on Slide 6

* **The Architecture — `SpeedrunMLP`**

  * *How it works:* Upgraded from a compact baseline `19 -> 64 -> 64 -> 8` network (`27.3 KB`) to a higher-capacity `20 -> 128 -> 128 -> 64 -> 8` architecture (`119.7 KB`) incorporating `LayerNorm` (stabilizes training), `ReLU` (activation), and `Dropout(0.05)` (prevents overfitting).

  * *Why it matters:* Gives the model enough representational capacity to handle long, multi-keycard combat maps while remaining tiny and ultra-fast.

* **Dataset Strategy**

  * *8-Button Action Space:* `MOVE_FORWARD`, `MOVE_BACKWARD`, `MOVE_LEFT`, `MOVE_RIGHT`, `TURN_LEFT`, `TURN_RIGHT`, `USE`, and `ATTACK`.

  * *Percentile Filtering (`p80` / `p75`):* `collect_data.py` discards all failed runs and retains only completed episodes whose clear time is at or below the 80th percentile (`p80`, or `p75` on `E1M1–E1M3`). This prevents the network from imitating slow detours or sloppy recovery loops.

  * *Clean Split & Scaling:* Uses an `80/20` split by Episode ID (preventing frame-to-frame leakage) and `StandardScaler` to normalize all input features.

* **Supervised Training Setup**

  * *Loss Function (`BCEWithLogitsLoss`):* Unlike Softmax (which forces the model to pick only *one* key), Binary Cross-Entropy treats each of the 8 keys independently—allowing **simultaneous multi-key presses** (essential for SR40 and moving while shooting).

  * *Optimizer:* `AdamW` ($\text{lr} = 1.5 \times 10^{-3}$) with cosine learning-rate decay for `45` epochs.

  * *Threshold Calibration:* At inference time, lowering `use_thresh` from `0.85` to `0.50–0.60` eliminated missed door taps (cutting `E1M1` mean time by over 3 seconds and hitting `100%` clears), while setting `attack_thresh = 0.35` was essential for combat recall on `E1M9`.

### A Recap for Slide 6

> To train our neural policy cleanly, we first filter the teacher's demonstrations—discarding failed runs and keeping only the fastest 75% to 80% of cleared runs (`p75/p80`)—and split them `80/20` by Episode ID with `StandardScaler` normalization.
> Our model, `SpeedrunMLP`, was upgraded from `19 -> 64 -> 64 -> 8` to a `20 -> 128 -> 128 -> 64 -> 8` architecture with `LayerNorm`, `ReLU`, and `Dropout(0.05)`. We train it for 45 epochs using `AdamW` with cosine decay and **`BCEWithLogitsLoss`** so it can predict all 8 keys simultaneously for SR40 and combat. Finally, calibrating inference thresholds (`use = 0.50–0.60`, `attack = 0.35`) sharply improved door interaction and combat recall.

## VII. Handling Covariate Shift — Filtered DAgger (Slide 7)

### Overview

Slide 7 (`05 · Handling Covariate Shift`) shows real machine learning maturity. Instead of pretending pure Behavioral Cloning is flawless, you explain its classic failure mode (**Covariate Shift**) and show how your **Cleared-Rollout `p80` DAgger** loop fixes it without poisoning the dataset.

### 1. Breaking Down Every Element on Slide 7

* **The Problem — Covariate Shift**

  * *How it happens:* Expert teacher runs stay cleanly in the middle of corridors and rarely hit walls or corners. When the trained neural student plays live on complex maps (`E1M4`, `E1M5`, `E1M9`), a tiny prediction error pushes it into an unseen wall or combat state.

  * *Why it hurts:* Because those off-route states never appeared in the training data, errors compound and the agent stalls or dies.

* **The Solution — Cleared-Rollout `p80` DAgger Loop (`dagger_refine.py`)**

  * *Step 1:* Run the trained neural student live on the map.

  * *Step 2:* Query the rule-based teacher for the corrective actions on the exact states the student visited.

  * *Step 3 (Strict Quality Filter):* Keep **only** cleared student rollouts faster than the `p80` threshold—and **discard all death frames and failed runs**.

  * *Step 4:* Append those clean recovery samples to the dataset and retrain the model.

* **Why This Filter Matters**

  * Standard unfiltered DAgger can corrupt a speedrun dataset by mixing in slow, panicked death trajectories. Keeping only fast cleared rollouts improves generalization on hard maps without slowing the agent down.

### A Recap for Slide 7

> Pure Behavioral Cloning suffers from **Covariate Shift**: because experts rarely hit walls, a small steering mistake pushes the student into unseen states where it stalls.
> To fix this on complex maps like `E1M4`, `E1M5`, and `E1M9`, we apply one pass of **cleared-rollout `p80` DAgger**. We run the trained student live, query the teacher for corrective actions, and strictly keep *only* cleared rollouts faster than the `p80` threshold—never death frames—before appending and retraining. This fixes wall-stalling without corrupting the fast speedrun distribution.

## VIII. Episode 1 Benchmark Results (Slide 8)

* **Setup:** `20` fixed seeds (`1000..1019`), `DOOM.WAD`, `--skill 1`.

| Map | Model / Mode | Clear Rate | Best Time | SR40 Usage | 
| ----- | ----- | ----- | ----- | ----- | 
| **E1M1** | `20-D 128x128x64` (Pacifist) | `100% (20/20)` | `19.69 s` | `51.6%` | 
| **E1M2** | `20-D 128x128x64` (Pacifist) | `70% (14/20)` | `51.11 s` | `38.0%` | 
| **E1M3** | `20-D 128x128x64` (Combat) | `80% (16/20)` | `80.37 s` | `44.5%` | 
| **E1M4** | `19-D 64x64` (Combat + DAgger) | `80% (16/20)` | `56.43 s` | `24.0%` | 
| **E1M5** | `19-D 64x64` (Combat + DAgger) | `70% (14/20)` | `105.69 s` | `24.9%` | 
| **E1M6–E1M7** | `19-D 64x64` (Combat · Long) | `10% (2/20 each)` | `188.66–198.31 s` | `19.2–25.5%` | 
| **E1M8** | `19-D 64x64` (Boss Arena) | `30% (6/20)` | `137.23 s` | `42.1%` | 
| **E1M9** | `20-D 128x128x64` (Combat + DAgger) | `35% (7/20)` | `142.43 s` | `27.0%` | 

## IX. Key Insights, Limits & Future Roadmap (Slide 9)

* **3 Headline Takeaways:**

  1. **`9 / 9 Maps` Complete:** Full Episode 1 checkpoints (`.pt`) & verified fastest speedrun videos (`.mp4`).

  2. **Student > Teacher (`E1M9`):** `20-D` MLP + `p80` DAgger (`35%`, `142.43 s`) **beat its own rule-based teacher** (`20%`, `143.63 s`).

  3. **Ultra-Fast Inference:** `0.30–0.53 ms/step` -> **>100x faster** than Doom's `17.5 Hz` (`57.1 ms/step`) real-time rate.

* **Observed Limit:**

  * Long 3-minute maps (`E1M6`, `E1M7`) on legacy `19-D 64x64` models without `wp_progress` or DAgger drop to `10%` due to long-horizon compounding error.

* **Next Steps:**

  * Upgrade `E1M4–E1M8` to the `20-D 128x128x64` + `p80` DAgger stack.

  * Scale the same pipeline to **Episodes 2–4** (all `36` retail maps).

## X. Closing Slide (Slide 10)

* **Thank you for your attention!**

* Transition cleanly to **Live Demo** (`eval_speedrun.py --watch` or fastest `.mp4`) & **Questions**.

---

## XI. Complete Glossary & Terminology (Beginner-Friendly Guide)

*A simple, zero-jargon dictionary explaining every Doom, AI, Pattern Recognition, and Machine Learning term used in this presentation.*

### 1. Doom & Game Engine Terms

* **The Ultimate Doom (1993):** A classic 3D first-person shooter (FPS) game where a player navigates mazes, opens doors, collects keycards, fights monsters, and hits an exit switch to finish each level.
* **Episode 1 (`E1M1–E1M9`):** Doom is divided into 4 episodes of 9 levels each (`36` maps total). `E1M1` means *Episode 1, Mission 1*. `E1M8` is the Episode 1 boss level, and `E1M9` is the secret level.
* **`DOOM.WAD` (IWAD):** The main game data file ("Where's All the Data?"). It stores all the maps, walls, doors, monsters, and textures of the original 1993 game.
* **Binary Lumps (`THINGS`, `LINEDEFS`, `VERTEXES`, `SECTORS`):** The internal blueprint tables inside `DOOM.WAD`. `VERTEXES` are corner points, `LINEDEFS` are walls/doors, `SECTORS` are rooms/floors, and `THINGS` are objects like keycards, switches, and monsters.
* **ViZDoom:** A special research software tool that wraps Doom so a Python program can "see" inside the game (read coordinates, distances, and monster positions) and press keyboard buttons automatically.
* **Speedrunning:** Playing a video game with one goal: finishing a level as fast as humanly (or mathematically) possible.
* **SR40 (Strafe-Running):** A famous Doom speedrunning trick. In Doom's physics, moving forward and moving sideways (strafing) add together independently. Holding `Forward` + `Strafe Left/Right` at an angle makes you run faster than just holding `Forward`.
* **`USERANGE` & Door Pre-Tapping:** In Doom, you must be within `64` game units of a door or switch to press `USE` and open it. **Pre-tapping** means pressing `USE` slightly early (at `68` units while running forward) so the door starts lifting *before* you touch it, letting you run straight through without stopping.
* **Pacifist vs. Combat Mode:** **Pacifist** means never shooting (`ATTACK = 0`)—just dodging monsters to reach the exit faster (`E1M1`, `E1M2`). **Combat** means actively shooting monsters when they block your path or guard the exit (`E1M3–E1M9`).
* **2D Boss Orbit & `tag=666` (`E1M8`):** On the boss level `E1M8`, two giant monsters (Barons of Hell) lock the exit. Circling around the arena (**orbiting**) dodges their fireballs while shooting them. Once both die (`KILLCOUNT` increases by $\ge 2$), the game automatically lowers the special exit wall (`tag=666`).
* **Timed Lifts (`wait_z_above`):** Elevators in Doom that go up and down. `wait_z_above` is a simple rule telling the agent to wait until its vertical height ($z$) rises high enough before walking off the lift.
* **`frame_repeat = 2`:** Doom runs at 35 frames per second. Repeating each AI action for 2 frames means the AI makes `17.5` decisions per second (one decision every `57.1` milliseconds).

### 2. AI & Machine Learning Paradigms

* **Hybrid AI:** Combining multiple different AI methods (here: Rule-Based AI + Pattern Recognition + Neural Networks) instead of relying on just one.
* **Rule-Based AI (`SpeedrunTeacher`):** A program written with explicit human rules (*"if a door is 68 units ahead, press USE"*). It does not learn on its own, but it is very reliable for generating clean training examples.
* **Reinforcement Learning (RL):** An AI method where the agent learns purely by trial and error (like a baby touching a hot stove—getting points for winning and penalties for dying). It works, but from raw images it takes millions of tries and expensive GPUs.
* **Imitation Learning / Behavioral Cloning (BC):** Learning by copying an expert (*"monkey see, monkey do"*). You record the expert's `(situation -> button press)` pairs and train a neural network to copy those exact decisions.
* **Covariate Shift:** The #1 weakness of Behavioral Cloning. Because the expert plays cleanly and rarely hits walls, the AI never sees "stuck on a wall" during training. If the AI makes one tiny steering mistake live, it enters an unfamiliar wall state, panics, and gets stuck.
* **DAgger (Dataset Aggregation):** A smart fix for Covariate Shift. You let the trained AI play live, record the exact situations it actually gets into, ask the expert *"what should you have done here?"*, add those new lessons to the dataset, and retrain.
* **Cleared-Rollout `p80` DAgger:** Our strict version of DAgger—we *only* add new DAgger runs where the AI actually survived and beat the level fast (within the top 80%). We throw away all death frames so bad habits never pollute the dataset.

### 3. Pattern Recognition & Feature Engineering Terms

* **Pattern Recognition:** Teaching a computer to recognize meaningful patterns in data (like spotting a doorway, a wall corner, or a monster in front of you).
* **Raw RGB Pixels:** The normal color image on your screen (hundreds of thousands of red, green, and blue numbers per frame). It is full of distracting visual noise like wall textures and flashing lights.
* **State Vector (`20-D`):** Instead of raw pixels, we summarize the entire game moment into just **20 clean numbers** (a 20-dimensional vector). It is tiny, fast to read, and removes all visual noise.
* **Depth Buffer & 5-Sector Depth Profile (`depth_5`):** A grayscale distance map showing how far away every wall is. Splitting the middle of the screen into 5 horizontal slices gives the AI 5 virtual "distance sensors" (far-left, mid-left, center, mid-right, far-right) to feel corridors and doorways.
* **Trigonometric Heading ($\sin(\text{yaw}), \cos(\text{yaw})$):** The direction the player is looking (`yaw` angle). Raw degrees jump suddenly from $359^\circ$ to $0^\circ$, which confuses neural networks. Using sine and cosine turns the angle into two smooth numbers with no sudden jump.
* **Semantic Labels Buffer (`labels_buffer`):** A special ViZDoom map that tags every visible object with its exact identity (e.g., *"this box is a living monster"*).
* **`enemy_in_crosshair` (18th feature):** A simple `1` or `0` flag checking if a living monster is standing right in the middle of the screen (`38%–62%` width) and close enough to shoot (`depth < 0.35`).
* **`nearest_enemy_dx` (19th feature):** A number from $-1.0$ (far left) to $+1.0$ (far right) telling the AI which way to turn to face the closest living monster.
* **State Aliasing & `wp_progress` (20th feature):** **State aliasing** is when two different moments look identical—for example, walking down a hallway to grab a keycard, and then walking *back* through the exact same hallway toward the exit. **`wp_progress`** (a number from `0.0` at start to `1.0` at exit) tells the AI *which part of the level* it is in so it doesn't get confused.
* **Stuck Indicator & `USE` Cooldown:** Two helper flags: one triggers if the player stops moving (rubbing a wall), and the other counts how many steps have passed since `USE` was last pressed so the AI doesn't accidentally re-close a door it just opened.

### 4. Dataset, Neural Network & Training Terms

* **Dataset (State–Action Pairs):** A big table of examples where every row is `(20 input numbers -> 8 keyboard buttons)`.
* **Percentile Filtering (`p80` / `p75`):** Sorting all completed teacher runs from fastest to slowest and keeping only the fastest 80% (or 75%). This guarantees the AI only copies clean, fast speedruns.
* **Episode ID Split (`80/20`) & Data Leakage:** Splitting your data into 80% for training and 20% for testing. If you split *frames* randomly, frame #100 goes to training and frame #101 (which looks almost identical) goes to testing—that's **data leakage** (cheating). Splitting by **Episode ID** keeps entire runs separate so the test is 100% honest.
* **`StandardScaler`:** Rescaling all 20 input numbers so they share the same range (mean $0$, standard deviation $1$). This stops big numbers (like map coordinates) from overpowering small numbers (like `0/1` flags).
* **`SpeedrunMLP` (Multi-Layer Perceptron):** A classic, lightweight feedforward neural network made of connected layers of artificial neurons (`20 -> 128 -> 128 -> 64 -> 8`). It takes the 20 numbers in and outputs 8 button scores.
* **`LayerNorm`, `ReLU`, `Dropout(0.05)`:** Standard neural network building blocks: `LayerNorm` keeps internal numbers stable during training; `ReLU` is the activation function that lets the network learn non-linear patterns; `Dropout(0.05)` randomly turns off 5% of neurons during training so the network doesn't just memorize the data (prevents overfitting).
* **Multi-Label Classification:** A task where **multiple answers can be true at the same time** (e.g., pressing `Forward` + `Strafe Right` + `Attack` simultaneously).
* **`BCEWithLogitsLoss` vs. Softmax:** **Softmax** forces the AI to pick *only one* button per frame (impossible for SR40). **Binary Cross-Entropy (`BCEWithLogitsLoss`)** treats each of the 8 buttons as an independent Yes/No decision so multiple keys can be pressed together.
* **`AdamW` & Cosine Annealing:** `AdamW` is the math algorithm (optimizer) that adjusts the network's weights to reduce mistakes. **Cosine annealing** gently lowers the learning step size over `45` training passes (**epochs**) so the network settles smoothly onto the best solution.
* **Threshold Calibration (`use_thresh`, `attack_thresh`):** The neural network outputs a probability (0% to 100%) for each button. Normally a button is pressed if probability $> 50\%$, but tuning these cutoffs (e.g., `0.50–0.60` for `USE`, `0.35` for `ATTACK`) makes doors and shooting much more reliable.

### 5. Evaluation & Results Terms

* **20-Seed Benchmark (`1000..1019`) & `--skill 1`:** Testing every trained model on 20 fixed random starting seeds on Doom's Skill 1 difficulty. Using fixed seeds ensures anyone running the code gets the exact same, fair, reproducible numbers.
* **Clear Rate (%):** Out of 20 test runs, what percentage successfully reached the level exit alive (e.g., `20/20 = 100%`).
* **Best / Mean Clear Time:** The fastest single run time and the average completion time across all cleared runs (in seconds).
* **Inference Latency (`ms/step`):** How many milliseconds the neural network takes to look at the 20 numbers and choose the 8 buttons (`0.30–0.53 ms`). Since Doom only needs a decision every `57.1 ms`, our AI is over **100 times faster than real-time**.
* **Compounding Error:** On very long 3-minute maps (`E1M6`, `E1M7`), tiny 1% mistakes add up over thousands of steps until the agent drifts off-route or takes too much damage.
* **`.pt` Checkpoints & `.mp4` Artifacts:** `.pt` files are the saved PyTorch trained neural network models (`e1m1.pt–e1m9.pt`), and `.mp4` files are the recorded videos proving each trained model actually beats its level (`e1m1.mp4–e1m9.mp4`).