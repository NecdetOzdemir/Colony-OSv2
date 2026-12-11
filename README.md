# Colony-OSv2 🤖🐜

> **Efficiency Improvement in Industrial Automation: Multi-Robot Task Management Based on the Queen-Worker Model**  
> *Graduation Thesis Project — Çukurova University, Department of Computer Engineering*  
> **Student:** Necdet Özdemir (2021555049)  
> **Advisor:** Asst. Prof. Dr. Barış Ata

---

## 📌 Overview

**Colony-OSv2** is an advanced multi-robot task allocation (MRTA), dynamic coalition formation, and cooperative unknown-environment exploration architecture built on **ROS 2 Humble Hawksbill**, **Gazebo Fortress (Ignition Gazebo 6)**, and **Nav2**.

Three autonomous **TurtleBot3 Burger** mobile robots equipped with **120° forward-facing RGB-D cameras** start with **zero prior knowledge** of the warehouse layout inside a **36 m × 24 m 23-wall dead-end labyrinth**. Together they build a **live shared Fog-of-War `/map`**, coordinate non-overlapping exploration via a **thin 3D↔2D adapter over MARVEL (ICRA 2025) `PolicyNet`**, discover payload boxes using FoV + wall line-of-sight + `/map` visibility gating, allocate multi-robot transport coalitions through a hierarchical **Queen-Worker** market auction (`AUCTION` or `FCFS`), carry heavy payloads in **Leader-Follower Pure-Pursuit convoys**, and autonomously **return home and park** once global exploration finishes — without knowing how many boxes exist in the arena.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    subgraph GZ["Gazebo Fortress (36m x 24m, 23-Wall Labyrinth)"]
        W["3x TurtleBot3 Burger (120-deg RGB-D Camera, DiffDrive)"]
        B["10x Payload Boxes (4 Light, 4 Medium, 2 Heavy)"]
    end

    subgraph PERCEP["Shared Perception & MARVEL Exploration"]
        FOW["FogOfWarMapper (Shared 368x248 /map) & depthimage_to_laserscan"]
        MRV["MarvelPlannerNode (3D<->2D Adapter, PolicyNet, ExplorationCompletionTracker)"]
    end

    subgraph WORKERS["Autonomous Workers (worker_1..3)"]
        NAV["Namespaced Nav2 (NavfnPlanner + RPP)"]
        DET["CameraBoxDetector (120-deg FOV, 3.0m, /map Gate) & MarvelExplorer"]
        CONV["Leader-Follower Convoy & RETURN_HOME Park"]
    end

    subgraph QUEEN["Colony Queen (Centralized Coordinator)"]
        ALLOC["FCFS / AUCTION Allocator (ComputePathToPose Bids)"]
        COAL["CoalitionManager (GATHER to DELIVER, K2 Deadlock)"]
        TRANS["SmoothBoxCarrier (20 Hz Wall-Safe Transport)"]
    end

    GZ <-->|"ros_gz_bridge (FastDDS SHM + 127.0.0.1)"| PERCEP
    GZ <-->|"ros_gz_bridge (CmdVel / Odom / Depth)"| WORKERS
    FOW -->|"/map (368x248 OccupancyGrid)"| MRV
    FOW -->|"/map"| WORKERS
    MRV -->|"/marvel/goal_worker_{1..3} & /exploration_complete"| WORKERS
    DET -->|"/box_discovered"| QUEEN
    WORKERS -->|"/worker_status"| QUEEN
    QUEEN -->|"/bid_request"| WORKERS
    WORKERS -->|"/bid_response"| QUEEN
    QUEEN -->|"/task_assignment"| WORKERS
    TRANS -->|"/world/warehouse/set_pose & remove"| GZ
```

### 📂 Repository Structure

```text
Colony-OSv2/
├── docs/
│   ├── Colony_OS_Uygulama_Plani.md    # Phased implementation specification & phase log
│   ├── Colony_OS_Uygulama_Plani.docx  # Synchronized Word export of the engineering plan
│   └── tools/md_to_docx.py            # Markdown-to-DOCX generator script
├── scripts/
│   ├── download_marvel_weights.sh     # Downloads base MIT MARVEL checkpoint (59 MB)
│   ├── ml_exploration_benchmark.py    # 120-deg FoV multi-robot exploration simulator & benchmark
│   ├── run_experiments.py             # Paired FCFS vs AUCTION experiment runner for thesis evaluation
│   ├── screen_recorder.py             # Timed X11 video & snapshot recorder for verification
│   └── train_and_compare_marvel.py    # Warehouse fine-tuning & bootstrap evaluation pipeline
├── src/
│   ├── colony_bringup/                # Master launch files & loopback FastDDS SHM+UDP profile
│   ├── colony_config/                 # Arena walls, 36x24m geometry, camera & topic constants
│   ├── colony_description/            # 23-wall SDF generator, Burger RGB-D model, box spawners & maps
│   ├── colony_interfaces/             # Custom ROS 2 msgs (BoxDiscovery, WorkerStatus, BidRequest/Response, TaskAssignment)
│   ├── colony_logger/                 # Phase 6-7 metrics logger (CSV + summary JSON) & statistical thesis analyzer
│   ├── colony_navigation/             # Multi-robot Nav2 configs (NavfnPlanner + RPP), RViz2 config & fog_of_war_mapper.py
│   ├── colony_queen/                  # Queen coordinator: FCFS & AUCTION allocators, coalition manager, 20 Hz transport
│   └── colony_worker/                 # Workers, camera_box_detector.py, marvel_explorer.py, convoy_controller.py, marvel/ & models/
├── tests/
│   └── e2e/                           # 4-tier automated test suite (45 static contract tests + boundary/live physics tests)
├── run_experiments.sh                 # Paired thesis experiment runner (default: 5 seeds x FCFS & AUCTION + plots)
├── run_gui.sh                         # Clean GUI runner (Gazebo + RViz2 + localhost isolation + auto-seed)
├── run_headless_10box_test.py         # Autonomous headless 10-box delivery & stall benchmark runner
└── run_verification.sh                # Timed GUI run + visual snapshot/video recorder
```

---

## 🧠 Core Components & Technical Architecture

### 1. 36 m × 24 m 23-Wall MARVEL Dead-End Labyrinth (`colony_description`, `colony_config`)
- **Arena Dimensions:** `36.0 m × 24.0 m` (`864 m²`, `X ∈ [-18.0, 18.0]`, `Y ∈ [-12.0, 12.0]`), bounded by outer perimeter walls and `23` interior `0.60 m` structural labyrinth walls forming dead-ends, single-doorway rooms, hooked cul-de-sacs, U-bays, T-junctions, and parallel SE alleys.
- **Graph-Aligned Geometry:** Walls are centered on odd coordinates so `2.0 m`-spaced MARVEL graph nodes at even coordinates stay cleanly unobstructed across all corridors and rooms (`186` unobstructed nodes; single connected component even at `0.50 m` inflation; minimum passage width `≥ 2.7 m`).
- **Home Base & Payload Spawning:** Western Delivery Zone at `(-16.0, 0.0)` (goal `(-15.0, 0.0)`) with a `4.5 m` box-spawn exclusion zone, worker start bays at `(-14.0, +2.0 / 0.0 / -2.0)`, and `10` randomized payload boxes (`4× 5 kg Light`, `4× 15 kg Medium`, `2× 30 kg Heavy`).

### 2. 120° RGB-D Camera Perception & Live Fog-of-War Mapping (`colony_navigation`, `colony_worker`)
- **Live Shared Fog-of-War (`fog_of_war_mapper.py`):** Each TurtleBot3 Burger carries a forward-facing **120° horizontal FoV RGB-D camera** (`320×240`, `8 Hz`, `0.15–5.0 m` depth range). `fog_of_war_mapper.py` raycasts all 3 robots' depth observations against exact odometry into a single shared **`368 × 248` (`0.10 m/cell`) OccupancyGrid `/map`** (`TRANSIENT_LOCAL`), while `depthimage_to_laserscan` feeds Nav2 local costmaps for reactive obstacle avoidance.
- **Constrained-FoV Box Detection (`camera_box_detector.py`):** Only active `EXPLORING` (or `RETURN_HOME`) workers detect boxes within `DETECTION_RADIUS = 3.0 m` inside their `120°` horizontal camera cone, verified by both geometric wall line-of-sight and `/map` revealed-cell gating (`FREE`/`OCCUPIED` check so boxes behind unexplored fog or walls are not prematurely leaked).

### 3. MARVEL (ICRA 2025) Cooperative Exploration via Thin 3D↔2D Adapter (`colony_worker/marvel`)
- **Thin 3D↔2D Domain Adapter (`graph_manager.py`, `marvel_planner_node.py`):** Translates the live 3D Gazebo/Nav2 worker poses, robot yaw angles, and 2D Fog-of-War `/map` into the scaled 2D representation expected by the MIT-licensed MARVEL (ICRA 2025) graph-attention `PolicyNet` (`model.py`, `MARVEL_SCALE = 2.0`), then projects selected 2D waypoints and viewing headings back into `36×24 m` Nav2 world goals (`/marvel/goal_worker_{1..3}`).
- **Trajectory Commitment & Multi-Robot Deconfliction:**
  - Distance-proportional commit timeout `max(14.0, 6.0 + d / 0.25)` paired with an `8.0 s` true-progress stall detector keeps robots committed along long corridors until reaching a frontier.
  - Visited-only taboo memory (`_visited_history`), `30 s` oscillation branch lock (`branch_lock`), and `avoid_nodes_world` / `committed_targets_world` exclusions keep navigation focused without banning unreached targets.
  - Active-peer target (`radius_scale=0.85`) and current-pose (`radius_scale=0.65`) utility discounting plus atomic `_sweeping_goal` snapshots in `marvel_explorer.py` (`dist < 0.45 m` physical completion invariant).

#### 📊 MARVEL Benchmark Comparison (36 m × 24 m 23-Wall Labyrinth)
Evaluated via `scripts/ml_exploration_benchmark.py` and `scripts/train_and_compare_marvel.py` (`3` robots, `120°` RGB-D FoV, `utility_prior_weight=0.0`, RTX 3060 GPU fine-tuning):

| Scenario | Policy | Steps to 85% | Steps to 90% | Steps to 95% | Fleet Dist (m) | Camera Overlap | Backtrack |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal Exploration** | **Fine-Tuned MARVEL (`marvel_finetuned.pth`)** | **37** | **40** | **43** | **291.8 m** | 3.9% | 3.8% |
| **Normal Exploration** | Raw Pretrained MARVEL (`marvel_checkpoint.pth`) | 44 | 49 | 52 | 387.0 m | 0.1% | 14.1% |
| **Normal Exploration** | Heuristic Nearest-Frontier | 33 | 36 | 50 | 388.6 m | 8.2% | 2.7% |
| **Post-Delivery Return (step 10)** | **Fine-Tuned MARVEL (`marvel_finetuned.pth`)** | **31** | **36** | **40** | **288.6 m** | **0.7%** | **4.1%** |
| **Post-Delivery Return (step 10)** | Raw Pretrained MARVEL | — | — | 60 | 481.2 m | — | 12.2% |
| **Post-Delivery Return (step 10)** | Heuristic Nearest-Frontier | — | — | 57 | 461.9 m | — | 26.9% |
| **5 Unseen Procedural Maps (Avg)** | **Fine-Tuned MARVEL (`marvel_finetuned.pth`)** | — | — | **28.2** | **221.9 m** | **2.2%** | **5.1%** |
| **5 Unseen Procedural Maps (Avg)** | Raw Pretrained MARVEL | — | — | 33.4 | 259.8 m | 3.0% | 7.4% |

### 4. Wall-Backed Micro-Frontier Pruning & Autonomous Return-Home
- **Wall-Sliver Frontier Filtering (`graph_manager.py`):** `extract_frontiers_marvel()` filters out 1–2 cell wall-adjacent micro-slivers and dust specks (`wall_sliver` + `deep_unk` check) so robots do not waste the final minutes chasing sub-grid seams along already-cleared walls.
- **Box-Count-Agnostic Completion (`ExplorationCompletionTracker`):** Without reading `TOTAL_BOX_COUNT`, `marvel_planner_node.py` detects global exploration saturation (`min_elapsed >= 15.0 s`, `explored_cells >= 2500`, and either `4.0 s` continuous zero frontiers OR `25.0 s` stagnation at `>= 85%` coverage with `max_utility <= 3.0`) and latches `Bool(True)` (`TRANSIENT_LOCAL`) on `/exploration_complete`.
- **Return-Home & Park (`worker_node.py`):** Idle/exploring workers transition to `RETURN_HOME`, navigate back to their assigned `ROBOT_START_POSITIONS` bay, and park cleanly (`IDLE`, `is_parked_home=True`) while remaining ready to respond to late-spotted boxes or Queen coalition calls during transit.

### 5. Colony Queen, Coalition Management & Leader-Follower Convoy (`colony_queen`, `colony_worker`)
- **Dual Allocation (`FCFS` & `AUCTION`):** In `AUCTION` mode, Queen gathers real Nav2 `ComputePathToPose` path costs (`AUCTION_TIMEOUT = 1.0 s`) to form size-matched coalitions (`Light 5 kg → 1`, `Medium 15 kg → 2`, `Heavy 30 kg → 3`).
- **Multi-Robot GATHER & K2 Deadlock Resolution (`coalition_manager.py`):** Includes K2 preemption when all workers stall on competing multi-robot boxes (including 2-`WAITING` + 1-`EXPLORING` Box-3 stalls), `>= 0.72 m` smart gather teammate spacing, `0.30 m` GATHER destination arrival gating with progressive `> 20 s` radius relaxation (`0.95 / 1.25 m`), and `20 Hz` multi-pass wall-safe `SmoothBoxCarrier`.
- **Leader-Follower Trail Convoy (`convoy_controller.py`):** During shared `DELIVER`, the Leader navigates via `NavfnPlanner` + `RegulatedPurePursuitController` (RPP) with proportional `SpeedLimit` pacing while followers track the Leader's recorded trajectory via Pure-Pursuit and teammate-aware obstacle shielding.

### 6. Localhost (`127.0.0.1`) Middleware Isolation (`colony_bringup`)
- Pins eProsima FastDDS SHM + UDPv4 (`src/colony_bringup/config/fastdds_shm.xml`) to `<address>127.0.0.1</address>` and sets `ROS_LOCALHOST_ONLY=1`, `IGN_IP=127.0.0.1`, and `GZ_IP=127.0.0.1` across launch files, runner scripts, and E2E test observers — eliminating Wi-Fi multicast drops (`Network is unreachable`).

---

## 🛠️ Prerequisites

- **Ubuntu Linux:** 22.04 LTS (Jammy Jellyfish)
- **ROS 2:** Humble Hawksbill (`ros-humble-desktop`)
- **Simulation & Bridge:** Gazebo Fortress / Ignition Gazebo 6 (`ros-humble-ros-ign-gazebo`)
- **Navigation & Depth Scan:** Nav2 (`ros-humble-navigation2`, `ros-humble-nav2-bringup`, `ros-humble-depthimage-to-laserscan`)
- **Python 3.10+ Libraries:** `torch`, `numpy`, `scipy`, `opencv-python`, `pytest` (optional for retraining/benchmarks: `matplotlib`)
- **Build Tools:** `colcon`, `python3-colcon-common-extensions`, `ros-humble-ament-flake8`

---

## 🚀 Installation, MARVEL Weights & Build

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NecdetOzdemir/Colony-OSv2.git
   cd Colony-OSv2
   ```

2. **Install ROS 2 & Python dependencies:**
   ```bash
   rosdep update
   rosdep install --from-paths src --ignore-src -r -y
   pip install torch numpy scipy opencv-python pytest matplotlib
   ```

3. **MARVEL Weights Setup:**
   - The warehouse fine-tuned model **`src/colony_worker/models/marvel_finetuned.pth` (6.0 MB)** is tracked directly in this repository and selected automatically by `marvel_planner_node` — so cloned workspaces run out of the box.
   - *(Optional)* To download the original 59 MB MIT-licensed pretrained MARVEL checkpoint or re-run fine-tuning & benchmarks:
     ```bash
     ./scripts/download_marvel_weights.sh
     python3 scripts/ml_exploration_benchmark.py
     python3 scripts/train_and_compare_marvel.py
     ```

4. **Build and source the workspace:**
   ```bash
   source /opt/ros/humble/setup.bash
   colcon build --symlink-install
   source install/setup.bash
   ```

---

## 🎮 Running & Testing

### 1. Launch Full Multi-Robot Simulation (Gazebo GUI + RViz2)
Automatically chooses a fresh random box layout per run (override with `random_seed:=1` to replay a fixed seed):
```bash
./run_gui.sh algorithm_mode:=AUCTION
```
*(Or `./run_gui.sh algorithm_mode:=FCFS random_seed:=1`; `marvel_planner_node` exposes a `checkpoint_path` ROS parameter if you want to load custom weights.)*

### 2. Run Headless 10-Box Benchmark
```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 run_headless_10box_test.py --mode AUCTION --seed random
```

### 3. Run Paired Thesis Experiments & Generate Figures (FCFS vs AUCTION)
Runs 5 paired seeds (`1..5`) across both `FCFS` and `AUCTION` with `colony_logger` enabled and generates Markdown tables + 300 DPI charts in `results/analysis/`:
```bash
./run_experiments.sh
# Or customize seeds / re-analyze existing logs:
./run_experiments.sh --seeds 1 2 3 --modes FCFS AUCTION
python3 src/colony_logger/colony_logger/analyze_results.py results/
```

### 4. Run Visual Recording Verification Script
```bash
./run_verification.sh
```

### 5. Run Automated Tests & Linter (114 Tests)
```bash
source /opt/ros/humble/setup.bash
source install/setup.bash

# Unit tests across all packages (69 tests)
python3 -m pytest src/colony_*/test -q

# Static contract E2E suite (45 tests)
python3 -m pytest -c tests/e2e/pytest.ini -m static_contract -q

# Code style check
ament_flake8 --linelength 120 --exclude src/colony_worker/colony_worker/marvel/model.py -- src tests scripts/ml_exploration_benchmark.py scripts/train_and_compare_marvel.py scripts/screen_recorder.py scripts/run_experiments.py
```

---

## 🇹🇷 Türkçe Özet

**Colony-OSv2**, **ROS 2 Humble** ve **Gazebo Fortress** üzerinde çalışan; **Kraliçe–İşçi (Queen–Worker)** tabanlı çoklu robot görev paylaşımı, dinamik koalisyon oluşturma ve öğrenmeye dayalı işbirlikçi keşif mimarisidir.

### Temel Özellikler
- **36 m × 24 m 23 Duvarlı Labirent Arenası:** Kör odalar, tek girişli çıkmazlar, U/T kavşaklar ve `≥ 2.7 m` koridorlardan oluşan `864 m²` labirent arenası (`X ∈ [-18, 18]`, `Y ∈ [-12, 12]`).
- **120° RGB-D Kamera & Canlı Savaş Sisi Haritalama (`/map`):** 3 robotun `120°` derinlik kameralarından gerçek zamanlı üretilen ortak `368 × 248` `/map` OccupancyGrid haritası (`fog_of_war_mapper.py`), `depthimage_to_laserscan` yerel engel sakınması ve `/map` + duvar görüş hattı doğrulamalı `CameraBoxDetector` (`DETECTION_RADIUS = 3.0 m`).
- **MARVEL (ICRA 2025) İşbirlikçi Keşif & 3D↔2D Adaptör:** 3B Gazebo/Nav2 durumunu `MARVEL_SCALE = 2.0` ölçeğinde 2B grafik temsiline çevirip `PolicyNet` (`marvel_finetuned.pth`) çıktısını geri Nav2 hedeflerine aktaran adaptör; mesafeye orantılı hedef kilidi, duraksama dedektörü, ziyaret tabusu, `30 sn` dal kilidi ve ekip arkadaşı fayda düşürmesiyle çakışmasız keşif sağlar.
- **Mikro Frontier Budaması & Kutu Sayısından Bağımsız Üsse Dönüş (`/exploration_complete`):** Duvar dibindeki 1–2 hücrelik mikro frontier sıyrıklarını filtreler; `ExplorationCompletionTracker` toplam kutu sayısını bilmeden keşif doygunluğunu algılayıp `/exploration_complete` yayınlar ve robotlar `RETURN_HOME` fazıyla başlangıç noktalarına park eder.
- **Kraliçe–İşçi Koalisyon Yönetimi, Konvoy Taşımacılığı & Yerel Ağ İzolasyonu:** `FCFS` / `AUCTION` görev dağıtımı, K2 kilitlenme çözümü, `≥ 0.72 m` yaklaşma ofsetleri, 20 Hz duvar-güvenli taşıma, Lider–Takipçi Pure-Pursuit konvoyu, `127.0.0.1` FastDDS localhost izolasyonu, `./run_experiments.sh` / `colony_logger` deney analiz altyapısı ve otomatik birim/kontrat test paketi.

---

## 📜 License & Acknowledgements

- Developed as part of the Computer Engineering Graduation Thesis at **Çukurova University**.  
- Special thanks to advisor **Asst. Prof. Dr. Barış Ata** for guidance throughout the project.
- The neural exploration architecture in `src/colony_worker/colony_worker/marvel/model.py` and pretrained base weights (`marvel_checkpoint.pth`) are derived from the MIT-licensed **[marmotlab/MARVEL](https://github.com/marmotlab/MARVEL)** project (see `src/colony_worker/colony_worker/marvel/LICENSE_MARVEL`).
