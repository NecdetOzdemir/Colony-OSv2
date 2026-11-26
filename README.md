# Colony-OSv2 🤖🐜

> **Efficiency Improvement in Industrial Automation: Multi-Robot Task Management Based on the Queen-Worker Model**  
> *Graduation Thesis Project — Çukurova University, Department of Computer Engineering*  
> **Student:** Necdet Özdemir (2021555049)  
> **Advisor:** Asst. Prof. Dr. Barış Ata

---

## 📌 Overview

**Colony-OSv2** is an advanced multi-robot task allocation (MRTA) and dynamic coalition formation architecture designed for industrial warehouse intralogistics. Engineered on **ROS 2 Humble Hawksbill** and **Gazebo Fortress (Ignition Gazebo 6)**, the framework optimizes automated guided vehicle (AGV/AMR) fleet operations using a hierarchical Queen-Worker model.

Rather than relying on static First-Come, First-Served (FCFS) heuristics, Colony-OS implements a **distance-aware market auction mechanism** combined with **dynamic coalition sizing** to coordinate autonomous TurtleBot3 mobile robots transporting variable-weight payloads.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    subgraph GZ["Gazebo Fortress (15m x 10m Warehouse)"]
        W["3x TurtleBot3 Burger (360° LiDAR, DiffDrive)"]
        B["10x Payload Boxes (4 Light, 4 Medium, 2 Heavy)"]
    end

    subgraph WORKERS["Autonomous Workers (worker_1..3)"]
        NAV["Namespaced Nav2: AMCL + NavfnPlanner + RPP"]
        DET["BoxDetector (LOS + Proximity) & RegionalExplorer"]
        CONV["Leader-Follower Convoy (Trail Pure-Pursuit + SpeedLimit)"]
    end

    subgraph QUEEN["Colony Queen (Centralized Coordinator)"]
        ALLOC["FCFS / AUCTION Allocator (ComputePathToPose Bids)"]
        COAL["CoalitionManager (GATHER to DELIVER + K2 Deadlock)"]
        TRANS["SmoothBoxCarrier (20 Hz Shelf-Safe Transport)"]
    end

    GZ <-->|"ros_gz_bridge (FastDDS SHM+UDP)"| WORKERS
    DET -->|"/box_discovered"| QUEEN
    WORKERS -->|"/worker_status"| QUEEN
    QUEEN -->|"/bid_request"| WORKERS
    WORKERS -->|"/bid_response"| QUEEN
    QUEEN -->|"/task_assignment"| WORKERS
    TRANS -->|"/world/warehouse/set_pose & remove"| GZ
```

```text
Colony-OSv2/
├── src/
│   ├── colony_bringup/      # Master simulation, Gazebo/Nav2/RViz2 launch orchestration & FastDDS profile
│   ├── colony_config/       # Centralized warehouse geometry, box specs, seed placement & topic constants
│   ├── colony_description/  # 15m x 10m warehouse SDF, TurtleBot3 Burger URDF/SDF, maps & spawners
│   ├── colony_interfaces/   # Custom ROS 2 msgs (BoxDiscovery, WorkerStatus, BidRequest, BidResponse, TaskAssignment)
│   ├── colony_logger/       # Experiment metrics & CSV logging package skeleton
│   ├── colony_navigation/   # Namespaced multi-robot Nav2 configs (AMCL, NavfnPlanner, RPP) & TF relay
│   ├── colony_queen/        # Centralized Queen: FCFS & AUCTION allocators, coalition & smooth 3D box transport
│   └── colony_worker/       # Autonomous workers: patrol explorer, LOS box detector & Leader-Follower convoy controller
└── tests/
    └── e2e/                 # 4-tier automated test suite (static contracts, boundaries, combinations & live physics)
```

### 🐝 Core Components

1. **Colony Queen (`colony_queen`):**
   - Centralized, software-only coordination node running in the ROS 2 computational graph.
   - Supports both **FCFS** and **AUCTION** allocation modes (evaluating real Nav2 `ComputePathToPose` path costs from eligible workers).
   - Dynamically sizes multi-robot coalitions based on detected box mass:
     - **Light Box (5 kg):** 1 Worker Robot
     - **Medium Box (15 kg):** 2 Worker Robots (cooperative convoy transport)
     - **Heavy Box (30 kg):** 3 Worker Robots (full coalition)
   - Smooth 20 Hz shelf-safe box transport (`SmoothBoxCarrier`) and K2 deadlock resolution.

2. **Autonomous Workers (`colony_worker`):**
   - Independent, namespaced Navigation 2 (Nav2) stacks using `NavfnPlanner` with corridor-centered global inflation and `RegulatedPurePursuitController` (RPP) for smooth, stall-free trajectory tracking.
   - **Leader–Follower Trail Convoy (`convoy_controller.py`):** During multi-robot `DELIVER`, the Leader plans around floor boxes/shelves while followers smoothly track the Leader's recorded trail via Pure-Pursuit with teammate-masked LiDAR safety shielding and proportional Leader `SpeedLimit` pacing.
   - 2D planar GPU LiDAR (360° beams, 3.5m range), shelf line-of-sight proximity detection, and Adaptive Monte Carlo Localization (AMCL) referencing a static warehouse map.

3. **Inter-Process Middleware:**
   - Tuned **eProsima FastDDS** with Shared Memory (SHM) + UDPv4 transport (`fastdds_shm.xml`) for low-latency sensor and transform relaying.

---

## 🛠️ Prerequisites

- **Ubuntu Linux:** 22.04 LTS (Jammy Jellyfish)
- **ROS 2:** Humble Hawksbill (`ros-humble-desktop`)
- **Simulation:** Gazebo Fortress / Ignition Gazebo 6 (`ros-humble-ros-ign-gazebo`)
- **Navigation:** Nav2 (`ros-humble-navigation2`, `ros-humble-nav2-bringup`)
- **Build Tools:** `colcon`, `python3-colcon-common-extensions`

---

## 🚀 Installation & Build

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NecdetOzdemir/Colony-OSv2.git
   cd Colony-OSv2
   ```

2. **Install ROS 2 dependencies:**
   ```bash
   rosdep update
   rosdep install --from-paths src --ignore-src -r -y
   ```

3. **Build the workspace:**
   ```bash
   source /opt/ros/humble/setup.bash
   colcon build --symlink-install
   ```

4. **Source the workspace:**
   ```bash
   source install/setup.bash
   ```

---

## 🎮 Running the Simulation

### 1. Launch Multi-Robot Simulation with GUI (Gazebo + RViz2)
Automatically picks a fresh random box layout each run (override with `random_seed:=1` to replay a fixed layout):
```bash
./run_gui.sh algorithm_mode:=AUCTION
```
*(Or `./run_gui.sh algorithm_mode:=FCFS random_seed:=1`)*

### 2. Run Headless 10-Box Benchmark
```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 run_headless_10box_test.py --mode AUCTION --seed random
```

### 3. Run Automated Unit & Static Contract Tests
```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 -m pytest src/colony_*/test -v
python3 -m pytest -c tests/e2e/pytest.ini -m static_contract -q
```

### 4. Run Visual Recording Verification Script
```bash
./run_verification.sh
```

---

## 🇹🇷 Türkçe Özet

**Colony-OSv2**, endüstriyel depo içi lojistik senaryolarında (15m × 10m depo, 4 sabit raf, 3 TurtleBot3 Burger robot ve 10 farklı ağırlıkta kutu) **Kraliçe–İşçi (Queen–Worker)** mimarisiyle çoklu robot görev paylaşımı (MRTA) ve dinamik koalisyon yönetimi sağlayan ROS 2 Humble + Gazebo Fortress simülasyon sistemidir.

### Öne Çıkan Özellikler
- **Çift Görev Dağıtım Modu (`FCFS` & `AUCTION`):** Hafif (1 robot), orta (2 robot) ve ağır (3 robot) kutular için gerçek Nav2 `ComputePathToPose` yol maliyeti üzerinden açık artırma tabanlı veya FCFS görev ataması ve K2 kilitlenme (deadlock) çözümü.
- **Akıcı Navigasyon (`RegulatedPurePursuitController`):** Koridor-merkezli global şişirme (`NavfnPlanner`) ve RPP yerel denetleyici ile açık koridorlarda takılmadan akıcı seyir.
- **Lider–Takipçi Konvoy Taşımacılığı (`convoy_controller.py`):** Ortak `DELIVER` fazında Lider robot engellerin etrafından tek güvenli rota çizer; takipçiler takım arkadaşını maskeleyen lidar kalkanı ile Liderin izini Pure-Pursuit üzerinden takip eder, Lider ise `SpeedLimit` ile hızını yumuşak ölçekler.
- **Rastgele Başlangıç Yerleşimi & Otomatik Test Altyapısı:** `./run_gui.sh` her açılışta otomatik yeni seed ve kutu açısı üretir (sabit seed ile tekrarlanabilir); `src/colony_*/test` (49 birim testi) ve `tests/e2e/` (4 katmanlı E2E paketi) ile doğrulanır.

---

## 📜 License & Acknowledgements

Developed as part of the Computer Engineering Graduation Thesis at Çukurova University.  
Special thanks to advisor **Asst. Prof. Dr. Barış Ata** for guidance throughout the project.
