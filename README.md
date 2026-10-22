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

```text
Colony-OSv2/
├── colony_bringup/          # Master multi-robot simulation and RViz2 launch orchestration
├── colony_description/      # Gazebo SDF warehouse world (15m x 10m), TurtleBot3 URDFs, meshes
├── colony_interfaces/       # Custom ROS 2 msg/srv definitions (WorkerStatus, BoxDiscovered, TaskAssignment)
├── colony_queen/            # Centralized Queen node: fleet monitoring, coalition sizing, auction allocator
└── colony_worker/           # Worker robot node: Nav2 waypoint navigation & 2D LiDAR detection
```

### 🐝 Core Components

1. **Colony Queen (`colony_queen`):**
   - Centralized, software-only coordination node running in the ROS 2 computational graph.
   - Dynamically sizes multi-robot coalitions based on detected box mass:
     - **Light Box (5 kg):** 1 Worker Robot
     - **Medium Box (15 kg):** 2 Worker Robots (cooperative spatial transport)
     - **Heavy Box (30 kg):** 3 Worker Robots (full coalition)
   - Evaluates worker bids based on Euclidean distance to minimize fleet travel distance and idle time.

2. **Autonomous Workers (`colony_worker`):**
   - Independent, namespaced Navigation 2 (Nav2) stacks for autonomous path planning (`NavfnPlanner`) and obstacle avoidance (`DWBLocalPlanner`).
   - 2D planar GPU LiDAR (360° beams, 3.5m range) sensory perception for real-time payload discovery.
   - Adaptive Monte Carlo Localization (AMCL) referencing a static warehouse map.

3. **Inter-Process Middleware:**
   - Tuned **eProsima FastDDS** with Shared Memory (SHM) transport (`fastdds_shm.xml`) for zero-copy high-throughput sensor and transform relaying.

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
```bash
./run_gui.sh
```

### 2. Run Automated Verification Test (Headless Mode)
```bash
./run_verification.sh
```
Or run the 10-box benchmark test:
```bash
python3 run_headless_10box_test.py
```

---

## 📜 License & Acknowledgements

Developed as part of the Computer Engineering Graduation Thesis at Çukurova University.  
Special thanks to advisor **Asst. Prof. Dr. Barış Ata** for guidance throughout the project.
