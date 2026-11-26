"""Colony-OS Central Configuration and Engineering Constants.

Master engineering parameters, geometry definitions, tolerances, topics,
and algorithm modes for the Queen-Worker multi-robot simulation.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# 1. CORE SYSTEM TOLERANCES & TIMERS
# ==============================================================================
DETECTION_RADIUS: float = 2.5       # meters: Box proximity threshold (precedes nav halt)
ARRIVAL_TOLERANCE: float = 0.25     # meters: Queen arrival confirmation threshold
AUCTION_TIMEOUT: float = 1.0        # seconds: Time Queen waits for worker bids
IDLE_RESUME_DELAY: float = 1.0      # seconds (K3): IDLE wait before worker resumes EXPLORING
NAV2_GOAL_TOLERANCE: float = 0.20   # meters: Nav2 xy_goal_tolerance (guarantees < 0.25m)
INFLATION_RADIUS: float = 0.25      # meters: Costmap inflation radius (keeps 0.6m offset safe)
ROBOT_RADIUS: float = 0.12          # meters: TurtleBot3 Burger circular footprint radius
OFFSET_DISTANCE: float = 0.6        # meters: Nominal §1.5 rendezvous distance reference
SIMULATION_TIMEOUT: float = 600.0   # seconds (10 min): Max run duration before termination
TOTAL_BOX_COUNT: int = 10           # Total number of boxes to collect in warehouse

# ==============================================================================
# 2. FLEET IDENTIFIERS & STARTING POSITIONS
# ==============================================================================
WORKER_IDS: List[str] = ['worker_1', 'worker_2', 'worker_3']

# Start positions: worker_id -> (x, y, theta_rad)
ROBOT_START_POSITIONS: Dict[str, Tuple[float, float, float]] = {
    'worker_1': (-5.0, 1.5, 0.0),
    'worker_2': (-5.0, 0.0, 0.0),
    'worker_3': (-5.0, -1.5, 0.0),
}

# ==============================================================================
# 3. WAREHOUSE GEOMETRY & BOUNDARIES
# ==============================================================================
# Outer boundaries (15m x 10m warehouse, center at (0, 0))
WAREHOUSE_X_BOUNDS: Tuple[float, float] = (-7.5, 7.5)
WAREHOUSE_Y_BOUNDS: Tuple[float, float] = (-5.0, 5.0)
WAREHOUSE_WIDTH: float = 15.0
WAREHOUSE_HEIGHT: float = 10.0
WAREHOUSE_CENTER: Tuple[float, float] = (0.0, 0.0)

# Delivery Goal Area (rendezvous point at eastern edge of the (-6.0, 0.0) 1.5x1.5m §1.3 delivery zone marker)
DELIVERY_GOAL: Tuple[float, float] = (-5.2, 0.0)

# Safe exploration / movement corridors (Y coordinates)
CORRIDORS_Y: List[float] = [4.0, 2.0, 0.0, -2.0, -4.0]

# 4 Fixed Shelves: Length 6.0m (X: -2.0 to 4.0), Thickness 0.6m
SHELVES: List[Dict] = [
    {
        'id': 'shelf_1',
        'x_bounds': (-2.0, 4.0),
        'y_center': 3.0,
        'thickness': 0.6,
        'y_bounds': (2.7, 3.3),
    },
    {
        'id': 'shelf_2',
        'x_bounds': (-2.0, 4.0),
        'y_center': 1.0,
        'thickness': 0.6,
        'y_bounds': (0.7, 1.3),
    },
    {
        'id': 'shelf_3',
        'x_bounds': (-2.0, 4.0),
        'y_center': -1.0,
        'thickness': 0.6,
        'y_bounds': (-1.3, -0.7),
    },
    {
        'id': 'shelf_4',
        'x_bounds': (-2.0, 4.0),
        'y_center': -3.0,
        'thickness': 0.6,
        'y_bounds': (-3.3, -2.7),
    },
]

# Regional exploration loops per worker
WORKER_WAYPOINTS: Dict[str, List[Tuple[float, float]]] = {
    'worker_1': [(-1.5, 4.0), (5.5, 4.0), (5.5, 2.0), (-1.5, 2.0)],
    'worker_2': [(-1.5, 0.0), (6.0, 0.0), (6.0, 2.0), (6.0, -2.0)],
    'worker_3': [(-1.5, -2.0), (5.5, -2.0), (5.5, -4.0), (-1.5, -4.0)],
}

# ==============================================================================
# 4. BOX CLASSIFICATIONS & SPAWN RULES
# ==============================================================================
BOX_SPECS: Dict[int, Dict] = {
    1: {
        'name': 'Box-1',
        'model_prefix': 'box_light',
        'color': 'Green',
        'size': 0.3,          # 0.3 m cube
        'mass': 5.0,          # 5.0 kg
        'required_robots': 1,
        'count': 4,
    },
    2: {
        'name': 'Box-2',
        'model_prefix': 'box_medium',
        'color': 'Yellow',
        'size': 0.4,          # 0.4 m cube
        'mass': 15.0,         # 15.0 kg
        'required_robots': 2,
        'count': 4,
    },
    3: {
        'name': 'Box-3',
        'model_prefix': 'box_heavy',
        'color': 'Red',
        'size': 0.5,          # 0.5 m cube
        'mass': 30.0,         # 30.0 kg
        'required_robots': 3,
        'count': 2,
    },
}

BOX_SPAWN_X_BOUNDS: Tuple[float, float] = (-1.5, 6.5)
BOX_SPAWN_CORRIDOR_DEVIATION: float = 0.38   # max lateral deviation from corridor center (shelf-guarded)
MIN_BOX_DISTANCE: float = 1.5                # min distance between spawned boxes

# ==============================================================================
# 5. TARGET OFFSETS & K5 SAFETY FALLBACK
# ==============================================================================
# Base target offsets relative to (box_x, box_y):
# In a warehouse with East-West corridors (width 1.4m), placing offsets in Y causes
# robots to approach within 10cm of shelves. Aligning along X (East-West) keeps
# robots centered in corridors and enables natural tandem/convoy delivery.
BASE_OFFSETS: List[Tuple[float, float]] = [
    (-0.45, 0.0),   # 1st robot (West / Lead)
    (0.45, 0.0),    # 2nd robot (East / Follower)
    (0.95, 0.0),    # 3rd robot (Far East / 2nd Follower)
]


def is_point_inside_shelf(x: float, y: float, margin: float = 0.25) -> bool:
    """Check if a coordinate penetrates or is dangerously close to any shelf."""
    for shelf in SHELVES:
        x_min, x_max = shelf['x_bounds']
        y_min, y_max = shelf['y_bounds']
        if (x_min - margin <= x <= x_max + margin) and (y_min - margin <= y <= y_max + margin):
            return True
    return False


def is_point_outside_warehouse(x: float, y: float, margin: float = 0.4) -> bool:
    """Check if a coordinate is outside warehouse interior walls."""
    x_min, x_max = WAREHOUSE_X_BOUNDS
    y_min, y_max = WAREHOUSE_Y_BOUNDS
    if x <= (x_min + margin) or x >= (x_max - margin):
        return True
    if y <= (y_min + margin) or y >= (y_max - margin):
        return True
    return False


def get_safe_target_offsets(
    center_x: float,
    center_y: float,
    required_robots: int
) -> List[Tuple[float, float]]:
    """Compute safe collision-free target offset coordinates around a center point.

    Aligns robots along the East-West corridor axis (X-axis) so they remain centered
    between shelves (Y clearance > 0.6m) and do not collide with shelf corners or walls.
    """
    safe_targets: List[Tuple[float, float]] = []

    # Candidate directions along corridor first, with slight Y offsets only if needed
    candidate_directions = [
        (-0.45, 0.0),    # West
        (0.45, 0.0),     # East
        (0.95, 0.0),     # Far East
        (-0.95, 0.0),    # Far West
        (-0.40, 0.20),   # Slight NW
        (0.40, 0.20),    # Slight NE
        (-0.40, -0.20),  # Slight SW
        (0.40, -0.20),   # Slight SE
    ]

    for i in range(required_robots):
        chosen_point = None
        # Try preferred direction first when available in BASE_OFFSETS
        if i < len(BASE_OFFSETS):
            preferred_dx, preferred_dy = BASE_OFFSETS[i]
            cand_x = center_x + preferred_dx
            cand_y = center_y + preferred_dy
            if not is_point_inside_shelf(cand_x, cand_y) and not is_point_outside_warehouse(cand_x, cand_y):
                candidate = (round(cand_x, 3), round(cand_y, 3))
                if candidate not in safe_targets:
                    chosen_point = candidate

        if chosen_point is None:
            # Fallback search for a valid direction that doesn't conflict
            for dx, dy in candidate_directions:
                alt_x = center_x + dx
                alt_y = center_y + dy
                if not is_point_inside_shelf(alt_x, alt_y) and not is_point_outside_warehouse(alt_x, alt_y):
                    candidate = (round(alt_x, 3), round(alt_y, 3))
                    if candidate not in safe_targets:
                        chosen_point = candidate
                        break

        if chosen_point is None:
            # Extreme fallback: use center
            chosen_point = (round(center_x, 3), round(center_y, 3))

        safe_targets.append(chosen_point)

    return safe_targets


def get_safe_delivery_target_offsets(
    center_x: float,
    center_y: float,
    required_robots: int
) -> List[Tuple[float, float]]:
    """Compute safe collision-free target coordinates in the open Western delivery staging area.

    Unlike narrow corridors where robots align along the X-axis, the delivery area is wide open.
    Spreading robots along the Y-axis allows them to approach simultaneously without one blocking
    the other's path along the X-axis.
    """
    if required_robots == 1:
        return [(round(center_x, 3), round(center_y, 3))]
    elif required_robots == 2:
        return [
            (round(center_x, 3), round(center_y - 0.45, 3)),
            (round(center_x, 3), round(center_y + 0.45, 3))
        ]
    elif required_robots == 3:
        return [
            (round(center_x, 3), round(center_y - 0.50, 3)),
            (round(center_x, 3), round(center_y + 0.50, 3)),
            (round(center_x + 0.50, 3), round(center_y, 3))
        ]
    return get_safe_target_offsets(center_x, center_y, required_robots)


def get_smart_gather_offsets(
    box_x: float,
    box_y: float,
    assigned_workers: List[str],
    worker_poses: Optional[Dict[str, Tuple[float, float]]] = None
) -> List[Tuple[float, float]]:
    """Compute safe GATHER target offsets tailored to the approach direction of workers.

    Prevents corridor deadlock where workers on the West side of a box are assigned
    targets on the East side and fail to squeeze past the box in narrow (1.4m) corridors.
    """
    n = len(assigned_workers)
    if n <= 1 or not worker_poses:
        return get_safe_target_offsets(box_x, box_y, n)

    # Classify workers by approach side (West: x < box_x, East: x >= box_x)
    west_workers = []
    east_workers = []
    for w in assigned_workers:
        pose = worker_poses.get(w, (box_x, box_y))
        wx = pose[0]
        dist = math.hypot(wx - box_x, pose[1] - box_y)
        if wx < box_x:
            west_workers.append((dist, w))
        else:
            east_workers.append((dist, w))

    # Sort each group by distance to box (closest to box gets closest offset)
    west_workers.sort(key=lambda item: item[0])
    east_workers.sort(key=lambda item: item[0])

    target_map: Dict[str, Tuple[float, float]] = {}
    used = set()

    def _is_valid_unused(cand: Tuple[float, float]) -> bool:
        cx, cy = cand
        return (
            cand not in used
            and not is_point_inside_shelf(cx, cy)
            and not is_point_outside_warehouse(cx, cy)
        )

    # West offsets: [-0.45, -0.90, -1.35]
    west_dx_list = [-0.45, -0.90, -1.35]
    for _, w in west_workers:
        for dx in west_dx_list:
            candidate = (round(box_x + dx, 3), round(box_y, 3))
            if _is_valid_unused(candidate):
                target_map[w] = candidate
                used.add(candidate)
                break

    # East offsets: [+0.45, +0.90, +1.35]
    east_dx_list = [0.45, 0.90, 1.35]
    for _, w in east_workers:
        for dx in east_dx_list:
            candidate = (round(box_x + dx, 3), round(box_y, 3))
            if _is_valid_unused(candidate):
                target_map[w] = candidate
                used.add(candidate)
                break

    # Fall back to safe unused coordinates for any workers not placed on their preferred side
    unplaced = [w for w in assigned_workers if w not in target_map]
    if unplaced:
        safe_fallbacks = get_safe_target_offsets(box_x, box_y, n)
        wider_offsets = [
            (-0.45, 0.0), (0.45, 0.0),
            (-0.90, 0.0), (0.90, 0.0),
            (-1.35, 0.0), (1.35, 0.0),
            (0.0, 0.45), (0.0, -0.45),
            (-0.40, 0.20), (0.40, 0.20),
            (-0.40, -0.20), (0.40, -0.20),
            (-0.45, 0.45), (0.45, 0.45),
            (-0.45, -0.45), (0.45, -0.45),
        ]
        fallback_pool = list(safe_fallbacks) + [
            (round(box_x + dx, 3), round(box_y + dy, 3)) for dx, dy in wider_offsets
        ]
        for w in unplaced:
            chosen = None
            for candidate in fallback_pool:
                if _is_valid_unused(candidate):
                    chosen = candidate
                    break
            if chosen is None:
                chosen = (round(box_x, 3), round(box_y, 3))
            target_map[w] = chosen
            used.add(chosen)

    return [target_map[w] for w in assigned_workers]


# ==============================================================================
# 6. ROS 2 TOPICS & SERVICES
# ==============================================================================
TOPIC_BOX_DISCOVERED: str = '/box_discovered'
TOPIC_WORKER_STATUS: str = '/worker_status'
TOPIC_BID_REQUEST: str = '/bid_request'
TOPIC_BID_RESPONSE: str = '/bid_response'
TOPIC_TASK_ASSIGNMENT: str = '/task_assignment'
TOPIC_CLOCK: str = '/clock'
SERVICE_DELETE_ENTITY: str = '/world/warehouse/remove'


# ==============================================================================
# 7. STATE & ALGORITHM ENUMERATIONS
# ==============================================================================
class WorkerState:
    EXPLORING: str = 'EXPLORING'
    WAITING: str = 'WAITING'
    BUSY: str = 'BUSY'
    IDLE: str = 'IDLE'


class TaskPhase:
    GATHER: str = 'GATHER'
    DELIVER: str = 'DELIVER'


class AlgorithmMode:
    FCFS: str = 'FCFS'
    AUCTION: str = 'AUCTION'


# Default Execution Parameters
RANDOM_SEED: int = 1
ALGORITHM_MODE: str = AlgorithmMode.FCFS

# ==============================================================================
# 8. CSV EXPERIMENT LOGGING FORMAT (Phase 6 / 7)
# ==============================================================================
CSV_COLUMNS: List[str] = [
    'run_id',
    'algorithm_mode',
    'task_id',
    'box_id',
    'box_type',
    'assigned_workers',
    'discovery_time_sec',
    'gather_complete_time_sec',
    'delivery_complete_time_sec',
    'total_task_duration_sec',
    'coalition_wait_time_sec',
    'total_distance_traveled_m',
    'decision_time_ms',
]


def is_box_position_valid(
    cand_x: float,
    cand_y: float,
    half_size: float,
    placed_boxes: Dict[str, Tuple[float, float, int]],
) -> bool:
    """Validate candidate box coordinates against inter-box, shelf, and outer wall margins."""
    for px, py, _ in placed_boxes.values():
        if math.hypot(cand_x - px, cand_y - py) < MIN_BOX_DISTANCE:
            return False

    if is_point_inside_shelf(cand_x, cand_y, margin=half_size + 0.15):
        return False

    wx_min, wx_max = WAREHOUSE_X_BOUNDS
    wy_min, wy_max = WAREHOUSE_Y_BOUNDS
    wall_margin = half_size + 0.30
    if not (wx_min + wall_margin <= cand_x <= wx_max - wall_margin):
        return False
    if not (wy_min + wall_margin <= cand_y <= wy_max - wall_margin):
        return False

    return True


def get_ground_truth_box_positions(
    seed: int = RANDOM_SEED,
    max_attempts_per_box: int = 1000,
) -> Dict[str, Tuple[float, float, int]]:
    """Compute exact collision-free ground truth positions of all 10 boxes deterministically."""
    rng = random.Random(seed)
    boxes_to_place = [
        ('box_light_1', 1), ('box_light_2', 1), ('box_light_3', 1), ('box_light_4', 1),
        ('box_medium_1', 2), ('box_medium_2', 2), ('box_medium_3', 2), ('box_medium_4', 2),
        ('box_heavy_1', 3), ('box_heavy_2', 3),
    ]
    placed_boxes: Dict[str, Tuple[float, float, int]] = {}
    x_min, x_max = BOX_SPAWN_X_BOUNDS
    for box_name, box_type in boxes_to_place:
        box_info = BOX_SPECS[box_type]
        half_size = box_info['size'] / 2.0
        placed = False
        for _ in range(max_attempts_per_box):
            corridor_y = rng.choice(CORRIDORS_Y)
            dev_y = rng.uniform(-BOX_SPAWN_CORRIDOR_DEVIATION, BOX_SPAWN_CORRIDOR_DEVIATION)
            cand_y = round(corridor_y + dev_y, 3)
            cand_x = round(rng.uniform(x_min, x_max), 3)
            if is_box_position_valid(cand_x, cand_y, half_size, placed_boxes):
                placed_boxes[box_name] = (cand_x, cand_y, box_type)
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"Failed to safely place {box_name} after {max_attempts_per_box} attempts. Random seed: {seed}"
            )
    return placed_boxes


def get_ground_truth_box_yaws(seed: int = RANDOM_SEED) -> Dict[str, float]:
    """Compute deterministic per-box floor yaw angles (radians in [-pi, pi]) for natural placement."""
    rng = random.Random(int(seed) + 10007)
    box_names = (
        'box_light_1', 'box_light_2', 'box_light_3', 'box_light_4',
        'box_medium_1', 'box_medium_2', 'box_medium_3', 'box_medium_4',
        'box_heavy_1', 'box_heavy_2',
    )
    return {name: round(rng.uniform(-math.pi, math.pi), 3) for name in box_names}
