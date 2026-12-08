"""Colony-OS Central Configuration and Engineering Constants.

Master engineering parameters, 36m x 24m MARVEL dead-end labyrinth exploration arena geometry,
120-degree RGB-D camera perception settings, tolerances, topics, and
algorithm modes for the Queen-Worker multi-robot simulation.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# 1. CORE SYSTEM TOLERANCES & TIMERS
# ==============================================================================
DETECTION_RADIUS: float = 3.0       # meters: Effective radial RGB-D box detection range (inside 4.45m Fog-of-War)
ARRIVAL_TOLERANCE: float = 0.25     # meters: Queen arrival confirmation threshold
AUCTION_TIMEOUT: float = 1.0        # seconds: Time Queen waits for worker bids
IDLE_RESUME_DELAY: float = 1.0      # seconds (K3): IDLE wait before worker resumes EXPLORING
NAV2_GOAL_TOLERANCE: float = 0.22   # meters: Nav2 xy_goal_tolerance (guarantees < 0.25m)
INFLATION_RADIUS: float = 0.35      # meters: Costmap inflation radius (fits 2.7m+ passages)
ROBOT_RADIUS: float = 0.12          # meters: TurtleBot3 Burger circular footprint radius
OFFSET_DISTANCE: float = 0.6        # meters: Nominal rendezvous distance reference
SIMULATION_TIMEOUT: float = 600.0   # seconds (10 min): Max run duration before termination
TOTAL_BOX_COUNT: int = 10           # Total number of boxes to collect in arena

# ==============================================================================
# 1B. CONSTRAINED-FOV RGB-D CAMERA & MARVEL EXPLORATION PARAMETERS
# ==============================================================================
CAMERA_HFOV_DEG: float = 120.0                      # Horizontal FoV matching MARVEL (120 deg)
CAMERA_HFOV_RAD: float = math.radians(120.0)        # 2.0943951 rad
CAMERA_IMAGE_WIDTH: int = 320
CAMERA_IMAGE_HEIGHT: int = 240
CAMERA_MIN_RANGE: float = 0.15                      # meters
CAMERA_MAX_RANGE: float = 5.0                       # meters (maps to 10.0m at MARVEL_SCALE=2.0)
CAMERA_UPDATE_RATE_HZ: float = 8.0

ROBOT_MAX_LINEAR_VEL: float = 0.50                  # m/s (Leader 0.44, Follower catch-up 0.48)
ROBOT_MAX_ANGULAR_VEL: float = 2.0                  # rad/s

FOG_MAP_RESOLUTION: float = 0.10                    # meters/cell for live /map OccupancyGrid
MARVEL_SCALE: float = 2.0                           # World->MARVEL scale (2.0m node -> 4.0m)
MARVEL_CELL_SIZE: float = 0.4                       # MARVEL PolicyNet training cell size
MARVEL_NODE_RESOLUTION: float = 4.0                 # MARVEL PolicyNet training node spacing
MARVEL_SENSOR_RANGE: float = 10.0                   # MARVEL PolicyNet training sensor range
MARVEL_NUM_ANGLES_BIN: int = 36                     # 10-degree heading discretization
MARVEL_NUM_HEADING_CANDIDATES: int = 3
MARVEL_EMBEDDING_DIM: int = 128
MARVEL_NODE_INPUT_DIM: int = 6

# ==============================================================================
# 2. FLEET IDENTIFIERS & STARTING POSITIONS (HOME BASE WEST BAY)
# ==============================================================================
WORKER_IDS: List[str] = ['worker_1', 'worker_2', 'worker_3']

# Start positions: worker_id -> (x, y, theta_rad) facing East into unknown arena
ROBOT_START_POSITIONS: Dict[str, Tuple[float, float, float]] = {
    'worker_1': (-14.0, 2.0, 0.0),
    'worker_2': (-14.0, 0.0, 0.0),
    'worker_3': (-14.0, -2.0, 0.0),
}

# ==============================================================================
# 3. EXPLORATION ARENA GEOMETRY & BOUNDARIES (36m x 24m MARVEL LABYRINTH)
# ==============================================================================
WAREHOUSE_X_BOUNDS: Tuple[float, float] = (-18.0, 18.0)
WAREHOUSE_Y_BOUNDS: Tuple[float, float] = (-12.0, 12.0)
WAREHOUSE_WIDTH: float = 36.0
WAREHOUSE_HEIGHT: float = 24.0
WAREHOUSE_CENTER: Tuple[float, float] = (0.0, 0.0)

# Home Base / Delivery Zone (open Western staging bay)
DELIVERY_ZONE_CENTER: Tuple[float, float] = (-16.0, 0.0)
DELIVERY_ZONE_SIZE: Tuple[float, float] = (2.4, 3.0)
DELIVERY_GOAL: Tuple[float, float] = (-15.0, 0.0)
DELIVERY_COMPLETE_RADIUS: float = 2.6

# Primary East-West exploration avenues (used as fallback reference & tests)
CORRIDORS_Y: List[float] = [10.0, 3.0, -3.0, -10.0]

# 23 Interior Structural Labyrinth Walls (all passages & dead-ends >= 2.7m wide).
# Walls are centered on odd coordinates so 2.0m-spaced MARVEL graph nodes at even
# coordinates remain cleanly unobstructed across every corridor, room, and dead-end.
OBSTACLES: List[Dict] = [
    {
        'id': 'nw_deadend_east',
        'x_bounds': (-11.3, -10.7),
        'y_bounds': (4.7, 12.0),
        'x_center': -11.0,
        'y_center': 8.35,
        'width': 0.6,
        'length': 7.3,
        'thickness': 0.6,
    },
    {
        'id': 'nw_deadend_south',
        'x_bounds': (-18.0, -14.7),
        'y_bounds': (4.7, 5.3),
        'x_center': -16.35,
        'y_center': 5.0,
        'width': 3.3,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'sw_deadend_east',
        'x_bounds': (-11.3, -10.7),
        'y_bounds': (-12.0, -4.7),
        'x_center': -11.0,
        'y_center': -8.35,
        'width': 0.6,
        'length': 7.3,
        'thickness': 0.6,
    },
    {
        'id': 'sw_deadend_north',
        'x_bounds': (-15.3, -10.7),
        'y_bounds': (-5.3, -4.7),
        'x_center': -13.0,
        'y_center': -5.0,
        'width': 4.6,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'west_mid_baffle',
        'x_bounds': (-7.3, -6.7),
        'y_bounds': (-2.3, 2.3),
        'x_center': -7.0,
        'y_center': 0.0,
        'width': 0.6,
        'length': 4.6,
        'thickness': 0.6,
    },
    {
        'id': 'nwc_deadend_east',
        'x_bounds': (-7.3, -6.7),
        'y_bounds': (4.7, 12.0),
        'x_center': -7.0,
        'y_center': 8.35,
        'width': 0.6,
        'length': 7.3,
        'thickness': 0.6,
    },
    {
        'id': 'sc_alley_north',
        'x_bounds': (-10.7, -2.7),
        'y_bounds': (-9.3, -8.7),
        'x_center': -6.7,
        'y_center': -9.0,
        'width': 8.0,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'sc_mid_divider',
        'x_bounds': (-7.3, 1.3),
        'y_bounds': (-5.3, -4.7),
        'x_center': -3.0,
        'y_center': -5.0,
        'width': 8.6,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'hub_center',
        'x_bounds': (-1.2, 1.2),
        'y_bounds': (-1.2, 1.2),
        'x_center': 0.0,
        'y_center': 0.0,
        'width': 2.4,
        'length': 2.4,
        'thickness': 2.4,
    },
    {
        'id': 'nc_corridor_south',
        'x_bounds': (-3.3, 5.3),
        'y_bounds': (4.7, 5.3),
        'x_center': 1.0,
        'y_center': 5.0,
        'width': 8.6,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'nc_room_west',
        'x_bounds': (-3.3, -2.7),
        'y_bounds': (5.3, 9.3),
        'x_center': -3.0,
        'y_center': 7.3,
        'width': 0.6,
        'length': 4.0,
        'thickness': 0.6,
    },
    {
        'id': 'nc_inner_baffle',
        'x_bounds': (0.7, 1.3),
        'y_bounds': (8.7, 12.0),
        'x_center': 1.0,
        'y_center': 10.35,
        'width': 0.6,
        'length': 3.3,
        'thickness': 0.6,
    },
    {
        'id': 'nc_room_east',
        'x_bounds': (4.7, 5.3),
        'y_bounds': (4.7, 12.0),
        'x_center': 5.0,
        'y_center': 8.35,
        'width': 0.6,
        'length': 7.3,
        'thickness': 0.6,
    },
    {
        'id': 'sc_u_west',
        'x_bounds': (0.7, 1.3),
        'y_bounds': (-9.3, -5.3),
        'x_center': 1.0,
        'y_center': -7.3,
        'width': 0.6,
        'length': 4.0,
        'thickness': 0.6,
    },
    {
        'id': 'sc_u_south',
        'x_bounds': (1.3, 4.7),
        'y_bounds': (-9.3, -8.7),
        'x_center': 3.0,
        'y_center': -9.0,
        'width': 3.4,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'sc_u_east',
        'x_bounds': (4.7, 5.3),
        'y_bounds': (-9.3, -1.7),
        'x_center': 5.0,
        'y_center': -5.5,
        'width': 0.6,
        'length': 7.6,
        'thickness': 0.6,
    },
    {
        'id': 'ec_spine_wall',
        'x_bounds': (4.7, 13.3),
        'y_bounds': (0.7, 1.3),
        'x_center': 9.0,
        'y_center': 1.0,
        'width': 8.6,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'ne_finger_east',
        'x_bounds': (8.7, 9.3),
        'y_bounds': (4.7, 12.0),
        'x_center': 9.0,
        'y_center': 8.35,
        'width': 0.6,
        'length': 7.3,
        'thickness': 0.6,
    },
    {
        'id': 'ne_room_west',
        'x_bounds': (12.7, 13.3),
        'y_bounds': (1.3, 8.7),
        'x_center': 13.0,
        'y_center': 5.0,
        'width': 0.6,
        'length': 7.4,
        'thickness': 0.6,
    },
    {
        'id': 'ne_corner_floor',
        'x_bounds': (13.3, 18.0),
        'y_bounds': (4.7, 5.3),
        'x_center': 15.65,
        'y_center': 5.0,
        'width': 4.7,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'se_inner_west',
        'x_bounds': (8.7, 9.3),
        'y_bounds': (-12.0, -2.7),
        'x_center': 9.0,
        'y_center': -7.35,
        'width': 0.6,
        'length': 9.3,
        'thickness': 0.6,
    },
    {
        'id': 'se_upper_wall',
        'x_bounds': (9.3, 15.3),
        'y_bounds': (-3.3, -2.7),
        'x_center': 12.3,
        'y_center': -3.0,
        'width': 6.0,
        'length': 0.6,
        'thickness': 0.6,
    },
    {
        'id': 'se_lower_wall',
        'x_bounds': (9.3, 15.3),
        'y_bounds': (-7.3, -6.7),
        'x_center': 12.3,
        'y_center': -7.0,
        'width': 6.0,
        'length': 0.6,
        'thickness': 0.6,
    },
]

# Backward-compatible alias used by Queen/Worker/Test helpers
SHELVES: List[Dict] = OBSTACLES

# Fallback regional waypoints (used only if MARVEL planner is unavailable)
WORKER_WAYPOINTS: Dict[str, List[Tuple[float, float]]] = {
    'worker_1': [(-14.0, 8.0), (-9.0, 8.0), (3.0, 8.0), (15.5, 8.5)],
    'worker_2': [(-4.0, 3.0), (3.0, 3.0), (15.5, 2.5), (3.0, -3.0)],
    'worker_3': [(-14.0, -8.0), (-6.0, -10.5), (3.0, -7.0), (12.0, -9.5)],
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

# Boxes spawn outside the immediate Home Base bay across rooms, corridors, and dead-ends
BOX_SPAWN_X_BOUNDS: Tuple[float, float] = (-16.6, 16.6)
BOX_SPAWN_Y_BOUNDS: Tuple[float, float] = (-10.8, 10.8)
BOX_SPAWN_CORRIDOR_DEVIATION: float = 0.0   # Full-arena sampling inside open zones
MIN_BOX_DISTANCE: float = 2.5               # Wide separation across 36x24m arena

# ==============================================================================
# 5. TARGET OFFSETS & K5 SAFETY FALLBACK
# ==============================================================================
BASE_OFFSETS: List[Tuple[float, float]] = [
    (-0.55, 0.0),   # 1st robot (West / Lead)
    (0.55, 0.0),    # 2nd robot (East / Follower)
    (0.0, 0.55),    # 3rd robot (North flank)
]


def is_point_inside_obstacle(x: float, y: float, margin: float = 0.28) -> bool:
    """Check if a coordinate penetrates or is dangerously close to any interior obstacle."""
    for obs in OBSTACLES:
        x_min, x_max = obs['x_bounds']
        y_min, y_max = obs['y_bounds']
        if (x_min - margin <= x <= x_max + margin) and (y_min - margin <= y <= y_max + margin):
            return True
    return False


# Backward-compatible alias
is_point_inside_shelf = is_point_inside_obstacle


def is_point_outside_warehouse(x: float, y: float, margin: float = 0.4) -> bool:
    """Check if a coordinate is outside arena interior walls."""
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
    required_robots: int,
) -> List[Tuple[float, float]]:
    """Compute safe collision-free target offset coordinates around a center point."""
    safe_targets: List[Tuple[float, float]] = []

    candidate_directions = [
        (-0.55, 0.0),    # West
        (0.55, 0.0),     # East
        (0.0, 0.55),     # North
        (0.0, -0.55),    # South
        (-0.45, 0.45),   # NW
        (0.45, 0.45),    # NE
        (-0.45, -0.45),  # SW
        (0.45, -0.45),   # SE
        (-1.0, 0.0),     # Far West
        (1.0, 0.0),      # Far East
    ]

    for i in range(required_robots):
        chosen_point = None
        if i < len(BASE_OFFSETS):
            preferred_dx, preferred_dy = BASE_OFFSETS[i]
            cand_x = center_x + preferred_dx
            cand_y = center_y + preferred_dy
            if not is_point_inside_obstacle(cand_x, cand_y) and not is_point_outside_warehouse(cand_x, cand_y):
                candidate = (round(cand_x, 3), round(cand_y, 3))
                if candidate not in safe_targets:
                    chosen_point = candidate

        if chosen_point is None:
            for dx, dy in candidate_directions:
                alt_x = center_x + dx
                alt_y = center_y + dy
                if not is_point_inside_obstacle(alt_x, alt_y) and not is_point_outside_warehouse(alt_x, alt_y):
                    candidate = (round(alt_x, 3), round(alt_y, 3))
                    if candidate not in safe_targets:
                        chosen_point = candidate
                        break

        if chosen_point is None:
            chosen_point = (round(center_x, 3), round(center_y, 3))

        safe_targets.append(chosen_point)

    return safe_targets


def get_safe_delivery_target_offsets(
    center_x: float,
    center_y: float,
    required_robots: int,
) -> List[Tuple[float, float]]:
    """Compute safe collision-free target coordinates in the open Home Base bay."""
    if required_robots == 1:
        return [(round(center_x, 3), round(center_y, 3))]
    if required_robots == 2:
        return [
            (round(center_x, 3), round(center_y - 0.50, 3)),
            (round(center_x, 3), round(center_y + 0.50, 3)),
        ]
    if required_robots == 3:
        return [
            (round(center_x, 3), round(center_y - 0.55, 3)),
            (round(center_x, 3), round(center_y + 0.55, 3)),
            (round(center_x + 0.55, 3), round(center_y, 3)),
        ]
    return get_safe_target_offsets(center_x, center_y, required_robots)


def get_smart_gather_offsets(
    box_x: float,
    box_y: float,
    assigned_workers: List[str],
    worker_poses: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Compute safe GATHER target offsets aligned to each worker's approach direction."""
    n = len(assigned_workers)
    if n <= 1 or not worker_poses:
        return get_safe_target_offsets(box_x, box_y, n)

    target_map: Dict[str, Tuple[float, float]] = {}
    used = set()

    def _is_valid_unused(cand: Tuple[float, float], min_sep: float = 0.72) -> bool:
        cx, cy = cand
        return (
            cand not in used
            and all(math.hypot(cx - ux, cy - uy) >= min_sep for ux, uy in used)
            and not is_point_inside_obstacle(cx, cy)
            and not is_point_outside_warehouse(cx, cy)
        )

    # Primary ring of 8 evenly spaced rendezvous offsets at 0.55 m; backup ring at 0.85 m
    # keeps teammates comfortably separated (>= 0.72 m >= inflated Nav2 clearance) while
    # staying well inside the Queen's GATHER arrival envelope.
    primary_ring = [
        (round(0.55 * math.cos(a), 3), round(0.55 * math.sin(a), 3))
        for a in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4,
                  math.pi, -3 * math.pi / 4, -math.pi / 2, -math.pi / 4)
    ]
    backup_ring = [(-0.85, 0.0), (0.85, 0.0), (0.0, 0.85), (0.0, -0.85)]

    # Assign closest workers first to the unobstructed slot nearest their approach vector
    ordered_workers = sorted(
        assigned_workers,
        key=lambda w: math.hypot(
            worker_poses.get(w, (box_x, box_y))[0] - box_x,
            worker_poses.get(w, (box_x, box_y))[1] - box_y,
        ),
    )

    for w in ordered_workers:
        wx, wy = worker_poses.get(w, (box_x - 1.0, box_y))
        chosen = None
        for ring, min_sep in (
            (primary_ring, 0.72),
            (backup_ring, 0.72),
            (primary_ring, 0.50),
            (backup_ring, 0.50),
            (primary_ring, 0.0),
            (backup_ring, 0.0),
        ):
            candidates = sorted(
                [(round(box_x + dx, 3), round(box_y + dy, 3)) for dx, dy in ring],
                key=lambda pt: math.hypot(pt[0] - wx, pt[1] - wy),
            )
            for cand in candidates:
                if _is_valid_unused(cand, min_sep=min_sep):
                    chosen = cand
                    break
            if chosen is not None:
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
TOPIC_MAP: str = '/map'
TOPIC_FOV_MARKERS: str = '/fov_cones'
TOPIC_MARVEL_MARKERS: str = '/marvel_markers'
TOPIC_EXPLORATION_PROGRESS: str = '/exploration_progress'
TOPIC_EXPLORATION_COMPLETE: str = '/exploration_complete'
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


# Default Execution Parameters (AUCTION recommended for large unknown arena)
RANDOM_SEED: int = 1
ALGORITHM_MODE: str = AlgorithmMode.AUCTION

# ==============================================================================
# 8. CSV EXPERIMENT LOGGING FORMAT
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
    """Validate candidate box coordinates against inter-box, obstacle, and wall margins."""
    for px, py, _ in placed_boxes.values():
        if math.hypot(cand_x - px, cand_y - py) < MIN_BOX_DISTANCE:
            return False

    if is_point_inside_obstacle(cand_x, cand_y, margin=half_size + 0.45):
        return False

    wx_min, wx_max = WAREHOUSE_X_BOUNDS
    wy_min, wy_max = WAREHOUSE_Y_BOUNDS
    wall_margin = half_size + 0.55
    if not (wx_min + wall_margin <= cand_x <= wx_max - wall_margin):
        return False
    if not (wy_min + wall_margin <= cand_y <= wy_max - wall_margin):
        return False

    # Keep boxes out of the immediate Home Base delivery zone
    if math.hypot(cand_x - DELIVERY_GOAL[0], cand_y - DELIVERY_GOAL[1]) < 4.5:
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
    y_min, y_max = BOX_SPAWN_Y_BOUNDS
    for box_name, box_type in boxes_to_place:
        box_info = BOX_SPECS[box_type]
        half_size = box_info['size'] / 2.0
        placed = False
        for _ in range(max_attempts_per_box):
            cand_x = round(rng.uniform(x_min, x_max), 3)
            cand_y = round(rng.uniform(y_min, y_max), 3)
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
    """Compute deterministic per-box floor yaw angles (radians in [-pi, pi])."""
    rng = random.Random(int(seed) + 10007)
    box_names = (
        'box_light_1', 'box_light_2', 'box_light_3', 'box_light_4',
        'box_medium_1', 'box_medium_2', 'box_medium_3', 'box_medium_4',
        'box_heavy_1', 'box_heavy_2',
    )
    return {name: round(rng.uniform(-math.pi, math.pi), 3) for name in box_names}
