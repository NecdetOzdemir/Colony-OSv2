"""MARVEL (ICRA 2025) Graph Builder & PolicyNet Inference Engine for Colony-OS.

Converts live ROS 2 Fog-of-War OccupancyGrids (-1/0/100) into scale-normalized
MARVEL belief maps (UNKNOWN=127, FREE=255, OCCUPIED=1), extracts frontiers and
36-bin angular frontier distributions, builds a collision-free navigation graph,
and queries the pretrained MARVEL PolicyNet (marmotlab/MARVEL) to select
cooperative (waypoint_x, waypoint_y, heading_rad) exploration goals.
"""

from collections import deque
import heapq
import math
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

from colony_config import config as c
import numpy as np
from scipy import ndimage

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

from colony_worker.marvel.model import PolicyNet

# MARVEL canonical map encoding & training hyperparameters (marmotlab/MARVEL)
MARVEL_FREE: int = 255
MARVEL_OCCUPIED: int = 1
MARVEL_UNKNOWN: int = 127

MARVEL_CELL_SIZE: float = c.MARVEL_CELL_SIZE            # 0.4 m
MARVEL_NODE_RESOLUTION: float = c.MARVEL_NODE_RESOLUTION  # 4.0 m (2.0 m physical)
MARVEL_FRONTIER_CELL_SIZE: float = 2.0 * MARVEL_CELL_SIZE  # 0.8 m
MARVEL_SENSOR_RANGE: float = c.MARVEL_SENSOR_RANGE      # 10.0 m (5.0 m physical)
MARVEL_UTILITY_RANGE: float = 0.9 * MARVEL_SENSOR_RANGE  # 9.0 m
MARVEL_MIN_UTILITY: int = 1                              # marmotlab/MARVEL MIN_UTILITY
# Exact marmotlab/MARVEL parameter.py: 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION = 56.0
MARVEL_UPDATING_MAP_SIZE: float = 4.0 * MARVEL_SENSOR_RANGE + 4.0 * MARVEL_NODE_RESOLUTION
MARVEL_FOV_DEG: float = c.CAMERA_HFOV_DEG               # 120 deg
MARVEL_NUM_ANGLES_BIN: int = c.MARVEL_NUM_ANGLES_BIN    # 36
MARVEL_NUM_HEADING_CANDIDATES: int = c.MARVEL_NUM_HEADING_CANDIDATES  # 3
MARVEL_NODE_INPUT_DIM: int = c.MARVEL_NODE_INPUT_DIM    # 6
MARVEL_EMBEDDING_DIM: int = c.MARVEL_EMBEDDING_DIM      # 128


def ros_occupancy_to_marvel_belief(
    ros_grid: np.ndarray,
    resolution: float,
    origin_x: float,
    origin_y: float,
    scale: float = c.MARVEL_SCALE,
) -> Tuple[np.ndarray, float, float, float]:
    """Convert ROS OccupancyGrid int8 (-1/0/100) into MARVEL uint8 belief map (127/255/1).

    Downsamples cleanly to match MARVEL_CELL_SIZE (0.4 m) under the coordinate scale factor,
    conservatively preserving occupied wall pixels.
    """
    target_world_cell = MARVEL_CELL_SIZE / float(scale)
    factor = max(1, int(round(target_world_cell / float(resolution))))

    h, w = ros_grid.shape
    nh = h // factor
    nw = w // factor
    if nh <= 0 or nw <= 0:
        return (
            np.full((1, 1), MARVEL_UNKNOWN, dtype=np.uint8),
            float(origin_x) * scale,
            float(origin_y) * scale,
            float(resolution) * scale,
        )

    cropped = ros_grid[: nh * factor, : nw * factor]
    if factor > 1:
        blocks = cropped.reshape(nh, factor, nw, factor)
        has_occ = np.any(blocks >= 50, axis=(1, 3))
        has_free = np.any((blocks >= 0) & (blocks < 50), axis=(1, 3))
    else:
        has_occ = cropped >= 50
        has_free = (cropped >= 0) & (cropped < 50)

    belief = np.full((nh, nw), MARVEL_UNKNOWN, dtype=np.uint8)
    belief[has_free] = MARVEL_FREE
    belief[has_occ] = MARVEL_OCCUPIED

    m_origin_x = float(origin_x) * scale
    m_origin_y = float(origin_y) * scale
    m_cell_size = float(resolution) * factor * scale
    return belief, m_origin_x, m_origin_y, m_cell_size


def extract_frontiers_marvel(
    belief: np.ndarray,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    voxel_size: float = MARVEL_FRONTIER_CELL_SIZE,
    min_cluster_cells: int = 3,
) -> np.ndarray:
    """Extract MARVEL frontier coordinates while rejecting wall-backed micro-frontiers.

    Requires FREE cells adjacent to deep UNKNOWN volume (UNKNOWN cells that themselves
    border >= 2 4-connected UNKNOWN cells) and drops tiny 1-2 cell wall-seam specks
    with zero fallback to wall cracks once real room frontiers are explored.
    """
    unknown = (belief == MARVEL_UNKNOWN).astype(np.int16)
    padded = np.pad(unknown, ((1, 1), (1, 1)), mode='constant', constant_values=0)
    unk_4 = padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2]
    unk_neighbors = (
        unk_4 + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:] + padded[:-2, :-2]
    )

    # Deep-unknown filter: an UNKNOWN cell must touch >= 2 4-connected UNKNOWN cells AND
    # must not be a 1-cell-thick shadow sliver sandwiched between a mapped wall and FREE floor.
    occ_pad = np.pad((belief == MARVEL_OCCUPIED), ((1, 1), (1, 1)), mode='constant', constant_values=True)
    free_pad = np.pad((belief == MARVEL_FREE), ((1, 1), (1, 1)), mode='constant', constant_values=False)
    wall_sliver = (
        (occ_pad[:-2, 1:-1] & free_pad[2:, 1:-1])
        | (free_pad[:-2, 1:-1] & occ_pad[2:, 1:-1])
        | (occ_pad[1:-1, :-2] & free_pad[1:-1, 2:])
        | (free_pad[1:-1, :-2] & occ_pad[1:-1, 2:])
    )
    deep_unk = (belief == MARVEL_UNKNOWN) & (unk_4 >= 2) & (~wall_sliver)
    padded_deep = np.pad(deep_unk.astype(np.int16), ((1, 1), (1, 1)), mode='constant', constant_values=0)
    deep_unk_4 = (
        padded_deep[2:, 1:-1] + padded_deep[:-2, 1:-1] + padded_deep[1:-1, 2:] + padded_deep[1:-1, :-2]
    )

    clean_mask = (belief == MARVEL_FREE) & (unk_neighbors >= 2) & (unk_neighbors <= 7) & (deep_unk_4 >= 1)

    mask = clean_mask
    if min_cluster_cells > 1:
        if np.any(clean_mask):
            lbl, n_comp = ndimage.label(clean_mask, structure=np.ones((3, 3), dtype=np.int8))
            if n_comp > 0:
                counts = np.bincount(lbl.ravel())
                counts[0] = 0
                keep = counts >= int(min_cluster_cells)
                mask = keep[lbl]
        else:
            mask = np.zeros_like(clean_mask, dtype=bool)

    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    xs = cols.astype(np.float32) * cell_size + origin_x
    ys = rows.astype(np.float32) * cell_size + origin_y
    pts = np.stack((xs, ys), axis=-1)

    if voxel_size > cell_size * 1.05 and pts.shape[0] > 1:
        vx = np.floor(pts[:, 0] / voxel_size).astype(np.int32)
        vy = np.floor(pts[:, 1] / voxel_size).astype(np.int32)
        buckets: Dict[Tuple[int, int], List[np.ndarray]] = {}
        for idx in range(pts.shape[0]):
            key = (int(vx[idx]), int(vy[idx]))
            buckets.setdefault(key, []).append(pts[idx])
        downsampled = []
        for grp in buckets.values():
            arr = np.asarray(grp, dtype=np.float32)
            center = np.mean(arr, axis=0)
            best = arr[int(np.argmin(np.linalg.norm(arr - center, axis=1)))]
            downsampled.append(best)
        return np.asarray(downsampled, dtype=np.float32)

    return pts


def _line_is_clear(
    belief: np.ndarray,
    c0: int,
    r0: int,
    c1: int,
    r1: int,
    require_free: bool = True,
) -> bool:
    """Fast integer grid ray check between (c0, r0) and (c1, r1)."""
    h, w = belief.shape
    dc = abs(c1 - c0)
    dr = abs(r1 - r0)
    steps = max(dc, dr)
    if steps == 0:
        if 0 <= r0 < h and 0 <= c0 < w:
            val = belief[r0, c0]
            return (val == MARVEL_FREE) if require_free else (val != MARVEL_OCCUPIED)
        return False

    cs = np.rint(np.linspace(c0, c1, steps + 1)).astype(np.int32)
    rs = np.rint(np.linspace(r0, r1, steps + 1)).astype(np.int32)
    if np.any(cs < 0) or np.any(cs >= w) or np.any(rs < 0) or np.any(rs >= h):
        return False

    vals = belief[rs, cs]
    if require_free:
        return bool(np.all(vals == MARVEL_FREE))
    # For frontier visibility rays, disallow crossing occupied walls (allow final frontier cell)
    return bool(np.all(vals[:-1] != MARVEL_OCCUPIED) and np.all(vals[:-1] != MARVEL_UNKNOWN))


def _fov_bins_for_heading(
    heading_deg: float,
    fov_deg: float = MARVEL_FOV_DEG,
    n_bins: int = MARVEL_NUM_ANGLES_BIN,
) -> np.ndarray:
    """Return binary vector of length n_bins covering [heading - fov/2, heading + fov/2]."""
    vec = np.zeros(n_bins, dtype=np.float32)
    center = int(round((heading_deg % 360.0) / 360.0 * n_bins)) % n_bins
    half_bins = max(1, int(round((fov_deg / 360.0) * n_bins / 2.0)))
    for delta in range(-half_bins, half_bins + 1):
        vec[(center + delta) % n_bins] = 1.0
    return vec


class MarvelMultiRobotPlanner:
    """Graph-based MARVEL PolicyNet inference & cooperative multi-robot goal selector."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        scale: float = c.MARVEL_SCALE,
        device: Optional[str] = None,
        edge_hop_radius: float = 2.90,
        mask_peer_fov_frontiers: bool = True,
        fast_guidepost_commute: bool = True,
        utility_prior_weight: float = 0.0,
        guidepost_prior_weight: float = 0.0,
        min_utility: int = MARVEL_MIN_UTILITY,
    ):
        self.scale = float(scale)
        self.edge_hop_radius = float(edge_hop_radius)
        self.mask_peer_fov_frontiers = bool(mask_peer_fov_frontiers)
        self.fast_guidepost_commute = bool(fast_guidepost_commute)
        self.utility_prior_weight = float(utility_prior_weight)
        self.guidepost_prior_weight = float(guidepost_prior_weight)
        self.min_utility = max(0, int(min_utility))
        self.policy_net: Optional[PolicyNet] = None
        self.weights_loaded: bool = False
        self.device_str: str = 'cpu'

        if torch is not None:
            if device is None:
                self.device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
            else:
                self.device_str = device
            self.device = torch.device(self.device_str)
            self.policy_net = PolicyNet(
                MARVEL_NODE_INPUT_DIM, MARVEL_EMBEDDING_DIM, MARVEL_NUM_ANGLES_BIN
            ).to(self.device)
            if checkpoint_path and os.path.isfile(checkpoint_path):
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
                state = ckpt['policy_model'] if isinstance(ckpt, dict) and 'policy_model' in ckpt else ckpt
                self.policy_net.load_state_dict(state)
                self.weights_loaded = True
            self.policy_net.eval()
        else:
            self.device = None

        # Persistent visited-heading memory keyed by snapped MARVEL integer grid coords (gx, gy)
        self.visited_headings: Dict[Tuple[int, int], np.ndarray] = {}
        # Latest graph snapshot for RViz visualization & diagnostics
        self.last_nodes_world: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.last_utilities: np.ndarray = np.empty((0,), dtype=np.float32)
        self.last_frontiers_world: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.last_edges_world: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        self.last_action_probs: Dict[str, float] = {}

    def get_utility_near_world(self, world_x: float, world_y: float, max_dist_m: float = 2.2) -> float:
        """Return latest frontier utility of the graph node closest to (world_x, world_y)."""
        if self.last_nodes_world.shape[0] == 0 or self.last_utilities.shape[0] == 0:
            return 0.0
        dists = np.linalg.norm(
            self.last_nodes_world - np.array([world_x, world_y], dtype=np.float32), axis=1
        )
        idx = int(np.argmin(dists))
        if float(dists[idx]) > max_dist_m:
            return 0.0
        return float(self.last_utilities[idx])

    @staticmethod
    def _snap_key(mx: float, my: float) -> Tuple[int, int]:
        gx = int(round(mx / MARVEL_NODE_RESOLUTION)) * int(round(MARVEL_NODE_RESOLUTION))
        gy = int(round(my / MARVEL_NODE_RESOLUTION)) * int(round(MARVEL_NODE_RESOLUTION))
        return (gx, gy)

    def mark_robot_observation(self, world_x: float, world_y: float, yaw_rad: float) -> None:
        """Record a robot's current camera heading into persistent visited-heading memory."""
        mx = float(world_x) * self.scale
        my = float(world_y) * self.scale
        key = self._snap_key(mx, my)
        deg = math.degrees(yaw_rad) % 360.0
        fov_mask = _fov_bins_for_heading(deg)
        prev = self.visited_headings.get(key)
        if prev is None:
            self.visited_headings[key] = fov_mask
        else:
            self.visited_headings[key] = np.maximum(prev, fov_mask)

    def _build_graph(
        self,
        belief: np.ndarray,
        origin_x: float,
        origin_y: float,
        cell_size: float,
        robot_poses_world: Dict[str, Tuple[float, float, float]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build connected MARVEL node graph, adjacency mask, and frontier features."""
        h, w = belief.shape
        frontiers = extract_frontiers_marvel(belief, origin_x, origin_y, cell_size)
        self.last_frontiers_world = frontiers / self.scale if frontiers.size > 0 else np.empty((0, 2), dtype=np.float32)

        # Wall-safe free mask (erode OCCUPIED by 1 cell = 0.2m world so waypoints stay Nav2-safe)
        occ_dilated = ndimage.binary_dilation(belief == MARVEL_OCCUPIED, iterations=1)
        safe_free = (belief == MARVEL_FREE) & (~occ_dilated)

        # Connected component labeling over FREE cells using scipy (replaces skimage)
        labeled, _ = ndimage.label(belief == MARVEL_FREE, structure=np.ones((3, 3), dtype=np.int8))

        active_components: Set[int] = set()
        for rx, ry, _ in robot_poses_world.values():
            rc = int(round((rx * self.scale - origin_x) / cell_size))
            rr = int(round((ry * self.scale - origin_y) / cell_size))
            if 0 <= rr < h and 0 <= rc < w:
                lbl = int(labeled[rr, rc])
                if lbl > 0:
                    active_components.add(lbl)

        # Sample candidate nodes on MARVEL_NODE_RESOLUTION (4.0m MARVEL = 2.0m world) grid
        max_x = origin_x + (w - 1) * cell_size
        max_y = origin_y + (h - 1) * cell_size
        gx_min = math.ceil(origin_x / MARVEL_NODE_RESOLUTION) * MARVEL_NODE_RESOLUTION
        gx_max = math.floor(max_x / MARVEL_NODE_RESOLUTION) * MARVEL_NODE_RESOLUTION
        gy_min = math.ceil(origin_y / MARVEL_NODE_RESOLUTION) * MARVEL_NODE_RESOLUTION
        gy_max = math.floor(max_y / MARVEL_NODE_RESOLUTION) * MARVEL_NODE_RESOLUTION

        xs = np.arange(gx_min, gx_max + 0.1, MARVEL_NODE_RESOLUTION, dtype=np.float32)
        ys = np.arange(gy_min, gy_max + 0.1, MARVEL_NODE_RESOLUTION, dtype=np.float32)
        node_list: List[Tuple[float, float]] = []
        seen_keys: Set[Tuple[int, int]] = set()

        for x in xs:
            col = int(round((float(x) - origin_x) / cell_size))
            if col < 0 or col >= w:
                continue
            for y in ys:
                row = int(round((float(y) - origin_y) / cell_size))
                if row < 0 or row >= h:
                    continue
                if not safe_free[row, col]:
                    continue
                if active_components and int(labeled[row, col]) not in active_components:
                    continue
                key = (int(round(float(x) * 10)), int(round(float(y) * 10)))
                if key not in seen_keys:
                    seen_keys.add(key)
                    node_list.append((round(float(x), 2), round(float(y), 2)))

        # Guarantee every robot has a nearby anchor node even when the map just started opening
        for rx, ry, _ in robot_poses_world.values():
            mx = round(rx * self.scale, 2)
            my = round(ry * self.scale, 2)
            if not node_list:
                node_list.append((mx, my))
            else:
                arr_tmp = np.asarray(node_list, dtype=np.float32)
                min_d = float(np.min(np.linalg.norm(arr_tmp - np.array([mx, my]), axis=1)))
                if min_d > MARVEL_NODE_RESOLUTION * 1.1:
                    node_list.append((mx, my))

        node_coords = np.asarray(node_list, dtype=np.float32).reshape(-1, 2)
        n_nodes = node_coords.shape[0]

        # Build adjacency mask (0 = connected, 1 = disconnected, matching MARVEL Attention mask)
        adj = np.ones((n_nodes, n_nodes), dtype=np.int32)
        np.fill_diagonal(adj, 0)
        node_cells = np.stack(
            (
                np.rint((node_coords[:, 0] - origin_x) / cell_size).astype(np.int32),
                np.rint((node_coords[:, 1] - origin_y) / cell_size).astype(np.int32),
            ),
            axis=-1,
        )
        max_edge_dist = MARVEL_NODE_RESOLUTION * self.edge_hop_radius
        edges_world: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

        for i in range(n_nodes):
            diffs = node_coords[i + 1:] - node_coords[i]
            dists = np.linalg.norm(diffs, axis=1)
            cand_js = np.nonzero(dists <= max_edge_dist)[0] + (i + 1)
            c0, r0 = int(node_cells[i, 0]), int(node_cells[i, 1])
            for j in cand_js:
                c1, r1 = int(node_cells[j, 0]), int(node_cells[j, 1])
                if _line_is_clear(belief, c0, r0, c1, r1, require_free=True):
                    adj[i, j] = 0
                    adj[j, i] = 0
                    if dists[j - (i + 1)] <= MARVEL_NODE_RESOLUTION * 1.55:
                        edges_world.append((
                            (float(node_coords[i, 0]) / self.scale, float(node_coords[i, 1]) / self.scale),
                            (float(node_coords[j, 0]) / self.scale, float(node_coords[j, 1]) / self.scale),
                        ))

        # Compute per-node frontier distributions, utilities, highest-utility angles, visited headings
        # Exact marmotlab/MARVEL convention: zero-utility (explored) nodes use highest_angle = -360.0 (-1.0 norm)
        frontier_dist = np.zeros((n_nodes, MARVEL_NUM_ANGLES_BIN), dtype=np.float32)
        utility = np.zeros(n_nodes, dtype=np.float32)
        highest_angle = np.full(n_nodes, -360.0, dtype=np.float32)
        headings_visited = np.zeros((n_nodes, MARVEL_NUM_ANGLES_BIN), dtype=np.float32)

        half_fov_bins = int(round((MARVEL_FOV_DEG / 360.0) * MARVEL_NUM_ANGLES_BIN / 2.0))
        bin_deg = 360.0 / MARVEL_NUM_ANGLES_BIN

        if frontiers.shape[0] > 0:
            f_cells = np.stack(
                (
                    np.rint((frontiers[:, 0] - origin_x) / cell_size).astype(np.int32),
                    np.rint((frontiers[:, 1] - origin_y) / cell_size).astype(np.int32),
                ),
                axis=-1,
            )
        else:
            f_cells = np.empty((0, 2), dtype=np.int32)

        for i in range(n_nodes):
            nx, ny = float(node_coords[i, 0]), float(node_coords[i, 1])
            key = self._snap_key(nx, ny)
            if key in self.visited_headings:
                headings_visited[i] = self.visited_headings[key]

            if frontiers.shape[0] == 0:
                continue

            diffs = frontiers - node_coords[i]
            dists = np.linalg.norm(diffs, axis=1)
            near_idxs = np.nonzero(dists <= MARVEL_UTILITY_RANGE)[0]
            if near_idxs.size == 0:
                continue

            c0, r0 = int(node_cells[i, 0]), int(node_cells[i, 1])
            for fi in near_idxs:
                c1, r1 = int(f_cells[fi, 0]), int(f_cells[fi, 1])
                if _line_is_clear(belief, c0, r0, c1, r1, require_free=False):
                    ang_deg = math.degrees(math.atan2(float(diffs[fi, 1]), float(diffs[fi, 0]))) % 360.0
                    b = int(ang_deg / bin_deg) % MARVEL_NUM_ANGLES_BIN
                    frontier_dist[i, b] += 1.0

            u_val = float(np.sum(frontier_dist[i]))
            if u_val <= float(self.min_utility):
                utility[i] = 0.0
                frontier_dist[i, :] = 0.0
                highest_angle[i] = -360.0
            else:
                utility[i] = u_val
                padded_f = np.concatenate((
                    frontier_dist[i, -half_fov_bins:],
                    frontier_dist[i],
                    frontier_dist[i, :half_fov_bins],
                ))
                win_sums = np.array([
                    np.sum(padded_f[k: k + 2 * half_fov_bins + 1])
                    for k in range(MARVEL_NUM_ANGLES_BIN)
                ], dtype=np.float32)
                best_bin = int(np.argmax(win_sums))
                highest_angle[i] = (best_bin * bin_deg) % 360.0

        self.last_nodes_world = node_coords / self.scale
        self.last_utilities = utility.copy()
        self.last_edges_world = edges_world
        return node_coords, adj, utility, highest_angle, frontier_dist, headings_visited, frontiers

    @staticmethod
    def _dijkstra_shortest_path(
        node_coords: np.ndarray,
        adj: np.ndarray,
        start_idx: int,
        target_indices: Sequence[int],
        exclude_start: bool = True,
    ) -> List[int]:
        """Compute shortest graph path from start_idx to nearest distinct target (dist > 0)."""
        targets = {int(t) for t in target_indices if not (exclude_start and int(t) == int(start_idx))}
        if not targets:
            return [start_idx]

        n = node_coords.shape[0]
        dist = [float('inf')] * n
        prev = [-1] * n
        dist[start_idx] = 0.0
        pq: List[Tuple[float, int]] = [(0.0, start_idx)]
        best_target = -1

        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u]:
                continue
            if u in targets:
                best_target = u
                break
            neighbors = np.nonzero(adj[u] == 0)[0]
            for v in neighbors:
                v_int = int(v)
                if v_int == u:
                    continue
                w = float(np.linalg.norm(node_coords[v_int] - node_coords[u]))
                nd = d_u + w
                if nd < dist[v_int]:
                    dist[v_int] = nd
                    prev[v_int] = u
                    heapq.heappush(pq, (nd, v_int))

        if best_target < 0:
            return [start_idx]

        path = []
        cur = best_target
        while cur != -1:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path

    @staticmethod
    def _compute_neighbor_best_headings(
        node_coords: np.ndarray,
        frontier_dist: np.ndarray,
        utility: np.ndarray,
        neighbor_indices: np.ndarray,
        path_indices: List[int],
        adj: np.ndarray,
    ) -> Tuple[np.ndarray, List[List[int]]]:
        """Compute MARVEL top-3 candidate 120-deg heading masks for each neighbor node."""
        n_bins = MARVEL_NUM_ANGLES_BIN
        n_cand = MARVEL_NUM_HEADING_CANDIDATES
        half_fov = int(round((MARVEL_FOV_DEG / 360.0) * n_bins / 2.0))
        bin_deg = 360.0 / n_bins

        best_masks = np.zeros((len(neighbor_indices), n_cand, n_bins), dtype=np.float32)
        best_bin_lists: List[List[int]] = []

        for k_idx, node_idx in enumerate(neighbor_indices):
            ni = int(node_idx)
            if utility[ni] > 0.0:
                fdist = frontier_dist[ni]
                padded = np.concatenate((fdist[-half_fov:], fdist, fdist[:half_fov]))
                sums = np.array(
                    [np.sum(padded[b: b + 2 * half_fov + 1]) for b in range(n_bins)],
                    dtype=np.float32,
                )
                top_bins = [int(b) for b in np.argsort(-sums)[:n_cand]]
            else:
                if len(path_indices) > 1:
                    nxt = path_indices[1]
                    dx = float(node_coords[nxt, 0] - node_coords[ni, 0])
                    dy = float(node_coords[nxt, 1] - node_coords[ni, 1])
                    base_bin = int((math.degrees(math.atan2(dy, dx)) % 360.0) / bin_deg) % n_bins
                    top_bins = [(base_bin + d - n_cand // 2) % n_bins for d in range(n_cand)]
                else:
                    nbrs = [int(v) for v in np.nonzero(adj[ni] == 0)[0] if int(v) != ni]
                    top_bins = []
                    for c_i in range(n_cand):
                        if c_i < len(nbrs):
                            dx = float(node_coords[nbrs[c_i], 0] - node_coords[ni, 0])
                            dy = float(node_coords[nbrs[c_i], 1] - node_coords[ni, 1])
                            b = int((math.degrees(math.atan2(dy, dx)) % 360.0) / bin_deg) % n_bins
                            top_bins.append(b)
                        else:
                            top_bins.append((c_i * (n_bins // n_cand)) % n_bins)

            for c_i, b_idx in enumerate(top_bins):
                for delta in range(-half_fov, half_fov + 1):
                    best_masks[k_idx, c_i, (b_idx + delta) % n_bins] = 1.0
            best_bin_lists.append(top_bins)

        return best_masks, best_bin_lists

    @staticmethod
    def _apply_peer_fov_discount(
        node_coords: np.ndarray,
        target_idx: int,
        eff_frontier_dist: np.ndarray,
        eff_utility: np.ndarray,
        eff_highest_angle: np.ndarray,
        half_fov_bins: int,
        bin_deg: float,
        radius_scale: float = 0.85,
    ) -> None:
        """Discount frontiers near a teammate's target or pose so peers spread into distinct rooms."""
        tx_m, ty_m = float(node_coords[target_idx, 0]), float(node_coords[target_idx, 1])
        d_to_target = np.linalg.norm(node_coords - np.array([tx_m, ty_m]), axis=1)
        disc_radius = MARVEL_UTILITY_RANGE * float(radius_scale)
        near_mask = d_to_target <= disc_radius
        for ni in np.nonzero(near_mask)[0]:
            decay = float(max(0.05, d_to_target[ni] / max(1e-6, disc_radius)))
            eff_frontier_dist[ni] *= decay
            eff_utility[ni] = float(np.sum(eff_frontier_dist[ni]))
            if eff_utility[ni] <= 0.5:
                eff_utility[ni] = 0.0
                eff_frontier_dist[ni, :] = 0.0
                eff_highest_angle[ni] = -360.0
            else:
                padded_f = np.concatenate((
                    eff_frontier_dist[ni, -half_fov_bins:],
                    eff_frontier_dist[ni],
                    eff_frontier_dist[ni, :half_fov_bins],
                ))
                win_sums = np.array([
                    np.sum(padded_f[k: k + 2 * half_fov_bins + 1])
                    for k in range(MARVEL_NUM_ANGLES_BIN)
                ], dtype=np.float32)
                eff_highest_angle[ni] = (int(np.argmax(win_sums)) * bin_deg) % 360.0

    def pick_branch_target_world(
        self,
        robot_pose_world: Tuple[float, float, float],
        reserved_targets_world: Optional[Dict[str, Tuple[float, float, float]]] = None,
        peer_poses_world: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> Optional[Tuple[float, float]]:
        """Select a decisive unexplored frontier branch in world meters to break ties."""
        if self.last_nodes_world.shape[0] == 0 or self.last_utilities.shape[0] == 0:
            return None

        rx, ry, ryaw = float(robot_pose_world[0]), float(robot_pose_world[1]), float(robot_pose_world[2])
        nodes = self.last_nodes_world
        utils = self.last_utilities
        n = min(nodes.shape[0], utils.shape[0])
        if n == 0:
            return None

        dists = np.linalg.norm(nodes[:n] - np.array([rx, ry], dtype=np.float32), axis=1)
        reserved_pts = (
            [np.array([float(v[0]), float(v[1])], dtype=np.float32) for v in reserved_targets_world.values()]
            if reserved_targets_world else []
        )
        if peer_poses_world:
            for px_w, py_w in peer_poses_world:
                reserved_pts.append(np.array([float(px_w), float(py_w)], dtype=np.float32))

        def _collect(min_util: float, min_dist: float, respect_reserved: bool) -> List[int]:
            idxs: List[int] = []
            for idx in range(n):
                if float(utils[idx]) < min_util or float(dists[idx]) < min_dist:
                    continue
                if respect_reserved and any(
                    float(np.linalg.norm(nodes[idx] - rpt)) < 2.0 for rpt in reserved_pts
                ):
                    continue
                idxs.append(idx)
            return idxs

        candidates = (
            _collect(2.0, 1.8, True)
            or _collect(2.0, 1.8, False)
            or _collect(0.5, 0.5, True)
            or _collect(0.5, 0.5, False)
        )
        if not candidates:
            return None

        best_idx = max(
            candidates,
            key=lambda idx: (
                float(utils[idx]) / (1.0 + 0.18 * float(dists[idx]))
            ) * (
                1.0 + 0.20 * max(
                    0.0,
                    math.cos(
                        math.atan2(float(nodes[idx, 1]) - ry, float(nodes[idx, 0]) - rx) - ryaw
                    ),
                )
            ),
        )
        return (float(nodes[best_idx, 0]), float(nodes[best_idx, 1]))

    def plan_for_workers(
        self,
        ros_grid: np.ndarray,
        resolution: float,
        origin_x: float,
        origin_y: float,
        robot_poses_world: Dict[str, Tuple[float, float, float]],
        exploring_workers: Sequence[str],
        greedy: bool = True,
        reserved_targets_world: Optional[Dict[str, Tuple[float, float, float]]] = None,
        avoid_nodes_world: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
        committed_targets_world: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Tuple[float, float, float, float, str]]:
        """Plan cooperative MARVEL (target_x, target_y, target_yaw_rad, utility, mode) per worker."""
        if not exploring_workers or not robot_poses_world:
            return {}

        belief, m_ox, m_oy, m_cell = ros_occupancy_to_marvel_belief(
            ros_grid, resolution, origin_x, origin_y, scale=self.scale
        )
        (
            node_coords,
            adj,
            utility,
            highest_angle,
            frontier_dist,
            headings_visited,
            _frontiers,
        ) = self._build_graph(belief, m_ox, m_oy, m_cell, robot_poses_world)

        n_nodes = node_coords.shape[0]
        if n_nodes == 0:
            return {}

        # Map each known robot to its closest graph node index
        robot_node_idx: Dict[str, int] = {}
        for wid, (rx, ry, _) in robot_poses_world.items():
            pt = np.array([rx * self.scale, ry * self.scale], dtype=np.float32)
            robot_node_idx[wid] = int(np.argmin(np.linalg.norm(node_coords - pt, axis=1)))

        results: Dict[str, Tuple[float, float, float, float, str]] = {}
        self.last_action_probs = {}
        claimed_nodes: Set[int] = set()
        # Working copies of utility / frontier_dist so peer-FoV masking can cooperatively
        # steer subsequent workers toward distinct unexplored rooms.
        eff_utility = utility.copy()
        eff_frontier_dist = frontier_dist.copy()
        eff_highest_angle = highest_angle.copy()
        norm_u = max(1.0, float(int(2.0 * MARVEL_SENSOR_RANGE * math.pi // MARVEL_FRONTIER_CELL_SIZE)))
        norm_f = max(1.0, norm_u / float(MARVEL_NUM_ANGLES_BIN))
        half_fov_bins = int(round((MARVEL_FOV_DEG / 360.0) * MARVEL_NUM_ANGLES_BIN / 2.0))
        bin_deg = 360.0 / MARVEL_NUM_ANGLES_BIN

        # Pre-seed nodes already committed by OTHER workers so newly replanned workers
        # never duplicate an active teammate's destination.
        if reserved_targets_world:
            for rw, (rtx, rty, _) in reserved_targets_world.items():
                if rw in exploring_workers:
                    continue
                pt = np.array([rtx * self.scale, rty * self.scale], dtype=np.float32)
                r_idx = int(np.argmin(np.linalg.norm(node_coords - pt, axis=1)))
                claimed_nodes.add(r_idx)
                if self.mask_peer_fov_frontiers and eff_utility[r_idx] > 0.0:
                    self._apply_peer_fov_discount(
                        node_coords, r_idx, eff_frontier_dist, eff_utility,
                        eff_highest_angle, half_fov_bins, bin_deg,
                        radius_scale=0.85,
                    )
                if self.mask_peer_fov_frontiers and rw in robot_node_idx:
                    p_idx = robot_node_idx[rw]
                    if p_idx != r_idx and eff_utility[p_idx] > 0.0:
                        self._apply_peer_fov_discount(
                            node_coords, p_idx, eff_frontier_dist, eff_utility,
                            eff_highest_angle, half_fov_bins, bin_deg,
                            radius_scale=0.65,
                        )

        for wid in exploring_workers:
            if wid not in robot_node_idx:
                continue
            cur_idx = robot_node_idx[wid]
            neighbors = np.nonzero(adj[cur_idx] == 0)[0]
            if neighbors.size == 0:
                neighbors = np.array([cur_idx], dtype=np.int64)
            # Cap candidate edges to MARVEL K_SIZE=25 closest LOS neighbors
            if neighbors.size > 25:
                nbr_dists = np.linalg.norm(node_coords[neighbors] - node_coords[cur_idx], axis=1)
                neighbors = neighbors[np.argsort(nbr_dists)[:25]]

            utility_nodes = [int(i) for i in np.nonzero(eff_utility > 0.0)[0]]
            if not utility_nodes:
                utility_nodes = [int(i) for i in np.nonzero(utility > 0.0)[0]]

            unclaimed_utility = [u for u in utility_nodes if u not in claimed_nodes]
            # Guide toward substantial high-information frontiers (>=4) before tiny tail corners
            rich_unclaimed = [u for u in unclaimed_utility if eff_utility[u] >= 4.0]
            if rich_unclaimed:
                guide_targets = rich_unclaimed
            elif unclaimed_utility:
                guide_targets = unclaimed_utility
            else:
                guide_targets = utility_nodes
            path_indices = self._dijkstra_shortest_path(
                node_coords, adj, cur_idx, guide_targets, exclude_start=True
            )

            # If all frontiers are cleared (map ~100% open), run least-scanned coverage sweep
            if not utility_nodes:
                best_node, best_yaw = self._select_coverage_sweep_target(
                    cur_idx, node_coords, adj, headings_visited, claimed_nodes
                )
                claimed_nodes.add(best_node)
                wx = float(node_coords[best_node, 0]) / self.scale
                wy = float(node_coords[best_node, 1]) / self.scale
                results[wid] = (wx, wy, best_yaw, 0.0, 'coverage_sweep')
                continue

            # Committed branch override to break two-frontier ping-pong oscillation
            if committed_targets_world and wid in committed_targets_world:
                bx_w, by_w = committed_targets_world[wid]
                b_pt = np.array([float(bx_w) * self.scale, float(by_w) * self.scale], dtype=np.float32)
                commit_idx = int(np.argmin(np.linalg.norm(node_coords - b_pt, axis=1)))
                if eff_utility[commit_idx] > 0.0 and commit_idx != cur_idx:
                    branch_path = self._dijkstra_shortest_path(
                        node_coords, adj, cur_idx, [commit_idx], exclude_start=True
                    )
                    if len(branch_path) > 1:
                        chosen_node = int(branch_path[1])
                        if chosen_node == commit_idx and eff_highest_angle[chosen_node] >= 0.0:
                            chosen_heading_bin = int(
                                round(float(eff_highest_angle[chosen_node]) / bin_deg)
                            ) % MARVEL_NUM_ANGLES_BIN
                        else:
                            dx = float(node_coords[chosen_node, 0] - node_coords[cur_idx, 0])
                            dy = float(node_coords[chosen_node, 1] - node_coords[cur_idx, 1])
                            chosen_heading_bin = int(
                                (math.degrees(math.atan2(dy, dx)) % 360.0) / bin_deg
                            ) % MARVEL_NUM_ANGLES_BIN
                        self.last_action_probs[wid] = 1.0
                        claimed_nodes.add(chosen_node)
                        wx = float(node_coords[chosen_node, 0]) / self.scale
                        wy = float(node_coords[chosen_node, 1]) / self.scale
                        target_yaw = math.radians(chosen_heading_bin * bin_deg)
                        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))
                        results[wid] = (wx, wy, target_yaw, float(eff_utility[chosen_node]), 'branch_commit')
                        if self.mask_peer_fov_frontiers and eff_utility[chosen_node] > 0.0:
                            self._apply_peer_fov_discount(
                                node_coords, chosen_node, eff_frontier_dist, eff_utility,
                                eff_highest_angle, half_fov_bins, bin_deg,
                            )
                        continue

            # Recent-node anti-ping-pong taboo set (disabled automatically inside dead-ends)
            avoid_set: Set[int] = set()
            if avoid_nodes_world and wid in avoid_nodes_world:
                nodes_world = node_coords / self.scale
                for ax, ay in avoid_nodes_world[wid]:
                    a_dists = np.linalg.norm(
                        nodes_world - np.array([float(ax), float(ay)], dtype=np.float32), axis=1
                    )
                    snap_idx = int(np.argmin(a_dists))
                    if float(a_dists[snap_idx]) <= 1.2 and snap_idx != cur_idx:
                        avoid_set.add(snap_idx)
            has_alt_productive_neighbor = any(
                int(ni) != cur_idx
                and int(ni) not in claimed_nodes
                and int(ni) not in avoid_set
                and (
                    eff_utility[int(ni)] > 0.0
                    or (len(path_indices) > 1 and int(ni) == int(path_indices[1]))
                )
                for ni in neighbors
            )
            active_avoid = avoid_set if has_alt_productive_neighbor else set()

            # Build exact MARVEL PolicyNet observation tensors
            guidepost = np.zeros((n_nodes, 1), dtype=np.float32)
            for pidx in path_indices:
                guidepost[pidx, 0] = 1.0

            occupancy = np.zeros((n_nodes, 1), dtype=np.float32)
            for other_w, o_idx in robot_node_idx.items():
                occupancy[o_idx, 0] = -1.0 if other_w == wid else 1.0
            for c_idx in claimed_nodes:
                if c_idx != cur_idx:
                    occupancy[c_idx, 0] = 1.0

            cur_xy = node_coords[cur_idx]
            rel_coords = (node_coords - cur_xy[None, :]) / (MARVEL_UPDATING_MAP_SIZE * 2.0)
            node_inputs_np = np.concatenate(
                (
                    rel_coords,
                    (eff_utility / norm_u).reshape(-1, 1),
                    guidepost,
                    occupancy,
                    (eff_highest_angle / 360.0).reshape(-1, 1),
                ),
                axis=1,
            ).astype(np.float32)

            f_dist_norm = (eff_frontier_dist / norm_f).astype(np.float32)
            nbr_best_masks, nbr_best_bins = self._compute_neighbor_best_headings(
                node_coords, f_dist_norm, eff_utility, neighbors, path_indices, adj
            )

            chosen_node = cur_idx
            chosen_heading_bin = 0
            mode = 'heuristic_fallback'

            if self.policy_net is not None and self.weights_loaded and torch is not None:
                k_size = neighbors.shape[0]
                node_inputs_t = torch.from_numpy(node_inputs_np).unsqueeze(0).to(self.device)
                node_pad_mask = torch.zeros((1, 1, n_nodes), dtype=torch.int16, device=self.device)
                edge_mask_t = torch.from_numpy(adj).unsqueeze(0).to(self.device)
                cur_idx_t = torch.tensor([[[cur_idx]]], dtype=torch.long, device=self.device)
                cur_edge_t = torch.from_numpy(neighbors.astype(np.int64)).reshape(1, k_size, 1).to(self.device)

                edge_pad_mask = torch.zeros((1, 1, k_size), dtype=torch.int16, device=self.device)
                if k_size > 1:
                    self_pos = np.nonzero(neighbors == cur_idx)[0]
                    if self_pos.size > 0:
                        edge_pad_mask[0, 0, int(self_pos[0])] = 1

                fdist_t = torch.from_numpy(f_dist_norm).unsqueeze(0).to(self.device)
                hvis_t = torch.from_numpy(headings_visited).unsqueeze(0).to(self.device)
                nbest_t = torch.from_numpy(nbr_best_masks).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    logp = self.policy_net(
                        node_inputs_t,
                        node_pad_mask,
                        edge_mask_t,
                        cur_idx_t,
                        cur_edge_t,
                        edge_pad_mask,
                        fdist_t,
                        hvis_t,
                        nbest_t,
                    )
                scores = logp.squeeze(0).detach().cpu().numpy()
                probs_nn = np.exp(scores - np.max(scores))
                probs_nn /= max(1e-9, float(np.sum(probs_nn)))

                # Optional prior (disabled by default: 0.0 -> 100% pure PolicyNet control)
                if self.utility_prior_weight > 0.0 or self.guidepost_prior_weight > 0.0:
                    guide_set = set(path_indices[1:3]) if len(path_indices) > 1 else set()
                    # Global normalization (never local max!) so 2-pixel pockets never mimic 40-pixel rooms
                    global_u_scale = max(12.0, float(np.max(eff_utility)))
                    for wp_i, n_idx in enumerate(neighbors):
                        ni = int(n_idx)
                        if ni == cur_idx and k_size > 1:
                            continue
                        u_bonus = self.utility_prior_weight * (float(eff_utility[ni]) / global_u_scale)
                        g_bonus = self.guidepost_prior_weight if ni in guide_set else 0.0
                        base = wp_i * MARVEL_NUM_HEADING_CANDIDATES
                        scores[base: base + MARVEL_NUM_HEADING_CANDIDATES] += (u_bonus + g_bonus)

                if greedy:
                    ranked_actions = np.argsort(-scores)
                else:
                    probs = np.exp(scores - np.max(scores))
                    probs /= np.sum(probs)
                    first = int(np.random.choice(len(scores), p=probs))
                    ranked_actions = [first] + [int(a) for a in np.argsort(-scores) if int(a) != first]

                picked = False
                chosen_act = int(ranked_actions[0])
                for act in ranked_actions:
                    wp_i = int(act) // MARVEL_NUM_HEADING_CANDIDATES
                    h_i = int(act) % MARVEL_NUM_HEADING_CANDIDATES
                    cand_node = int(neighbors[wp_i])
                    if cand_node == cur_idx and k_size > 1:
                        continue
                    if cand_node in active_avoid:
                        continue
                    if cand_node in claimed_nodes and len(neighbors) > len(claimed_nodes) + 1:
                        continue
                    chosen_node = cand_node
                    chosen_heading_bin = int(nbr_best_bins[wp_i][h_i])
                    chosen_act = int(act)
                    picked = True
                    mode = 'marvel_nn'
                    break

                if not picked:
                    best_act = int(ranked_actions[0])
                    wp_i = best_act // MARVEL_NUM_HEADING_CANDIDATES
                    h_i = best_act % MARVEL_NUM_HEADING_CANDIDATES
                    chosen_node = int(neighbors[wp_i])
                    chosen_heading_bin = int(nbr_best_bins[wp_i][h_i])
                    chosen_act = best_act
                    mode = 'marvel_nn'
                self.last_action_probs[wid] = float(probs_nn[chosen_act])
            else:
                chosen_node, chosen_heading_bin = self._heuristic_pick(
                    cur_idx, neighbors, eff_utility, nbr_best_bins, path_indices, claimed_nodes,
                    avoid_nodes=active_avoid,
                )
                mode = 'heuristic_fallback'

            # Fast post-delivery commute: when inside an already-explored dead-zone
            # (zero local utility across immediate neighborhood), advance cleanly along A* guidepost
            if self.fast_guidepost_commute and eff_utility[chosen_node] <= 0.0 and len(path_indices) > 1:
                if float(np.max(eff_utility[neighbors])) <= 0.0:
                    chosen_node = int(path_indices[1])
                    dx = float(node_coords[chosen_node, 0] - node_coords[cur_idx, 0])
                    dy = float(node_coords[chosen_node, 1] - node_coords[cur_idx, 1])
                    chosen_heading_bin = int(
                        (math.degrees(math.atan2(dy, dx)) % 360.0) / bin_deg
                    ) % MARVEL_NUM_ANGLES_BIN
            elif chosen_node == cur_idx and len(path_indices) > 1:
                chosen_node = int(path_indices[1])
                dx = float(node_coords[chosen_node, 0] - node_coords[cur_idx, 0])
                dy = float(node_coords[chosen_node, 1] - node_coords[cur_idx, 1])
                chosen_heading_bin = int(
                    (math.degrees(math.atan2(dy, dx)) % 360.0) / bin_deg
                ) % MARVEL_NUM_ANGLES_BIN

            claimed_nodes.add(chosen_node)
            wx = float(node_coords[chosen_node, 0]) / self.scale
            wy = float(node_coords[chosen_node, 1]) / self.scale
            target_yaw = math.radians(chosen_heading_bin * bin_deg)
            target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))
            results[wid] = (wx, wy, target_yaw, float(eff_utility[chosen_node]), mode)

            # Peer-FoV cooperative frontier discounting: discount frontiers expected to be
            # revealed by this worker's planned node & 120-deg camera cone so peers split rooms
            if self.mask_peer_fov_frontiers and eff_utility[chosen_node] > 0.0:
                self._apply_peer_fov_discount(
                    node_coords, chosen_node, eff_frontier_dist, eff_utility,
                    eff_highest_angle, half_fov_bins, bin_deg,
                )

        return results

    @staticmethod
    def _heuristic_pick(
        cur_idx: int,
        neighbors: np.ndarray,
        utility: np.ndarray,
        nbr_best_bins: List[List[int]],
        path_indices: List[int],
        claimed_nodes: Set[int],
        avoid_nodes: Optional[Set[int]] = None,
    ) -> Tuple[int, int]:
        """Fallback selector maximizing local frontier utility or advancing along guidepost."""
        best_score = -1.0
        best_node = cur_idx
        best_bin = 0
        for k_idx, n_idx in enumerate(neighbors):
            ni = int(n_idx)
            if ni == cur_idx and len(neighbors) > 1:
                continue
            if avoid_nodes and ni in avoid_nodes:
                continue
            penalty = 0.5 if ni in claimed_nodes else 1.0
            score = float(utility[ni]) * penalty
            if score > best_score:
                best_score = score
                best_node = ni
                best_bin = int(nbr_best_bins[k_idx][0])
        if best_score <= 0.0 and len(path_indices) > 1:
            best_node = int(path_indices[1])
            for k_idx, n_idx in enumerate(neighbors):
                if int(n_idx) == best_node:
                    best_bin = int(nbr_best_bins[k_idx][0])
                    break
        return best_node, best_bin

    @staticmethod
    def _select_coverage_sweep_target(
        cur_idx: int,
        node_coords: np.ndarray,
        adj: np.ndarray,
        headings_visited: np.ndarray,
        claimed_nodes: Set[int],
    ) -> Tuple[int, float]:
        """When all map frontiers are open, send robots to least-scanned reachable graph nodes."""
        reachable: Set[int] = {cur_idx}
        q = deque([cur_idx])
        while q:
            u = q.popleft()
            for v in np.nonzero(adj[u] == 0)[0]:
                vi = int(v)
                if vi not in reachable:
                    reachable.add(vi)
                    q.append(vi)

        candidates = [idx for idx in reachable if idx != cur_idx and idx not in claimed_nodes]
        if not candidates:
            candidates = [idx for idx in reachable if idx != cur_idx] or [cur_idx]

        cur_xy = node_coords[cur_idx]
        best_node = min(
            candidates,
            key=lambda idx: (
                float(np.sum(headings_visited[idx])),
                float(np.linalg.norm(node_coords[idx] - cur_xy)),
            ),
        )
        unvisited_bins = np.nonzero(headings_visited[best_node] < 0.5)[0]
        if unvisited_bins.size > 0:
            chosen_bin = int(unvisited_bins[0])
        else:
            chosen_bin = (best_node * 7) % MARVEL_NUM_ANGLES_BIN
        yaw = math.radians(chosen_bin * (360.0 / MARVEL_NUM_ANGLES_BIN))
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        return best_node, yaw
