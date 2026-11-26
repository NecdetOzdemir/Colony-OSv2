"""Quantitative physics, geometry, and motion-fluidity telemetry checks."""

import bisect
from dataclasses import dataclass
import math
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


WAREHOUSE_X_BOUNDS: Tuple[float, float] = (-7.5, 7.5)
WAREHOUSE_Y_BOUNDS: Tuple[float, float] = (-5.0, 5.0)
SHELVES_AABB: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    ("shelf_1", -2.0, 4.0, 2.7, 3.3, 1.5),
    ("shelf_2", -2.0, 4.0, 0.7, 1.3, 1.5),
    ("shelf_3", -2.0, 4.0, -1.3, -0.7, 1.5),
    ("shelf_4", -2.0, 4.0, -3.3, -2.7, 1.5),
)


@dataclass(frozen=True)
class PoseSample:
    t: float
    x: float
    y: float
    z: float = 0.0
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0


@dataclass(frozen=True)
class OdomSample:
    t: float
    x: float
    y: float
    vx: float
    wz: float


@dataclass(frozen=True)
class CarrySmoothnessReport:
    passed: bool
    sample_count: int
    max_step_xy: float
    max_implied_speed: float
    min_z: float
    violations: Tuple[str, ...]


def quat_to_roll_pitch_yaw(
    qx: float, qy: float, qz: float, qw: float
) -> Tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to Euler (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def signed_distance_to_shelf_aabb(x: float, y: float) -> Tuple[float, str]:
    """Return signed planar distance to nearest shelf AABB (< 0 = inside)."""
    best_dist = float("inf")
    best_id = ""
    for shelf_id, x_min, x_max, y_min, y_max, _ in SHELVES_AABB:
        dx = max(x_min - x, 0.0, x - x_max)
        dy = max(y_min - y, 0.0, y - y_max)
        if dx == 0.0 and dy == 0.0:
            penetration = min(x - x_min, x_max - x, y - y_min, y_max - y)
            sdist = -penetration
        else:
            sdist = math.hypot(dx, dy)
        if sdist < best_dist:
            best_dist = sdist
            best_id = shelf_id
    return best_dist, best_id


def check_warehouse_bounds(
    samples: Iterable[PoseSample], margin: float = 0.0
) -> List[str]:
    """Return violations where any sample is non-finite or outside bounds."""
    violations: List[str] = []
    x_min, x_max = WAREHOUSE_X_BOUNDS
    y_min, y_max = WAREHOUSE_Y_BOUNDS
    for s in samples:
        if not (
            math.isfinite(s.t)
            and math.isfinite(s.x)
            and math.isfinite(s.y)
            and math.isfinite(s.z)
        ):
            violations.append(f"t={s.t}: non-finite pose ({s.x}, {s.y})")
            continue
        if (
            s.x < x_min + margin
            or s.x > x_max - margin
            or s.y < y_min + margin
            or s.y > y_max - margin
        ):
            violations.append(
                f"t={s.t:.2f}: out of warehouse bounds ({s.x:.3f}, {s.y:.3f})"
            )
    return violations


def check_shelf_non_penetration(
    samples: Iterable[PoseSample],
    min_signed_distance: float = 0.0,
    shelf_height: float = 1.5,
) -> List[str]:
    """Verify no pose sample penetrates a shelf AABB while z < shelf_height."""
    violations: List[str] = []
    for s in samples:
        if not (
            math.isfinite(s.t)
            and math.isfinite(s.x)
            and math.isfinite(s.y)
            and math.isfinite(s.z)
        ):
            violations.append(
                f"t={s.t}: non-finite pose ({s.x}, {s.y}, z={s.z})"
            )
            continue
        if s.z >= shelf_height:
            continue
        sdist, shelf_id = signed_distance_to_shelf_aabb(s.x, s.y)
        if sdist < min_signed_distance:
            violations.append(
                f"t={s.t:.2f}: clipped {shelf_id} at ({s.x:.3f}, {s.y:.3f}, "
                f"z={s.z:.3f}), dist={sdist:.3f} < {min_signed_distance}"
            )
    return violations


def check_box_carry_smoothness(
    samples: Sequence[PoseSample],
    deliver_start_time: float,
    completed_time: float,
    max_step_xy: float = 0.20,
    max_implied_speed: float = 1.20,
    min_carry_z: float = 0.25,
    pickup_grace_sec: float = 0.8,
) -> CarrySmoothnessReport:
    """Analyze box pose trajectory during DELIVER for smoothness and Z."""
    if not (
        math.isfinite(deliver_start_time) and math.isfinite(completed_time)
    ):
        return CarrySmoothnessReport(
            passed=False,
            sample_count=0,
            max_step_xy=0.0,
            max_implied_speed=0.0,
            min_z=0.0,
            violations=("Non-finite carry window bounds",),
        )

    non_finite_ts = [s for s in samples if not math.isfinite(s.t)]
    window = [
        s for s in samples
        if math.isfinite(s.t)
        and (deliver_start_time + pickup_grace_sec) <= s.t <= completed_time
    ]
    if len(window) < 2:
        errs = [
            f"Insufficient steady-carry samples ({len(window)}) in "
            f"[{deliver_start_time + pickup_grace_sec:.2f}, "
            f"{completed_time:.2f}]"
        ]
        if non_finite_ts:
            errs.append(
                f"Found {len(non_finite_ts)} non-finite timestamps in samples"
            )
        return CarrySmoothnessReport(
            passed=False,
            sample_count=len(window),
            max_step_xy=0.0,
            max_implied_speed=0.0,
            min_z=min(
                (s.z for s in window if math.isfinite(s.z)), default=0.0
            ),
            violations=tuple(errs),
        )

    violations: List[str] = []
    if non_finite_ts:
        violations.append(
            f"Found {len(non_finite_ts)} non-finite timestamps in samples"
        )

    worst_step = 0.0
    worst_speed = 0.0
    finite_zs = [s.z for s in window if math.isfinite(s.z)]
    min_z = min(finite_zs) if finite_zs else float("nan")

    for s in window:
        if not (
            math.isfinite(s.x) and math.isfinite(s.y) and math.isfinite(s.z)
        ):
            violations.append(
                f"t={s.t:.2f}: non-finite carry pose ({s.x}, {s.y}, {s.z})"
            )
            continue
        if s.z < min_carry_z:
            violations.append(
                f"t={s.t:.2f}: carry z={s.z:.3f}m < {min_carry_z:.2f}m"
            )

    for prev, curr in zip(window, window[1:]):
        if not (
            math.isfinite(prev.x)
            and math.isfinite(prev.y)
            and math.isfinite(curr.x)
            and math.isfinite(curr.y)
        ):
            continue
        dt = curr.t - prev.t
        step_xy = math.hypot(curr.x - prev.x, curr.y - prev.y)
        if step_xy > worst_step:
            worst_step = step_xy
        if step_xy > max_step_xy:
            violations.append(
                f"t={curr.t:.2f}: XY jump {step_xy:.3f}m > {max_step_xy:.2f}m"
            )
        if dt > 1e-3:
            speed = step_xy / dt
            if speed > worst_speed:
                worst_speed = speed
            if speed > max_implied_speed:
                violations.append(
                    f"t={curr.t:.2f}: implied speed {speed:.2f}m/s > "
                    f"{max_implied_speed:.2f}m/s"
                )

    return CarrySmoothnessReport(
        passed=(len(violations) == 0),
        sample_count=len(window),
        max_step_xy=worst_step,
        max_implied_speed=worst_speed,
        min_z=min_z,
        violations=tuple(violations),
    )


def _prepare_sorted_xy(
    series: Sequence[PoseSample],
) -> Tuple[List[PoseSample], List[float], int]:
    """Return (sorted_finite_samples, timestamps, non_finite_count)."""
    finite: List[PoseSample] = []
    non_finite = 0
    for s in series:
        if math.isfinite(s.t) and math.isfinite(s.x) and math.isfinite(s.y):
            finite.append(s)
        else:
            non_finite += 1
    if len(finite) > 1 and any(
        b.t < a.t for a, b in zip(finite, finite[1:])
    ):
        finite.sort(key=lambda s: s.t)
    times = [s.t for s in finite]
    return finite, times, non_finite


def _nearest_sample(
    series: Sequence[PoseSample],
    target_t: float,
    max_skew: float,
    times: Optional[Sequence[float]] = None,
) -> Optional[PoseSample]:
    """Find nearest sample to target_t within max_skew via binary search."""
    if not series or not math.isfinite(target_t):
        return None
    t_list = times if times is not None else [s.t for s in series]
    idx = bisect.bisect_left(t_list, target_t)
    best: Optional[PoseSample] = None
    best_dt = max_skew
    for cand in (idx - 1, idx):
        if 0 <= cand < len(series):
            dt = abs(t_list[cand] - target_t)
            if dt <= best_dt:
                best_dt = dt
                best = series[cand]
    return best


def check_robot_pairwise_distances(
    robot_series: Dict[str, Sequence[PoseSample]],
    min_separation: float = 0.22,
    hard_interpenetration: float = 0.13,
    max_skew: float = 0.15,
) -> Tuple[float, List[str]]:
    """Compute minimum pairwise center distance across all worker pairs."""
    worker_ids = sorted(robot_series.keys())
    if len(worker_ids) < 2:
        return float("inf"), []

    prepared: Dict[str, Tuple[List[PoseSample], List[float]]] = {}
    violations: List[str] = []
    for wid in worker_ids:
        finite, times, non_finite = _prepare_sorted_xy(robot_series[wid])
        if non_finite:
            violations.append(
                f"{wid}: {non_finite} non-finite pose sample(s)"
            )
        prepared[wid] = (finite, times)

    min_dist = float("inf")
    for i in range(len(worker_ids)):
        wid_a = worker_ids[i]
        series_a, _times_a = prepared[wid_a]
        if not series_a:
            continue
        for j in range(i + 1, len(worker_ids)):
            wid_b = worker_ids[j]
            series_b, times_b = prepared[wid_b]
            if not series_b:
                continue
            for sample_a in series_a:
                match = _nearest_sample(
                    series_b, sample_a.t, max_skew, times=times_b
                )
                if match is None:
                    continue
                dist = math.hypot(
                    sample_a.x - match.x, sample_a.y - match.y
                )
                if dist < min_dist:
                    min_dist = dist
                if dist < hard_interpenetration:
                    violations.append(
                        f"t={sample_a.t:.2f}: hard collision {wid_a}-"
                        f"{wid_b} dist={dist:.3f}m < {hard_interpenetration}"
                    )
                elif dist < min_separation:
                    violations.append(
                        f"t={sample_a.t:.2f}: overlap {wid_a}-{wid_b} "
                        f"dist={dist:.3f}m < {min_separation}"
                    )
    return min_dist, violations


def check_tandem_carry_separation(
    robot_series: Dict[str, Sequence[PoseSample]],
    carrier_ids: Sequence[str],
    deliver_start_time: float,
    completed_time: float,
    min_separation: float = 0.22,
    max_carry_distance: float = 1.10,
    pickup_grace_sec: float = 1.0,
    max_skew: float = 0.20,
) -> List[str]:
    """Verify multi-robot coalition stays cohesive without colliding."""
    if len(carrier_ids) < 2:
        return []
    if not (
        math.isfinite(deliver_start_time) and math.isfinite(completed_time)
    ):
        return ["Non-finite tandem carry window bounds"]

    t_lo = deliver_start_time + pickup_grace_sec
    violations: List[str] = []
    prepared: Dict[str, Tuple[List[PoseSample], List[float]]] = {}
    for wid in carrier_ids:
        raw = robot_series.get(wid, ())
        win = []
        for s in raw:
            if not math.isfinite(s.t):
                violations.append(f"{wid}: non-finite timestamp in carry")
                continue
            if t_lo <= s.t <= completed_time:
                win.append(s)
        finite, times, non_finite = _prepare_sorted_xy(win)
        if non_finite:
            violations.append(
                f"{wid}: {non_finite} non-finite pose sample(s) during carry"
            )
        prepared[wid] = (finite, times)

    for i in range(len(carrier_ids)):
        wid_a = carrier_ids[i]
        series_a, _times_a = prepared.get(wid_a, ([], []))
        if not series_a:
            continue
        for j in range(i + 1, len(carrier_ids)):
            wid_b = carrier_ids[j]
            series_b, times_b = prepared.get(wid_b, ([], []))
            if not series_b:
                continue
            for ref_sample in series_a:
                match = _nearest_sample(
                    series_b, ref_sample.t, max_skew, times=times_b
                )
                if match is None:
                    continue
                dist = math.hypot(
                    ref_sample.x - match.x, ref_sample.y - match.y
                )
                if dist < min_separation:
                    violations.append(
                        f"t={ref_sample.t:.2f}: tandem {wid_a}-{wid_b} "
                        f"too close ({dist:.3f}m < {min_separation})"
                    )
                elif dist > max_carry_distance:
                    violations.append(
                        f"t={ref_sample.t:.2f}: tandem {wid_a}-{wid_b} "
                        f"too far ({dist:.3f}m > {max_carry_distance})"
                    )
    return violations


def check_amcl_vs_gazebo_accuracy(
    amcl_series: Sequence[PoseSample],
    gz_series: Sequence[PoseSample],
    max_median_err: float = 0.25,
    max_peak_err: float = 0.60,
    max_skew: float = 0.25,
) -> Tuple[float, float, List[str]]:
    """Compare AMCL poses against Gazebo ground-truth poses."""
    violations: List[str] = []
    amcl_finite, _amcl_times, amcl_bad = _prepare_sorted_xy(amcl_series)
    gz_finite, gz_times, gz_bad = _prepare_sorted_xy(gz_series)
    if amcl_bad:
        violations.append(f"AMCL has {amcl_bad} non-finite pose sample(s)")
    if gz_bad:
        violations.append(f"Gazebo has {gz_bad} non-finite pose sample(s)")

    errors: List[float] = []
    for amcl_s in amcl_finite:
        gz_s = _nearest_sample(gz_finite, amcl_s.t, max_skew, times=gz_times)
        if gz_s is None:
            continue
        errors.append(math.hypot(amcl_s.x - gz_s.x, amcl_s.y - gz_s.y))

    if not errors:
        violations.append("No time-aligned AMCL/GZ samples")
        return float("inf"), float("inf"), violations

    median_err = statistics.median(errors)
    peak_err = max(errors)
    if median_err > max_median_err:
        violations.append(
            f"AMCL median error {median_err:.3f}m > {max_median_err:.3f}m"
        )
    if peak_err > max_peak_err:
        violations.append(
            f"AMCL peak error {peak_err:.3f}m > {max_peak_err:.3f}m"
        )
    return median_err, peak_err, violations


def check_no_sustained_oscillation(
    odom_series: Sequence[OdomSample],
    window_sec: float = 4.0,
    min_sign_flips: int = 8,
    max_net_displacement: float = 0.08,
    wz_threshold: float = 0.25,
) -> List[str]:
    """Detect sustained angular sign-flipping without forward progress."""
    violations: List[str] = []
    finite_odom: List[OdomSample] = []
    for s in odom_series:
        if (
            math.isfinite(s.t)
            and math.isfinite(s.x)
            and math.isfinite(s.y)
            and math.isfinite(s.vx)
            and math.isfinite(s.wz)
        ):
            finite_odom.append(s)
        else:
            violations.append(f"t={s.t}: non-finite odom sample")

    if len(finite_odom) < min_sign_flips:
        return violations

    n = len(finite_odom)
    start_idx = 0
    for end_idx in range(n):
        while (
            start_idx < end_idx
            and (finite_odom[end_idx].t - finite_odom[start_idx].t)
            > window_sec
        ):
            start_idx += 1
        win = finite_odom[start_idx:end_idx + 1]
        if len(win) < min_sign_flips:
            continue
        if (win[-1].t - win[0].t) < (window_sec * 0.75):
            continue
        net_disp = math.hypot(win[-1].x - win[0].x, win[-1].y - win[0].y)
        if net_disp > max_net_displacement:
            continue
        flips = 0
        prev_sign = 0
        for s in win:
            if abs(s.wz) < wz_threshold:
                continue
            sign = 1 if s.wz > 0 else -1
            if prev_sign != 0 and sign != prev_sign:
                flips += 1
            prev_sign = sign
        if flips >= min_sign_flips:
            violations.append(
                f"t=[{win[0].t:.2f}, {win[-1].t:.2f}]: {flips} angular "
                f"sign flips with net_disp={net_disp:.3f}m"
            )
            start_idx = end_idx
    return violations


def check_uprightness(
    samples: Iterable[PoseSample], max_tilt_rad: float = 0.15
) -> List[str]:
    """Verify robot roll and pitch remain below tipping threshold."""
    violations: List[str] = []
    for s in samples:
        if not (
            math.isfinite(s.t)
            and math.isfinite(s.qx)
            and math.isfinite(s.qy)
            and math.isfinite(s.qz)
            and math.isfinite(s.qw)
        ):
            violations.append(
                f"t={s.t}: non-finite orientation "
                f"({s.qx}, {s.qy}, {s.qz}, {s.qw})"
            )
            continue
        norm_sq = s.qx * s.qx + s.qy * s.qy + s.qz * s.qz + s.qw * s.qw
        if norm_sq <= 1e-12:
            violations.append(f"t={s.t:.2f}: degenerate zero quaternion")
            continue
        roll, pitch, _ = quat_to_roll_pitch_yaw(s.qx, s.qy, s.qz, s.qw)
        if not (math.isfinite(roll) and math.isfinite(pitch)):
            violations.append(f"t={s.t:.2f}: non-finite roll/pitch")
            continue
        if abs(roll) >= max_tilt_rad or abs(pitch) >= max_tilt_rad:
            violations.append(
                f"t={s.t:.2f}: excessive tilt roll={roll:.3f}, "
                f"pitch={pitch:.3f} >= {max_tilt_rad}"
            )
    return violations
