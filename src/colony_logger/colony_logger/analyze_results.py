#!/usr/bin/env python3
"""Statistical comparison and thesis figure generator for Colony-OSv2 (Phase 7)."""

import argparse
import glob
import json
import math
import os
import re
import warnings
from typing import Dict, List, Optional, Tuple

from colony_config import config as c
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402


MODE_COLORS: Dict[str, str] = {
    'FCFS': '#D95F02',
    'AUCTION': '#1B9E77',
}
BOX_TYPE_LABELS: Dict[int, str] = {
    1: 'Box-1 Light (5 kg)',
    2: 'Box-2 Medium (15 kg)',
    3: 'Box-3 Heavy (30 kg)',
}
WORKER_STATES: Tuple[str, ...] = (
    c.WorkerState.EXPLORING,
    c.WorkerState.BUSY,
    c.WorkerState.WAITING,
    c.WorkerState.IDLE,
)
STATE_COLORS: Dict[str, str] = {
    c.WorkerState.EXPLORING: '#2B8CBE',
    c.WorkerState.BUSY: '#1B9E77',
    c.WorkerState.WAITING: '#E6AB02',
    c.WorkerState.IDLE: '#969696',
}


def _extract_seed_from_run_id(run_id: str) -> Optional[int]:
    match = re.search(r'seed[_-]?(\d+)', str(run_id), flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _get_mode_color(mode: str, idx: int) -> str:
    if mode in MODE_COLORS:
        return MODE_COLORS[mode]
    fallback = ['#386CB0', '#7570B3', '#E7298A', '#66A61E']
    return fallback[idx % len(fallback)]


def _safe_float(val, default: float = np.nan) -> float:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def load_experiment_data(results_dir: str) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Load valid 13-column per-run task CSVs and companion *_summary.json files."""
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f'Results directory not found: {results_dir}')

    csv_paths = sorted(glob.glob(os.path.join(results_dir, '*.csv')))
    task_frames: List[pd.DataFrame] = []
    summaries: Dict[str, dict] = {}

    for json_path in sorted(glob.glob(os.path.join(results_dir, '*_summary.json'))):
        try:
            with open(json_path, 'r', encoding='utf-8') as fh:
                summary = json.load(fh)
            rid = str(summary.get('run_id', '')).strip()
            if rid:
                summaries[rid] = summary
        except Exception:
            continue

    for csv_path in csv_paths:
        base = os.path.basename(csv_path)
        if base in ('summary_metrics.csv', 'box_type_breakdown.csv', 'paired_seeds.csv'):
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if list(df.columns) != list(c.CSV_COLUMNS):
            continue
        if df.empty:
            continue
        task_frames.append(df)

    if not task_frames:
        raise ValueError(f'No valid 13-column Colony-OS experiment CSVs found in {results_dir}')

    tasks_df = pd.concat(task_frames, ignore_index=True)
    numeric_cols = [
        'box_type',
        'discovery_time_sec',
        'gather_complete_time_sec',
        'delivery_complete_time_sec',
        'total_task_duration_sec',
        'coalition_wait_time_sec',
        'total_distance_traveled_m',
        'decision_time_ms',
    ]
    for col in numeric_cols:
        tasks_df[col] = pd.to_numeric(tasks_df[col], errors='coerce')
    tasks_df['algorithm_mode'] = tasks_df['algorithm_mode'].astype(str).str.upper()
    tasks_df['run_id'] = tasks_df['run_id'].astype(str)
    return tasks_df, summaries


def compute_enriched_tables(
    tasks_df: pd.DataFrame,
    summaries: Dict[str, dict],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-task Deadhead Ratio and per-run summary DataFrames."""
    df = tasks_df.copy()
    gt_cache: Dict[int, Dict[str, Tuple[float, float, int]]] = {}

    straight_dists: List[float] = []
    worker_counts: List[int] = []
    deadheads: List[float] = []
    seeds: List[int] = []

    for row in df.itertuples(index=False):
        rid = str(row.run_id)
        summary = summaries.get(rid, {})
        seed = summary.get('random_seed')
        if seed is None:
            seed = _extract_seed_from_run_id(rid)
        seed_int = int(c.RANDOM_SEED if seed is None else seed)
        seeds.append(seed_int)

        bx = None
        by = None
        box_positions = summary.get('box_positions', {}) if isinstance(summary, dict) else {}
        if row.box_id in box_positions:
            bx = _safe_float(box_positions[row.box_id].get('x'))
            by = _safe_float(box_positions[row.box_id].get('y'))
            if math.isnan(bx) or math.isnan(by):
                bx = None
                by = None

        if bx is None or by is None:
            if seed_int not in gt_cache:
                try:
                    gt_cache[seed_int] = c.get_ground_truth_box_positions(seed_int)
                except Exception:
                    gt_cache[seed_int] = {}
            gt_pos = gt_cache[seed_int].get(row.box_id)
            if gt_pos is not None:
                bx, by = float(gt_pos[0]), float(gt_pos[1])

        if bx is None or by is None:
            straight = np.nan
        else:
            straight = math.hypot(bx - c.DELIVERY_GOAL[0], by - c.DELIVERY_GOAL[1])
        straight_dists.append(straight)

        assigned_str = '' if pd.isna(row.assigned_workers) else str(row.assigned_workers)
        workers_list = [w for w in assigned_str.split(';') if w.strip()]
        if workers_list:
            n_workers = len(workers_list)
        elif pd.notna(row.box_type) and int(row.box_type) in c.BOX_SPECS:
            n_workers = int(c.BOX_SPECS[int(row.box_type)]['workers'])
        else:
            n_workers = 1
        worker_counts.append(n_workers)

        dist = _safe_float(row.total_distance_traveled_m)
        if math.isnan(straight) or math.isnan(dist) or dist <= 1e-6:
            deadheads.append(np.nan)
        else:
            raw_dh = (dist - straight * n_workers) / max(dist, 1e-6)
            deadheads.append(float(np.clip(raw_dh, 0.0, 1.0)))

    df['random_seed'] = seeds
    df['straight_line_dist_m'] = straight_dists
    df['coalition_size'] = worker_counts
    df['deadhead_ratio'] = deadheads

    run_rows: List[Dict[str, object]] = []
    for rid, group in df.groupby('run_id', sort=False):
        mode = str(group['algorithm_mode'].iloc[0]).upper()
        summary = summaries.get(rid, {})
        seed = summary.get('random_seed')
        if seed is None:
            seed = int(group['random_seed'].iloc[0])

        delivered_df = group.dropna(subset=['delivery_complete_time_sec'])
        delivered_count = int(summary.get('boxes_delivered', len(delivered_df)))

        makespan = _safe_float(summary.get('mission_makespan_sec'))
        if math.isnan(makespan):
            t_min = _safe_float(group['discovery_time_sec'].min(), 0.0)
            t_max = _safe_float(delivered_df['delivery_complete_time_sec'].max(), t_min)
            makespan = max(0.0, t_max - t_min)

        fleet_dist = _safe_float(summary.get('fleet_total_distance_m'))
        if math.isnan(fleet_dist):
            fleet_dist = float(group['total_distance_traveled_m'].sum(skipna=True))

        throughput = (
            float(delivered_count) / (makespan / 60.0) if makespan > 1e-3 else 0.0
        )

        milestones = summary.get('coverage_milestones_sec', {}) if isinstance(summary, dict) else {}
        cov_pct = _safe_float(summary.get('final_coverage_pct'))
        expl_done_t = _safe_float(summary.get('exploration_complete_time_sec'))
        parked_t = _safe_float(summary.get('all_parked_home_time_sec'))
        all_deliv_t = _safe_float(summary.get('all_boxes_delivered_time_sec'))

        run_rows.append({
            'run_id': rid,
            'algorithm_mode': mode,
            'random_seed': int(seed),
            'boxes_delivered': delivered_count,
            'mission_makespan_sec': round(makespan, 3),
            'throughput_boxes_per_min': round(throughput, 4),
            'fleet_total_distance_m': round(fleet_dist, 3),
            'mean_task_duration_sec': round(_safe_float(group['total_task_duration_sec'].mean()), 3),
            'mean_coalition_wait_sec': round(_safe_float(group['coalition_wait_time_sec'].mean()), 3),
            'mean_task_distance_m': round(_safe_float(group['total_distance_traveled_m'].mean()), 3),
            'mean_decision_time_ms': round(_safe_float(group['decision_time_ms'].mean()), 3),
            'mean_deadhead_ratio': round(_safe_float(group['deadhead_ratio'].mean()), 4),
            'final_coverage_pct': round(cov_pct, 2) if not math.isnan(cov_pct) else np.nan,
            'coverage_85_sec': _safe_float(milestones.get('85')),
            'coverage_95_sec': _safe_float(milestones.get('95')),
            'all_boxes_delivered_time_sec': all_deliv_t,
            'exploration_complete_time_sec': expl_done_t,
            'all_parked_home_time_sec': parked_t,
        })

    runs_df = pd.DataFrame(run_rows).sort_values(['random_seed', 'algorithm_mode']).reset_index(drop=True)
    return df, runs_df


def compute_paired_stats(runs_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute mode-level summary statistics and paired FCFS vs AUCTION comparisons."""
    mode_metrics = [
        ('total_task_duration_sec_proxy', 'mean_task_duration_sec', 'Task Duration (s)'),
        ('coalition_wait_sec', 'mean_coalition_wait_sec', 'Coalition Wait (s)'),
        ('task_distance_m', 'mean_task_distance_m', 'Task Distance (m)'),
        ('fleet_total_distance_m', 'fleet_total_distance_m', 'Fleet Total Distance (m)'),
        ('deadhead_ratio', 'mean_deadhead_ratio', 'Deadhead Ratio'),
        ('decision_time_ms', 'mean_decision_time_ms', 'Decision Time (ms)'),
        ('throughput_boxes_per_min', 'throughput_boxes_per_min', 'Throughput (boxes/min)'),
        ('mission_makespan_sec', 'mission_makespan_sec', 'Mission Makespan (s)'),
        ('final_coverage_pct', 'final_coverage_pct', 'Final Coverage (%)'),
        ('exploration_complete_time_sec', 'exploration_complete_time_sec', 'Exploration Complete (s)'),
        ('all_parked_home_time_sec', 'all_parked_home_time_sec', 'All Parked Home (s)'),
    ]

    modes = sorted(runs_df['algorithm_mode'].unique().tolist())
    summary_rows: List[Dict[str, object]] = []
    for _, col, label in mode_metrics:
        row: Dict[str, object] = {'metric': col, 'label': label}
        for mode in modes:
            vals = runs_df.loc[runs_df['algorithm_mode'] == mode, col].dropna()
            if len(vals) > 0:
                mean_v = float(vals.mean())
                std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f'{mode}_mean'] = round(mean_v, 4)
                row[f'{mode}_std'] = round(std_v, 4)
                row[f'{mode}_median'] = round(float(vals.median()), 4)
            else:
                row[f'{mode}_mean'] = np.nan
                row[f'{mode}_std'] = np.nan
                row[f'{mode}_median'] = np.nan

        if 'FCFS' in modes and 'AUCTION' in modes:
            fcfs_pivot = runs_df[runs_df['algorithm_mode'] == 'FCFS'].set_index('random_seed')[col]
            auc_pivot = runs_df[runs_df['algorithm_mode'] == 'AUCTION'].set_index('random_seed')[col]
            paired = pd.concat([fcfs_pivot.rename('FCFS'), auc_pivot.rename('AUCTION')], axis=1).dropna()
            fcfs_mean = row.get('FCFS_mean', np.nan)
            auc_mean = row.get('AUCTION_mean', np.nan)
            if pd.notna(fcfs_mean) and pd.notna(auc_mean) and abs(float(fcfs_mean)) > 1e-9:
                row['auction_vs_fcfs_pct'] = round(
                    100.0 * (float(auc_mean) - float(fcfs_mean)) / abs(float(fcfs_mean)), 2
                )
            else:
                row['auction_vs_fcfs_pct'] = np.nan

            row['paired_n'] = int(len(paired))
            if len(paired) >= 2:
                diff = paired['AUCTION'] - paired['FCFS']
                if np.allclose(diff.values, 0.0):
                    row['ttest_p'] = 1.0
                    row['wilcoxon_p'] = 1.0
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        _, p_t = stats.ttest_rel(paired['AUCTION'], paired['FCFS'])
                        row['ttest_p'] = round(float(p_t), 4) if pd.notna(p_t) else np.nan
                        try:
                            _, p_w = stats.wilcoxon(paired['AUCTION'], paired['FCFS'])
                            row['wilcoxon_p'] = round(float(p_w), 4) if pd.notna(p_w) else np.nan
                        except ValueError:
                            row['wilcoxon_p'] = np.nan
            else:
                row['ttest_p'] = np.nan
                row['wilcoxon_p'] = np.nan
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    paired_cols = [
        'boxes_delivered',
        'mission_makespan_sec',
        'fleet_total_distance_m',
        'mean_task_duration_sec',
        'mean_coalition_wait_sec',
        'mean_deadhead_ratio',
        'throughput_boxes_per_min',
        'final_coverage_pct',
    ]
    paired_df = runs_df.pivot_table(
        index='random_seed',
        columns='algorithm_mode',
        values=paired_cols,
        aggfunc='mean',
    )
    paired_df.columns = [f'{col}_{mode}' for col, mode in paired_df.columns]
    paired_df = paired_df.reset_index().sort_values('random_seed').reset_index(drop=True)
    return summary_df, paired_df


def compute_box_type_breakdown(tasks_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-algorithm and per-box-type mean ± std metrics."""
    rows: List[Dict[str, object]] = []
    metrics = [
        'total_task_duration_sec',
        'coalition_wait_time_sec',
        'total_distance_traveled_m',
        'deadhead_ratio',
        'decision_time_ms',
    ]
    for box_type in sorted(tasks_df['box_type'].dropna().astype(int).unique().tolist()):
        for mode in sorted(tasks_df['algorithm_mode'].unique().tolist()):
            sub = tasks_df[(tasks_df['box_type'] == box_type) & (tasks_df['algorithm_mode'] == mode)]
            if sub.empty:
                continue
            item: Dict[str, object] = {
                'box_type': int(box_type),
                'box_label': BOX_TYPE_LABELS.get(int(box_type), f'Box-{int(box_type)}'),
                'algorithm_mode': mode,
                'count': int(len(sub)),
            }
            for col in metrics:
                vals = sub[col].dropna()
                item[f'{col}_mean'] = round(float(vals.mean()), 4) if len(vals) > 0 else np.nan
                item[f'{col}_std'] = (
                    round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0
                )
            rows.append(item)
    return pd.DataFrame(rows)


def _style_axis(ax) -> None:
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _plot_fig1_task_metrics(tasks_df: pd.DataFrame, out_path: str) -> None:
    modes = sorted(tasks_df['algorithm_mode'].unique().tolist())
    panels = [
        ('total_task_duration_sec', 'Task Duration (s)', 's'),
        ('coalition_wait_time_sec', 'Coalition Wait Time (s)', 's'),
        ('total_distance_traveled_m', 'Task Distance Traveled (m)', 'm'),
        ('decision_time_ms', 'Pure Decision Latency (ms)', 'ms'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (col, title, unit) in zip(axes.flat, panels):
        means = []
        stds = []
        colors = []
        for idx, mode in enumerate(modes):
            vals = tasks_df.loc[tasks_df['algorithm_mode'] == mode, col].dropna()
            means.append(float(vals.mean()) if len(vals) > 0 else 0.0)
            stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            colors.append(_get_mode_color(mode, idx))

        x = np.arange(len(modes))
        bars = ax.bar(x, means, yerr=stds, capsize=5, width=0.5, color=colors, edgecolor='#222222')
        ax.set_xticks(x)
        ax.set_xticklabels(modes, fontweight='bold')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(unit)
        max_top = max([m + s for m, s in zip(means, stds)] + [1.0])
        ax.set_ylim(0.0, max_top * 1.18)
        _style_axis(ax)
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + s + max_top * 0.03,
                f'{m:.2f}',
                ha='center',
                va='bottom',
                fontsize=9,
                fontweight='bold',
            )

    fig.suptitle('Colony-OS Task Performance Comparison (Mean ± Std)', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig2_deadhead_ratio(breakdown_df: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    if breakdown_df.empty:
        ax.text(0.5, 0.5, 'No task rows available', ha='center', va='center')
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return

    box_types = sorted(breakdown_df['box_type'].unique().tolist())
    modes = sorted(breakdown_df['algorithm_mode'].unique().tolist())
    x = np.arange(len(box_types))
    width = 0.72 / max(1, len(modes))

    max_top = 0.0
    for idx, mode in enumerate(modes):
        means = []
        stds = []
        for bt in box_types:
            sub = breakdown_df[(breakdown_df['box_type'] == bt) & (breakdown_df['algorithm_mode'] == mode)]
            if sub.empty or pd.isna(sub['deadhead_ratio_mean'].iloc[0]):
                means.append(0.0)
                stds.append(0.0)
            else:
                means.append(float(sub['deadhead_ratio_mean'].iloc[0]))
                stds.append(float(sub['deadhead_ratio_std'].iloc[0]))
        max_top = max([max_top] + [m + s for m, s in zip(means, stds)])
        offset = (idx - (len(modes) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            yerr=stds,
            capsize=4,
            width=width * 0.9,
            label=mode,
            color=_get_mode_color(mode, idx),
            edgecolor='#222222',
        )
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + s + 0.015,
                f'{m:.3f}',
                ha='center',
                va='bottom',
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([BOX_TYPE_LABELS.get(bt, f'Box-{bt}') for bt in box_types], fontweight='bold')
    ax.set_ylim(0.0, min(1.15, max(0.5, max_top) * 1.22))
    ax.set_ylabel('Deadhead Ratio (lower = more efficient)')
    ax.set_title('Deadhead Ratio by Payload Box Type & Allocation Mode', fontsize=12, fontweight='bold')
    ax.legend()
    _style_axis(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig3_paired_seeds(runs_df: pd.DataFrame, out_path: str) -> None:
    seeds = sorted(runs_df['random_seed'].unique().tolist())
    modes = sorted(runs_df['algorithm_mode'].unique().tolist())
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    panels = [
        ('fleet_total_distance_m', 'Paired Fleet Distance (m)', 'Distance (m)'),
        ('mission_makespan_sec', 'Paired Mission Makespan (s)', 'Time (s)'),
    ]
    x = np.arange(len(seeds))
    width = 0.78 / max(1, len(modes))

    for ax, (col, title, ylabel) in zip(axes, panels):
        panel_max = 0.0
        mode_vals = []
        for idx, mode in enumerate(modes):
            vals = []
            for sd in seeds:
                sub = runs_df[(runs_df['random_seed'] == sd) & (runs_df['algorithm_mode'] == mode)]
                vals.append(float(sub[col].mean()) if not sub.empty and pd.notna(sub[col].iloc[0]) else 0.0)
            panel_max = max([panel_max] + vals)
            mode_vals.append((idx, mode, vals))

        for idx, mode, vals in mode_vals:
            offset = (idx - (len(modes) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.86,
                label=mode,
                color=_get_mode_color(mode, idx),
                edgecolor='#222222',
            )
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + max(panel_max, 1.0) * 0.015,
                        f'{v:.1f}',
                        ha='center',
                        va='bottom',
                        fontsize=7.2,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([f'Seed {s}' for s in seeds], fontweight='bold')
        ax.set_ylim(0.0, max(panel_max, 1.0) * 1.24)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.legend(loc='upper center', ncol=max(1, len(modes)), frameon=True)
        _style_axis(ax)

    fig.suptitle('Paired Seed-by-Seed Comparison (Identical Box Spawns)', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig4_exploration_and_utilization(
    runs_df: pd.DataFrame,
    summaries: Dict[str, dict],
    out_path: str,
) -> None:
    modes = sorted(runs_df['algorithm_mode'].unique().tolist())
    fig, (ax_cov, ax_util) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    has_cov = False
    for idx, mode in enumerate(modes):
        rids = runs_df.loc[runs_df['algorithm_mode'] == mode, 'run_id'].tolist()
        timelines = [
            summaries[rid].get('coverage_timeline', [])
            for rid in rids
            if rid in summaries and summaries[rid].get('coverage_timeline')
        ]
        if not timelines:
            continue
        has_cov = True
        max_t = max(pt[0] for tl in timelines for pt in tl)
        grid_t = np.linspace(0.0, max(5.0, max_t), 80)
        curves = []
        for tl in timelines:
            ts = np.asarray([pt[0] for pt in tl], dtype=np.float64)
            ys = np.asarray([pt[1] for pt in tl], dtype=np.float64)
            order = np.argsort(ts)
            curves.append(np.interp(grid_t, ts[order], ys[order]))
        mat = np.vstack(curves)
        mean_c = np.mean(mat, axis=0)
        std_c = np.std(mat, axis=0)
        color = _get_mode_color(mode, idx)
        ax_cov.plot(grid_t, mean_c, label=f'{mode} (n={len(timelines)})', color=color, linewidth=2.2)
        if len(timelines) > 1:
            ax_cov.fill_between(grid_t, np.clip(mean_c - std_c, 0, 100), np.clip(mean_c + std_c, 0, 100),
                                color=color, alpha=0.18)

    if not has_cov:
        ax_cov.text(0.5, 0.5, 'No /map coverage timeline recorded', ha='center', va='center')
    ax_cov.axhline(85.0, color='#666666', linestyle=':', linewidth=1.0, label='85% target')
    ax_cov.axhline(95.0, color='#333333', linestyle='--', linewidth=1.0, label='95% target')
    ax_cov.set_ylim(0.0, 104.0)
    ax_cov.set_xlabel('Simulation Time (s)')
    ax_cov.set_ylabel('Explored Arena (%)')
    ax_cov.set_title('MARVEL Fog-of-War Coverage vs Time', fontsize=11, fontweight='bold')
    ax_cov.legend(loc='lower right', fontsize=8.5)
    _style_axis(ax_cov)

    state_pcts: Dict[str, List[float]] = {st: [] for st in WORKER_STATES}
    valid_modes: List[str] = []
    for mode in modes:
        rids = runs_df.loc[runs_df['algorithm_mode'] == mode, 'run_id'].tolist()
        totals = {st: 0.0 for st in WORKER_STATES}
        for rid in rids:
            st_map = summaries.get(rid, {}).get('per_worker_state_time_sec', {})
            for buckets in st_map.values():
                for st in WORKER_STATES:
                    totals[st] += float(buckets.get(st, 0.0))
        grand = sum(totals.values())
        if grand > 0:
            valid_modes.append(mode)
            for st in WORKER_STATES:
                state_pcts[st].append(100.0 * totals[st] / grand)

    if valid_modes:
        x = np.arange(len(valid_modes))
        bottom = np.zeros(len(valid_modes))
        for st in WORKER_STATES:
            vals = np.asarray(state_pcts[st], dtype=np.float64)
            ax_util.bar(
                x,
                vals,
                bottom=bottom,
                width=0.45,
                label=st,
                color=STATE_COLORS[st],
                edgecolor='#222222',
            )
            for i, v in enumerate(vals):
                if v >= 7.0:
                    ax_util.text(x[i], bottom[i] + v / 2.0, f'{v:.1f}%', ha='center', va='center',
                                 fontsize=8.5, color='white', fontweight='bold')
            bottom += vals
        ax_util.set_xticks(x)
        ax_util.set_xticklabels(valid_modes, fontweight='bold')
        ax_util.set_ylim(0.0, 116.0)
        ax_util.legend(loc='upper center', ncol=4, fontsize=8.0, frameon=True)
    else:
        ax_util.text(0.5, 0.5, 'No worker state-time telemetry recorded', ha='center', va='center')

    ax_util.set_ylabel('Fleet Time Share (%)')
    ax_util.set_title('Worker State Utilization Breakdown', fontsize=11, fontweight='bold')
    _style_axis(ax_util)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def write_report_markdown(
    out_path: str,
    runs_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    breakdown_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> None:
    """Write ready-to-cite Markdown tables for the graduation thesis report."""
    modes = sorted(runs_df['algorithm_mode'].unique().tolist())
    lines: List[str] = [
        '# Colony-OSv2 — Deneysel Performans Analizi & Tez Raporu Özeti',
        '',
        f'- **Toplam Koşu Sayısı:** {len(runs_df)}',
        f'- **Karşılaştırılan Modlar:** {", ".join(modes)}',
        f'- **Seed Listesi:** {", ".join(str(s) for s in sorted(runs_df["random_seed"].unique().tolist()))}',
        '',
        '## 1. Genel Performans Karşılaştırması (Ortalama ± Std)',
        '',
    ]

    if 'FCFS' in modes and 'AUCTION' in modes:
        lines.extend([
            '| Metrik | FCFS (Ort ± Std) | AUCTION (Ort ± Std) | Fark (%) | Paired t-test p | Wilcoxon p |',
            '| :--- | :---: | :---: | :---: | :---: | :---: |',
        ])
        for _, row in summary_df.iterrows():
            f_str = (
                f"{row['FCFS_mean']:.3f} ± {row['FCFS_std']:.3f}"
                if pd.notna(row.get('FCFS_mean')) else '—'
            )
            a_str = (
                f"{row['AUCTION_mean']:.3f} ± {row['AUCTION_std']:.3f}"
                if pd.notna(row.get('AUCTION_mean')) else '—'
            )
            pct_str = (
                f"{row['auction_vs_fcfs_pct']:+.2f}%"
                if pd.notna(row.get('auction_vs_fcfs_pct')) else '—'
            )
            pt_str = f"{row['ttest_p']:.4f}" if pd.notna(row.get('ttest_p')) else '—'
            pw_str = f"{row['wilcoxon_p']:.4f}" if pd.notna(row.get('wilcoxon_p')) else '—'
            lines.append(f"| {row['label']} | {f_str} | {a_str} | {pct_str} | {pt_str} | {pw_str} |")
    else:
        mode = modes[0]
        lines.extend([
            f'| Metrik | {mode} (Ort ± Std) | Medyan |',
            '| :--- | :---: | :---: |',
        ])
        for _, row in summary_df.iterrows():
            val_str = (
                f"{row[f'{mode}_mean']:.3f} ± {row[f'{mode}_std']:.3f}"
                if pd.notna(row.get(f'{mode}_mean')) else '—'
            )
            med_str = f"{row[f'{mode}_median']:.3f}" if pd.notna(row.get(f'{mode}_median')) else '—'
            lines.append(f"| {row['label']} | {val_str} | {med_str} |")

    lines.extend(['', '## 2. Kutu Tipine Göre Kırılım & Deadhead Ratio', ''])
    if not breakdown_df.empty:
        lines.extend([
            (
                '| Kutu Tipi | Mod | Görev Sayısı | Görev Süresi (s) | '
                'Koalisyon Bekleme (s) | Mesafe (m) | Deadhead Ratio |'
            ),
            '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
        ])
        for _, row in breakdown_df.iterrows():
            lines.append(
                f"| {row['box_label']} | {row['algorithm_mode']} | {int(row['count'])} | "
                f"{row['total_task_duration_sec_mean']:.2f} ± {row['total_task_duration_sec_std']:.2f} | "
                f"{row['coalition_wait_time_sec_mean']:.2f} ± {row['coalition_wait_time_sec_std']:.2f} | "
                f"{row['total_distance_traveled_m_mean']:.2f} ± {row['total_distance_traveled_m_std']:.2f} | "
                f"{row['deadhead_ratio_mean']:.3f} ± {row['deadhead_ratio_std']:.3f} |"
            )

    lines.extend([
        '',
        '## 3. Üretilen Tez Grafikleri',
        '',
        (
            '- `fig1_task_metrics_comparison.png` — Görev süresi, '
            'koalisyon beklemesi, görev mesafesi ve karar süresi (2×2)'
        ),
        '- `fig2_deadhead_ratio_by_box_type.png` — Kutu tiplerine göre Faydasız Yol Oranı (Deadhead Ratio)',
        (
            '- `fig3_paired_seed_comparison.png` — Eşleştirilmiş seed '
            'bazında filo toplam mesafesi ve görev tamamlama süresi'
        ),
        '- `fig4_exploration_and_utilization.png` — MARVEL Savaş Sisi harita kaplama eğrisi & işçi durum dağılımı',
        '',
    ])

    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))


def analyze_directory(results_dir: str, out_dir: Optional[str] = None) -> Dict[str, str]:
    """Run full Phase 7 statistical analysis and generate CSV/Markdown/PNG artifacts."""
    analysis_dir = out_dir or os.path.join(results_dir, 'analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    raw_tasks_df, summaries = load_experiment_data(results_dir)
    tasks_df, runs_df = compute_enriched_tables(raw_tasks_df, summaries)
    summary_df, paired_df = compute_paired_stats(runs_df)
    breakdown_df = compute_box_type_breakdown(tasks_df)

    summary_csv = os.path.join(analysis_dir, 'summary_metrics.csv')
    breakdown_csv = os.path.join(analysis_dir, 'box_type_breakdown.csv')
    paired_csv = os.path.join(analysis_dir, 'paired_seeds.csv')
    report_md = os.path.join(analysis_dir, 'thesis_report_summary.md')

    summary_df.to_csv(summary_csv, index=False)
    breakdown_df.to_csv(breakdown_csv, index=False)
    paired_df.to_csv(paired_csv, index=False)
    write_report_markdown(report_md, runs_df, summary_df, breakdown_df, paired_df)

    fig1 = os.path.join(analysis_dir, 'fig1_task_metrics_comparison.png')
    fig2 = os.path.join(analysis_dir, 'fig2_deadhead_ratio_by_box_type.png')
    fig3 = os.path.join(analysis_dir, 'fig3_paired_seed_comparison.png')
    fig4 = os.path.join(analysis_dir, 'fig4_exploration_and_utilization.png')

    _plot_fig1_task_metrics(tasks_df, fig1)
    _plot_fig2_deadhead_ratio(breakdown_df, fig2)
    _plot_fig3_paired_seeds(runs_df, fig3)
    _plot_fig4_exploration_and_utilization(runs_df, summaries, fig4)

    return {
        'analysis_dir': analysis_dir,
        'summary_csv': summary_csv,
        'breakdown_csv': breakdown_csv,
        'paired_csv': paired_csv,
        'report_md': report_md,
        'fig1': fig1,
        'fig2': fig2,
        'fig3': fig3,
        'fig4': fig4,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Analyze Colony-OSv2 experiment CSV/JSON logs and generate thesis tables & figures.'
    )
    parser.add_argument('results_dir', help='Directory containing per-run *.csv and *_summary.json files')
    parser.add_argument(
        '--out-dir',
        default=None,
        help='Output directory for analysis artifacts (default: <results_dir>/analysis)',
    )
    args = parser.parse_args(argv)

    outputs = analyze_directory(args.results_dir, out_dir=args.out_dir)
    print(f"✅ Analysis complete -> {outputs['analysis_dir']}")
    print(f"📄 Thesis summary: {outputs['report_md']}")
    for key in ('fig1', 'fig2', 'fig3', 'fig4'):
        print(f"📊 Figure: {outputs[key]}")


if __name__ == '__main__':
    main()
