#!/usr/bin/env python3
"""ML Best Practices Experiment: Baseline Comparison, GPU Fine-Tuning & Bootstrap Evaluation.

Compares 4 exploration models on fixed non-overlapping Train / Val / Holdout-Test arenas:
  M1: Heuristic Nearest-Frontier (non-ML baseline)
  M2: Pretrained MARVEL (current 1-hop 1.55x production baseline)
  M3: Pretrained MARVEL + Exact 5x5 K=25 LOS Graph + Peer-FoV Deconfliction + Fast Commute
  M4: KL-Anchored Fine-Tuned MARVEL PolicyNet (trained on RTX 3060 GPU across 40 Train arenas,
      selected strictly by 10 unseen Val arenas, evaluated on 11 Holdout-Test arenas)

Outputs:
  - JSON summary with 95% bootstrap confidence intervals & slice error analysis
  - Publication-grade comparison PNG charts in the artifact directory
  - Fine-tuned weights at src/colony_worker/models/marvel_finetuned.pth (if improved on Val)
"""

import copy
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in (
    os.path.join(REPO_ROOT, 'scripts'),
    os.path.join(REPO_ROOT, 'src', 'colony_config'),
    os.path.join(REPO_ROOT, 'src', 'colony_worker'),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from colony_config import config as c  # noqa: E402
from colony_worker.marvel.graph_manager import (  # noqa: E402
    MARVEL_NUM_ANGLES_BIN,
    MARVEL_NUM_HEADING_CANDIDATES,
    MARVEL_SENSOR_RANGE,
    MARVEL_FRONTIER_CELL_SIZE,
    MARVEL_UPDATING_MAP_SIZE,
    MarvelMultiRobotPlanner,
    ros_occupancy_to_marvel_belief,
)
from colony_worker.marvel.model import PolicyNet  # noqa: E402
from ml_exploration_benchmark import (  # noqa: E402
    FastExplorationSim,
    bootstrap_ci,
    get_dataset_splits,
)

PRETRAINED_CKPT = os.path.join(REPO_ROOT, 'src', 'colony_worker', 'models', 'marvel_checkpoint.pth')
FINETUNED_CKPT = os.path.join(REPO_ROOT, 'src', 'colony_worker', 'models', 'marvel_finetuned.pth')
ARTIFACT_DIR = os.environ.get('COLONY_ARTIFACT_DIR', os.path.join(REPO_ROOT, 'results', 'marvel_benchmark'))


def evaluate_planner_on_arena(
    planner_factory,
    obstacles: List[Dict],
    max_steps: int = 35,
    max_step_m: float = 3.2,
    simulate_delivery_return: bool = False,
) -> Dict:
    """Run one complete 3-robot exploration episode and collect detailed slice metrics."""
    sim = FastExplorationSim(obstacles)
    planner = planner_factory()
    workers = list(c.WORKER_IDS)

    cov_curve = [sim.explored_free_ratio()]
    overlaps: List[float] = []
    latencies_ms: List[float] = []
    steps_to_85 = max_steps
    steps_to_90 = max_steps
    steps_to_95 = max_steps
    post_delivery_gain = 0.0

    for step in range(1, max_steps + 1):
        # Optional slice: at step 10, teleport worker_1 back to Home Base (post-delivery re-entry)
        if simulate_delivery_return and step == 10:
            sim.poses['worker_1'] = (c.DELIVERY_GOAL[0], c.DELIVERY_GOAL[1], 0.0)

        for wid, (rx, ry, ryaw) in sim.poses.items():
            planner.mark_robot_observation(rx, ry, ryaw)

        t0 = time.perf_counter()
        plans = planner.plan_for_workers(
            ros_grid=sim.belief_grid,
            resolution=sim.res,
            origin_x=sim.ox,
            origin_y=sim.oy,
            robot_poses_world=sim.poses,
            exploring_workers=workers,
            greedy=True,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        goals = {
            wid: (plans[wid][0], plans[wid][1], plans[wid][2])
            for wid in workers if wid in plans
        }
        cov_before = sim.explored_free_ratio()
        _new_cells, ov = sim.step_workers(goals, max_step_m=max_step_m)
        cov_after = sim.explored_free_ratio()
        cov_curve.append(cov_after)
        overlaps.append(ov)

        if simulate_delivery_return and 10 <= step <= 15:
            post_delivery_gain += (cov_after - cov_before)

        if cov_after >= 0.85 and steps_to_85 == max_steps:
            steps_to_85 = step
        if cov_after >= 0.90 and steps_to_90 == max_steps:
            steps_to_90 = step
        if cov_after >= 0.95 and steps_to_95 == max_steps:
            steps_to_95 = step

        if cov_after >= 0.96:
            # Pad curve cleanly to max_steps for uniform plotting
            cov_curve.extend([cov_after] * (max_steps - step))
            break

    return {
        'cov_curve': cov_curve[: max_steps + 1],
        'cov_at_8': cov_curve[min(8, len(cov_curve) - 1)],
        'cov_at_15': cov_curve[min(15, len(cov_curve) - 1)],
        'cov_at_25': cov_curve[min(25, len(cov_curve) - 1)],
        'final_cov': cov_curve[-1],
        'steps_to_85': steps_to_85,
        'steps_to_90': steps_to_90,
        'steps_to_95': steps_to_95,
        'mean_overlap': float(np.mean(overlaps)) if overlaps else 0.0,
        'total_travel_m': float(sum(sim.travel_dist.values())),
        'mean_latency_ms': float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        'post_delivery_gain': float(post_delivery_gain),
    }


def evaluate_model_on_split(
    name: str,
    planner_factory,
    arenas: List[Tuple[str, List[Dict]]],
    max_steps: int = 35,
    max_step_m: float = 3.2,
) -> Dict:
    """Evaluate a planner across an entire dataset split and compute 95% bootstrap CIs."""
    per_arena: Dict[str, Dict] = {}
    for arena_name, obs in arenas:
        per_arena[arena_name] = evaluate_planner_on_arena(
            planner_factory, obs, max_steps=max_steps, max_step_m=max_step_m
        )

    # Also measure post-delivery re-entry slice on the first 5 arenas
    post_gains = [
        evaluate_planner_on_arena(
            planner_factory, obs, max_steps=20, max_step_m=max_step_m, simulate_delivery_return=True
        )['post_delivery_gain']
        for _, obs in arenas[:5]
    ]

    metrics = {}
    for key in (
        'cov_at_8', 'cov_at_15', 'cov_at_25', 'final_cov',
        'steps_to_85', 'steps_to_90', 'steps_to_95',
        'mean_overlap', 'total_travel_m', 'mean_latency_ms',
    ):
        vals = [m[key] for m in per_arena.values()]
        mean, lo, hi = bootstrap_ci(vals)
        metrics[key] = {'mean': round(mean, 4), 'ci95_lo': round(lo, 4), 'ci95_hi': round(hi, 4)}

    pm, plo, phi = bootstrap_ci(post_gains)
    metrics['post_delivery_5step_gain'] = {'mean': round(pm, 4), 'ci95_lo': round(plo, 4), 'ci95_hi': round(phi, 4)}

    curves = np.array([m['cov_curve'] for m in per_arena.values()], dtype=np.float64)
    return {
        'name': name,
        'metrics': metrics,
        'colony_os_arena': per_arena.get('colony_os_warehouse'),
        'mean_curve': np.mean(curves, axis=0).tolist(),
        'ci_lo_curve': np.percentile(curves, 2.5, axis=0).tolist(),
        'ci_hi_curve': np.percentile(curves, 97.5, axis=0).tolist(),
    }


def build_marvel_tensors_for_worker(
    planner: MarvelMultiRobotPlanner,
    node_coords: np.ndarray,
    adj: np.ndarray,
    eff_utility: np.ndarray,
    eff_highest_angle: np.ndarray,
    eff_frontier_dist: np.ndarray,
    headings_visited: np.ndarray,
    robot_node_idx: Dict[str, int],
    wid: str,
    claimed_nodes: set,
    device: torch.device,
):
    """Build differentiable MARVEL PolicyNet input tensors for one worker step."""
    n_nodes = node_coords.shape[0]
    cur_idx = robot_node_idx[wid]
    neighbors = np.nonzero(adj[cur_idx] == 0)[0]
    if neighbors.size == 0:
        neighbors = np.array([cur_idx], dtype=np.int64)
    if neighbors.size > 25:
        nbr_dists = np.linalg.norm(node_coords[neighbors] - node_coords[cur_idx], axis=1)
        neighbors = neighbors[np.argsort(nbr_dists)[:25]]

    utility_nodes = [int(i) for i in np.nonzero(eff_utility > 0.0)[0]]
    unclaimed = [u for u in utility_nodes if u not in claimed_nodes]
    rich_unclaimed = [u for u in unclaimed if eff_utility[u] >= 4.0]
    if rich_unclaimed:
        guide_targets = rich_unclaimed
    elif unclaimed:
        guide_targets = unclaimed
    else:
        guide_targets = utility_nodes
    path_indices = planner._dijkstra_shortest_path(node_coords, adj, cur_idx, guide_targets, exclude_start=True)

    guidepost = np.zeros((n_nodes, 1), dtype=np.float32)
    for pidx in path_indices:
        guidepost[pidx, 0] = 1.0

    occupancy = np.zeros((n_nodes, 1), dtype=np.float32)
    for ow, oi in robot_node_idx.items():
        occupancy[oi, 0] = -1.0 if ow == wid else 1.0
    for ci in claimed_nodes:
        if ci != cur_idx:
            occupancy[ci, 0] = 1.0

    norm_u = max(1.0, float(int(2.0 * MARVEL_SENSOR_RANGE * math.pi // MARVEL_FRONTIER_CELL_SIZE)))
    norm_f = max(1.0, norm_u / float(MARVEL_NUM_ANGLES_BIN))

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
    nbr_best_masks, nbr_best_bins = planner._compute_neighbor_best_headings(
        node_coords, f_dist_norm, eff_utility, neighbors, path_indices, adj
    )

    k_size = neighbors.shape[0]
    edge_pad_mask = torch.zeros((1, 1, k_size), dtype=torch.int16, device=device)
    if k_size > 1:
        self_pos = np.nonzero(neighbors == cur_idx)[0]
        if self_pos.size > 0:
            edge_pad_mask[0, 0, int(self_pos[0])] = 1

    tensors = (
        torch.from_numpy(node_inputs_np).unsqueeze(0).to(device),
        torch.zeros((1, 1, n_nodes), dtype=torch.int16, device=device),
        torch.from_numpy(adj).unsqueeze(0).to(device),
        torch.tensor([[[cur_idx]]], dtype=torch.long, device=device),
        torch.from_numpy(neighbors.astype(np.int64)).reshape(1, k_size, 1).to(device),
        edge_pad_mask,
        torch.from_numpy(f_dist_norm).unsqueeze(0).to(device),
        torch.from_numpy(headings_visited).unsqueeze(0).to(device),
        torch.from_numpy(nbr_best_masks).unsqueeze(0).to(device),
    )
    return tensors, neighbors, nbr_best_bins, path_indices


def finetune_marvel_on_gpu(
    train_arenas: List[Tuple[str, List[Dict]]],
    val_arenas: List[Tuple[str, List[Dict]]],
    n_episodes: int = 80,
    lr: float = 2.5e-5,
    kl_beta: float = 0.05,
    gamma: float = 0.95,
) -> Tuple[str, List[Dict]]:
    """KL-anchored per-agent + team RL fine-tuning of 100% pure verbatim MARVEL PolicyNet."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n[Fine-Tuning] Starting pure-NN verbatim MARVEL fine-tuning on {device} ({n_episodes} episodes)...')

    ckpt = torch.load(PRETRAINED_CKPT, map_location=device, weights_only=False)
    policy = PolicyNet(6, 128, 36).to(device)
    policy.load_state_dict(ckpt['policy_model'])

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)

    # Helper to evaluate current pure-NN weights on validation split
    def _eval_val() -> Tuple[float, float, float]:
        policy.eval()

        def _factory():
            pl = MarvelMultiRobotPlanner(
                checkpoint_path=None,
                device=str(device),
                edge_hop_radius=2.90,
                mask_peer_fov_frontiers=True,
                fast_guidepost_commute=True,
                utility_prior_weight=0.0,
                guidepost_prior_weight=0.0,
                min_utility=2,
            )
            pl.policy_net = policy
            pl.weights_loaded = True
            return pl
        res = evaluate_model_on_split('val_probe', _factory, val_arenas, max_steps=30, max_step_m=3.2)
        return (
            res['metrics']['steps_to_90']['mean'],
            res['metrics']['cov_at_15']['mean'],
            res['metrics']['mean_overlap']['mean'],
        )

    best_s90, best_cov15, best_ov = _eval_val()
    best_state = copy.deepcopy(policy.state_dict())
    history: List[Dict] = [{
        'episode': 0, 'val_steps_to_90': best_s90, 'val_cov_at_15': best_cov15, 'val_overlap': best_ov
    }]
    print(
        f'  [Ep 000] Val pure-NN baseline -> '
        f'steps_to_90={best_s90:.2f}, cov@15={best_cov15*100:.2f}%, ov={best_ov*100:.1f}%'
    )

    rng = np.random.default_rng(42)
    workers = list(c.WORKER_IDS)
    bin_deg = 360.0 / MARVEL_NUM_ANGLES_BIN
    half_fov_bins = int(round((c.CAMERA_HFOV_DEG / 360.0) * MARVEL_NUM_ANGLES_BIN / 2.0))
    running_return_baseline = 0.0

    t_start = time.time()
    for ep in range(1, n_episodes + 1):
        policy.train()
        _, obs = train_arenas[int(rng.integers(0, len(train_arenas)))]
        sim = FastExplorationSim(obs)
        planner = MarvelMultiRobotPlanner(
            checkpoint_path=None,
            device=str(device),
            edge_hop_radius=2.90,
            mask_peer_fov_frontiers=True,
            fast_guidepost_commute=True,
            utility_prior_weight=0.0,
            guidepost_prior_weight=0.0,
            min_utility=2,
        )

        # Store per-worker trajectories for accurate per-agent credit assignment
        ep_logps: Dict[str, List[torch.Tensor]] = {w: [] for w in workers}
        ep_kls: Dict[str, List[torch.Tensor]] = {w: [] for w in workers}
        ep_rewards: Dict[str, List[float]] = {w: [] for w in workers}

        for _step in range(1, 26):
            for wid, (rx, ry, ryaw) in sim.poses.items():
                planner.mark_robot_observation(rx, ry, ryaw)

            belief, m_ox, m_oy, m_cell = ros_occupancy_to_marvel_belief(
                sim.belief_grid, sim.res, sim.ox, sim.oy, scale=planner.scale
            )
            (
                node_coords, adj, utility, highest_angle,
                frontier_dist, headings_visited, _frontiers,
            ) = planner._build_graph(belief, m_ox, m_oy, m_cell, sim.poses)

            if node_coords.shape[0] == 0 or float(np.max(utility)) <= 0.0:
                break

            robot_node_idx = {
                w: int(np.argmin(np.linalg.norm(
                    node_coords - np.array([rx * planner.scale, ry * planner.scale]), axis=1
                )))
                for w, (rx, ry, _) in sim.poses.items()
            }

            eff_u = utility.copy()
            eff_fd = frontier_dist.copy()
            eff_ha = highest_angle.copy()
            claimed = set()
            goals: Dict[str, Tuple[float, float, float]] = {}
            chosen_info: Dict[str, Tuple[float, float, bool]] = {}

            for wid in workers:
                tensors, neighbors, nbr_best_bins, path_indices = build_marvel_tensors_for_worker(
                    planner, node_coords, adj, eff_u, eff_ha, eff_fd,
                    headings_visited, robot_node_idx, wid, claimed, device,
                )
                logp = policy(*tensors).squeeze(0)
                with torch.no_grad():
                    ref_logp = ref_policy(*tensors).squeeze(0)

                probs = torch.softmax(logp, dim=-1)
                dist = torch.distributions.Categorical(probs=probs)
                act = dist.sample()
                act_idx = int(act.item())
                kl = torch.sum(probs * (torch.log_softmax(logp, dim=-1) - torch.log_softmax(ref_logp, dim=-1)))

                ep_logps[wid].append(torch.log_softmax(logp, dim=-1)[act])
                ep_kls[wid].append(kl)

                wp_i = act_idx // MARVEL_NUM_HEADING_CANDIDATES
                h_i = act_idx % MARVEL_NUM_HEADING_CANDIDATES
                chosen_node = int(neighbors[wp_i])
                chosen_bin = int(nbr_best_bins[wp_i][h_i])
                claimed.add(chosen_node)

                max_nbr_u = float(np.max(eff_u[neighbors])) if neighbors.size > 0 else 0.0
                on_guide = len(path_indices) > 1 and chosen_node in set(path_indices[1:3])
                chosen_info[wid] = (float(eff_u[chosen_node]), max_nbr_u, on_guide)

                wx = float(node_coords[chosen_node, 0]) / planner.scale
                wy = float(node_coords[chosen_node, 1]) / planner.scale
                tyaw = math.radians(chosen_bin * bin_deg)
                tyaw = math.atan2(math.sin(tyaw), math.cos(tyaw))
                goals[wid] = (wx, wy, tyaw)

                if eff_u[chosen_node] > 0.0:
                    planner._apply_peer_fov_discount(
                        node_coords, chosen_node, eff_fd, eff_u, eff_ha, half_fov_bins, bin_deg
                    )

            cov_prev = sim.explored_free_ratio()
            new_cells_map, ov = sim.step_workers(goals, max_step_m=3.2)
            cov_now = sim.explored_free_ratio()
            delta_cov = cov_now - cov_prev

            team_r = 24.0 * delta_cov - 0.22 * ov - 0.04
            if cov_now >= 0.95:
                team_r += 1.5

            for wid in workers:
                ch_u, max_u, on_guide = chosen_info[wid]
                indiv_cov = float(new_cells_map.get(wid, 0)) / float(max(1, sim.total_free_cells))
                info_r = 0.0
                if max_u > 0.0:
                    if ch_u > 0.0:
                        info_r = 0.35 * (ch_u / max_u)
                    else:
                        # Strongly discourage revisiting already-explored zero-utility nodes!
                        info_r = -0.35
                elif on_guide:
                    info_r = 0.25
                else:
                    info_r = -0.25
                ep_rewards[wid].append(team_r + 18.0 * indiv_cov + info_r)

            if cov_now >= 0.95:
                break

        flat_logps: List[torch.Tensor] = []
        flat_kls: List[torch.Tensor] = []
        flat_returns: List[float] = []
        for wid in workers:
            if not ep_logps[wid]:
                continue
            g_acc = 0.0
            w_gs = [0.0] * len(ep_rewards[wid])
            for i in range(len(ep_rewards[wid]) - 1, -1, -1):
                g_acc = ep_rewards[wid][i] + gamma * g_acc
                w_gs[i] = g_acc
            flat_logps.extend(ep_logps[wid])
            flat_kls.extend(ep_kls[wid])
            flat_returns.extend(w_gs)

        if not flat_logps:
            continue

        ret_t = torch.tensor(flat_returns, dtype=torch.float32, device=device)
        ep_mean_ret = float(ret_t.mean().item())
        running_return_baseline = 0.9 * running_return_baseline + 0.1 * ep_mean_ret if ep > 1 else ep_mean_ret
        adv = ret_t - running_return_baseline
        if adv.numel() > 2 and float(adv.std().item()) > 1e-4:
            adv = adv / (adv.std() + 1e-6)

        logps_t = torch.stack(flat_logps)
        kls_t = torch.stack(flat_kls)
        loss = -(logps_t * adv.detach()).mean() + kl_beta * kls_t.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        if ep % 20 == 0:
            v_s90, v_cov15, v_ov = _eval_val()
            history.append({
                'episode': ep, 'val_steps_to_90': v_s90, 'val_cov_at_15': v_cov15, 'val_overlap': v_ov
            })
            improved = (v_s90 < best_s90 - 1e-4) or (abs(v_s90 - best_s90) <= 0.15 and v_cov15 > best_cov15)
            tag = ' *BEST*' if improved else ''
            print(
                f'  [Ep {ep:03d}] ({time.time()-t_start:.1f}s) Val pure-NN -> '
                f'steps_to_90={v_s90:.2f}, cov@15={v_cov15*100:.2f}%, ov={v_ov*100:.1f}%, '
                f'kl={kls_t.mean().item():.4f}{tag}'
            )
            if improved:
                best_s90 = v_s90
                best_cov15 = v_cov15
                best_ov = v_ov
                best_state = copy.deepcopy(policy.state_dict())

    out_ckpt = {
        'policy_model': best_state,
        'base_episode': ckpt.get('episode'),
        'finetuned_episodes': n_episodes,
        'verbatim_inputs': True,
    }
    torch.save(out_ckpt, FINETUNED_CKPT)
    print(f'[Fine-Tuning] Saved best pure-NN validation weights to {FINETUNED_CKPT} (val steps_to_90={best_s90:.2f})')
    return FINETUNED_CKPT, history


def generate_comparison_plots(results: List[Dict], output_path: str) -> None:
    """Render polished 3-panel ML comparison chart (Coverage Curves + 95% CI, Steps-to-90%, Overlap)."""
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)
    palette = ['#64748b', '#ef4444', '#f59e0b', '#3b82f6', '#10b981']
    colors = palette[: len(results)]
    short_names = [
        r['name']
        .replace(' (Prod)', '\n(Prod)')
        .replace(' ', '\n', 1)
        .replace('+', '+\n')
        for r in results
    ]

    # Panel 1: Exploration coverage curve with 95% CI shaded band
    ax = axes[0]
    for idx, r in enumerate(results):
        xs = np.arange(len(r['mean_curve']))
        mu = np.array(r['mean_curve']) * 100.0
        lo = np.array(r['ci_lo_curve']) * 100.0
        hi = np.array(r['ci_hi_curve']) * 100.0
        lw = 2.8 if idx == len(results) - 1 else 2.0
        ax.plot(xs, mu, label=r['name'], color=colors[idx], linewidth=lw)
        ax.fill_between(xs, lo, hi, color=colors[idx], alpha=0.12)
    ax.axhline(90.0, color='#334155', linestyle='--', linewidth=1.1, label='90% Target')
    ax.set_title('Holdout Coverage vs Steps (11 Arenas, 95% CI)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Planning Decision Step')
    ax.set_ylabel('Arena Explored (%)')
    ax.set_ylim(15, 102)
    ax.legend(fontsize=8, loc='lower right', frameon=True, facecolor='white', framealpha=0.88)

    # Panel 2: Steps to 90% Coverage (Lower is Better) with clean non-overlapping CI labels
    ax2 = axes[1]
    means = [r['metrics']['steps_to_90']['mean'] for r in results]
    hi_vals = [r['metrics']['steps_to_90']['ci95_hi'] for r in results]
    err_lo = [r['metrics']['steps_to_90']['mean'] - r['metrics']['steps_to_90']['ci95_lo'] for r in results]
    err_hi = [r['metrics']['steps_to_90']['ci95_hi'] - r['metrics']['steps_to_90']['mean'] for r in results]
    bars = ax2.bar(range(len(results)), means, yerr=[err_lo, err_hi], capsize=5, color=colors, alpha=0.92)
    ax2.set_xticks(range(len(results)))
    ax2.set_xticklabels(short_names, fontsize=8)
    ax2.set_title('Steps to 90% Coverage (Lower = Faster)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Steps (mean ± 95% Bootstrap CI)')
    ax2.set_ylim(0, max(hi_vals) + 3.5)
    for b, m, hi_v in zip(bars, means, hi_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            hi_v + 0.55,
            f'{m:.1f}',
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )

    # Panel 3: Camera Overlap Ratio (%) & Coverage@15 Steps with clean headroom for legend
    ax3 = axes[2]
    x_pos = np.arange(len(results))
    w_bar = 0.36
    cov15 = [r['metrics']['cov_at_15']['mean'] * 100.0 for r in results]
    ov = [r['metrics']['mean_overlap']['mean'] * 100.0 for r in results]
    b1 = ax3.bar(x_pos - w_bar / 2, cov15, width=w_bar, label='Coverage @ Step 15 (%)', color='#2563eb', alpha=0.88)
    b2 = ax3.bar(
        x_pos + w_bar / 2, ov, width=w_bar, label='Camera Overlap (%) [Lower = Better]', color='#f97316', alpha=0.88
    )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(short_names, fontsize=8)
    ax3.set_title('Speed vs Camera Overlap Efficiency', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Percentage (%)')
    ax3.set_ylim(0, 118)
    ax3.legend(fontsize=8, loc='upper center', ncol=1, frameon=True, facecolor='white', framealpha=0.90)
    for b, v in zip(b1, cov15):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f'{v:.0f}%', ha='center', va='bottom', fontsize=8)
    for b, v in zip(b2, ov):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f'{v:.1f}%', ha='center', va='bottom', fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f'[Chart] Saved polished comparison figure to {output_path}')


def main():
    splits = get_dataset_splits()
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Running ML Best Practices Exploration Study on device={device_str}')
    print(f'Splits: train={len(splits["train"])}, val={len(splits["val"])}, holdout_test={len(splits["test"])}')

    # Pre-load shared pretrained weights once for fast evaluation
    shared_pretrained = PolicyNet(6, 128, 36).to(device_str)
    ckpt = torch.load(PRETRAINED_CKPT, map_location=device_str, weights_only=False)
    shared_pretrained.load_state_dict(ckpt['policy_model'])
    shared_pretrained.eval()

    def make_m1():
        return MarvelMultiRobotPlanner(
            checkpoint_path=None, device=device_str,
            edge_hop_radius=2.90, mask_peer_fov_frontiers=False, fast_guidepost_commute=False,
            utility_prior_weight=0.0, guidepost_prior_weight=0.0, min_utility=2,
        )

    def make_m2():
        pl = MarvelMultiRobotPlanner(
            checkpoint_path=None, device=device_str,
            edge_hop_radius=1.55, mask_peer_fov_frontiers=False, fast_guidepost_commute=False,
            utility_prior_weight=0.0, guidepost_prior_weight=0.0, min_utility=2,
        )
        pl.policy_net = shared_pretrained
        pl.weights_loaded = True
        return pl

    def make_m3():
        pl = MarvelMultiRobotPlanner(
            checkpoint_path=None, device=device_str,
            edge_hop_radius=2.90, mask_peer_fov_frontiers=True, fast_guidepost_commute=True,
            utility_prior_weight=0.0, guidepost_prior_weight=0.0, min_utility=2,
        )
        pl.policy_net = shared_pretrained
        pl.weights_loaded = True
        return pl

    # Step 1: Fine-tune 100% pure verbatim MARVEL on Train split (Val early stopping)
    ft_path, ft_hist = finetune_marvel_on_gpu(
        train_arenas=splits['train'],
        val_arenas=splits['val'],
        n_episodes=80,
        lr=2.5e-5,
        kl_beta=0.05,
    )

    shared_finetuned = PolicyNet(6, 128, 36).to(device_str)
    ft_ckpt = torch.load(ft_path, map_location=device_str, weights_only=False)
    shared_finetuned.load_state_dict(ft_ckpt['policy_model'])
    shared_finetuned.eval()

    def make_m4():
        pl = MarvelMultiRobotPlanner(
            checkpoint_path=None, device=device_str,
            edge_hop_radius=2.90, mask_peer_fov_frontiers=True, fast_guidepost_commute=True,
            utility_prior_weight=0.0, guidepost_prior_weight=0.0, min_utility=2,
        )
        pl.policy_net = shared_finetuned
        pl.weights_loaded = True
        return pl

    # Step 2: Final Holdout-Test Evaluation (11 unseen arenas incl. exact Colony-OS warehouse)
    # ZERO heuristic logit override in M2/M3/M4 -> 100% pure PolicyNet!
    print('\n=== FINAL PURE-NN VERBATIM MARVEL HOLDOUT EVALUATION (11 ARENAS) ===')
    models = [
        ('M1 Heuristic', make_m1),
        ('M2 MARVEL 1-Hop', make_m2),
        ('M3 MARVEL Verbatim (Pre)', make_m3),
        ('M4 MARVEL Pure-NN (FT)', make_m4),
    ]
    all_results = []
    for name, factory in models:
        res = evaluate_model_on_split(name, factory, splits['test'], max_steps=35, max_step_m=3.2)
        all_results.append(res)
        m = res['metrics']
        col = res['colony_os_arena']
        lo_s90 = m['steps_to_90']['ci95_lo']
        hi_s90 = m['steps_to_90']['ci95_hi']
        print(
            f"{name:<24} | s90={m['steps_to_90']['mean']:5.2f} [{lo_s90:.1f},{hi_s90:.1f}]"
            f" | cov@15={m['cov_at_15']['mean']*100:5.1f}% | ov={m['mean_overlap']['mean']*100:4.1f}%"
            f" | postDeliv=+{m['post_delivery_5step_gain']['mean']*100:4.1f}%"
            f" | ColonyOS_s90={col['steps_to_90']:2d} | lat={m['mean_latency_ms']['mean']:4.1f}ms"
        )

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    chart_path = os.path.join(ARTIFACT_DIR, 'ml_exploration_comparison.png')
    generate_comparison_plots(all_results, chart_path)

    summary_path = os.path.join(ARTIFACT_DIR, 'scratch', 'ml_experiment_results.json')
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({'finetune_history': ft_hist, 'holdout_results': all_results}, f, indent=2)
    print(f'[Data] Saved full JSON metrics to {summary_path}')


if __name__ == '__main__':
    main()
