"""
test_coalition_manager.py - Comprehensive unit tests for Colony-OS Queen CoalitionManager and FCFS.
"""

from colony_config import config as c
from colony_queen.coalition_manager import CoalitionManager


def test_box1_single_robot_dispatch():
    """Box-1 (Light) requires 1 robot. Finder should be dispatched immediately."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered(
        box_id='box_light_1',
        box_type=1,
        x=2.0,
        y=4.0,
        discovered_by='worker_1',
        timestamp=100.0
    )
    assert task is not None
    assert task['action'] == 'ASSIGN_TASK'
    assert task['phase'] == c.TaskPhase.GATHER
    assert task['assigned_workers'] == ['worker_1']
    assert len(task['targets']) == 1
    assert cm.worker_states['worker_1'] == c.WorkerState.BUSY


def test_box2_two_robot_dispatch():
    """Box-2 (Medium) requires 2 robots. Finder + first free worker should be dispatched."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered(
        box_id='box_medium_1',
        box_type=2,
        x=3.0,
        y=0.0,
        discovered_by='worker_2',
        timestamp=105.0
    )
    assert task is not None
    assert task['assigned_workers'] == ['worker_2', 'worker_1']
    assert cm.worker_states['worker_2'] == c.WorkerState.BUSY
    assert cm.worker_states['worker_1'] == c.WorkerState.BUSY
    assert cm.worker_states['worker_3'] == c.WorkerState.EXPLORING


def test_box3_three_robot_dispatch():
    """Box-3 (Heavy) requires 3 robots. All 3 workers should be recruited."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered(
        box_id='box_heavy_1',
        box_type=3,
        x=4.0,
        y=-2.0,
        discovered_by='worker_3',
        timestamp=110.0
    )
    assert task is not None
    assert task['assigned_workers'] == ['worker_3', 'worker_1', 'worker_2']
    for w in c.WORKER_IDS:
        assert cm.worker_states[w] == c.WorkerState.BUSY


def test_phase_transition_gather_to_deliver_and_complete():
    """Test full cycle: GATHER -> DELIVER -> COMPLETE."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered(
        box_id='box_light_2',
        box_type=1,
        x=2.0,
        y=4.0,
        discovered_by='worker_1',
        timestamp=10.0
    )
    assert task['phase'] == c.TaskPhase.GATHER
    target_x, target_y = task['targets'][0]

    # Worker moves toward target
    events = cm.on_worker_status_update('worker_1', c.WorkerState.BUSY, 0.0, 0.0, timestamp=15.0)
    assert len(events) == 0

    # Worker arrives at gather target
    events = cm.on_worker_status_update('worker_1', c.WorkerState.BUSY, target_x, target_y, timestamp=20.0)
    assert len(events) == 1
    assert events[0]['phase'] == c.TaskPhase.DELIVER
    deliv_x, deliv_y = events[0]['targets'][0]

    # Test Phantom Delivery Prevention: If worker is at delivery goal but box stayed behind, task must NOT complete!
    events_phantom = cm.on_worker_status_update('worker_1', c.WorkerState.IDLE, deliv_x, deliv_y, timestamp=29.0)
    assert len(events_phantom) == 0, "Task completed prematurely while box was not in delivery zone!"

    # Now simulate box arriving at delivery zone with worker
    cm.update_box_pose('box_light_2', deliv_x, deliv_y)
    events = cm.on_worker_status_update('worker_1', c.WorkerState.IDLE, deliv_x, deliv_y, timestamp=30.0)
    assert len(events) == 1
    assert events[0]['action'] == 'COMPLETE_TASK'
    assert events[0]['box_id'] == 'box_light_2'
    assert cm.worker_states['worker_1'] == c.WorkerState.IDLE
    assert len(cm.completed_tasks) == 1


def test_k2_deadlock_resolution():
    """Simulate K2 Deadlock:
    3 workers simultaneously discover 3 different Box-2s (each requiring 2 robots).
    All 3 are WAITING beside their boxes -> 0 free workers -> deadlock.
    Queen must resolve deadlock by recruiting a waiting worker for the oldest discovery.
    """
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)

    # Worker 1 discovers Box-2A -> finder is WAITING, but worker_2 and worker_3 are EXPLORING
    # So to force deadlock, let's set workers to WAITING first
    cm.worker_states['worker_1'] = c.WorkerState.WAITING
    cm.worker_states['worker_2'] = c.WorkerState.WAITING
    cm.worker_states['worker_3'] = c.WorkerState.WAITING

    # Now discoveries arrive while all are WAITING
    cm.pending_boxes['box_med_A'] = {
        'box_id': 'box_med_A',
        'box_type': 2,
        'x': 1.0,
        'y': 4.0,
        'discovered_by': 'worker_1',
        'discovery_time': 100.0,
        'required_robots': 2,
    }
    cm.priority_queue.append('box_med_A')

    cm.pending_boxes['box_med_B'] = {
        'box_id': 'box_med_B',
        'box_type': 2,
        'x': 2.0,
        'y': 0.0,
        'discovered_by': 'worker_2',
        'discovery_time': 105.0,
        'required_robots': 2,
    }
    cm.priority_queue.append('box_med_B')

    cm.pending_boxes['box_med_C'] = {
        'box_id': 'box_med_C',
        'box_type': 2,
        'x': 3.0,
        'y': -2.0,
        'discovered_by': 'worker_3',
        'discovery_time': 110.0,
        'required_robots': 2,
    }
    cm.priority_queue.append('box_med_C')

    # Trigger deadlock resolution
    task = cm.resolve_deadlock(timestamp=115.0)
    assert task is not None
    # Oldest discovery is box_med_A
    assert task['box_id'] == 'box_med_A'
    assert task['assigned_workers'] == ['worker_1', 'worker_2']
    assert cm.worker_states['worker_1'] == c.WorkerState.BUSY
    assert cm.worker_states['worker_2'] == c.WorkerState.BUSY
    # worker_3 is still waiting for box_med_C
    assert cm.worker_states['worker_3'] == c.WorkerState.WAITING
    assert 'box_med_B' in cm.priority_queue or 'box_med_C' in cm.priority_queue


def test_k5_safe_target_offsets():
    """Verify target offsets keep 0.6m distance and do not penetrate shelves."""
    # Near shelf 1 (center y=3.0, thickness 0.6, y_bounds 2.7 to 3.3)
    offsets = c.get_safe_target_offsets(center_x=0.0, center_y=2.5, required_robots=2)
    assert len(offsets) == 2
    for x, y in offsets:
        assert not c.is_point_inside_shelf(x, y)
        assert not c.is_point_outside_warehouse(x, y)


def test_active_coalition_workers_cannot_be_reallocated():
    """Workers engaged in an active coalition must NEVER be reassigned to another box."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    # 1. worker_1 finds box_medium_1 -> worker_1 + worker_2 form coalition
    task1 = cm.on_box_discovered('box_med_1', 2, 1.0, 0.0, 'worker_1', 10.0)
    assert task1 is not None
    assert set(task1['assigned_workers']) == {'worker_1', 'worker_2'}

    # 2. worker_3 finds box_medium_2 -> worker_1 and worker_2 are BUSY in task1!
    task2 = cm.on_box_discovered('box_med_2', 2, 4.0, 2.0, 'worker_3', 15.0)
    # task2 cannot form because worker_1 and worker_2 are busy in task1, and deadlock must not steal them
    assert task2 is None
    assert 'box_med_2' in cm.priority_queue
    # Verify task1 is completely intact
    assert 'task_001' in cm.active_coalitions
    assert set(cm.active_coalitions['task_001']['assigned_workers']) == {'worker_1', 'worker_2'}


def test_two_robot_box_requires_both_robots_at_target():
    """A 2-robot box can NEVER transition to DELIVER or COMPLETE if only one robot arrives."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    task = cm.on_box_discovered('box_med_1', 2, 1.0, 0.0, 'worker_1', 10.0)
    assert task is not None
    task_id = task['task_id']
    t1_x, t1_y = task['targets'][0]
    t2_x, t2_y = task['targets'][1]

    # Only worker_1 arrives at target, worker_2 is still far away
    cm.on_worker_status_update('worker_1', c.WorkerState.BUSY, t1_x, t1_y, 20.0)
    events = cm.on_worker_status_update('worker_2', c.WorkerState.BUSY, 10.0, 10.0, 20.0)
    assert len(events) == 0
    assert cm.active_coalitions[task_id]['phase'] == c.TaskPhase.GATHER

    # Now worker_2 also arrives -> Should transition to DELIVER
    events = cm.on_worker_status_update('worker_2', c.WorkerState.BUSY, t2_x, t2_y, 25.0)
    assert len(events) == 1
    assert events[0]['phase'] == c.TaskPhase.DELIVER
    assert cm.active_coalitions[task_id]['phase'] == c.TaskPhase.DELIVER

    deliv_t1_x, deliv_t1_y = cm.active_coalitions[task_id]['targets'][0]
    # In DELIVER phase, only worker_1 arrives at delivery area, worker_2 is still far
    cm.on_worker_status_update('worker_1', c.WorkerState.IDLE, deliv_t1_x, deliv_t1_y, 30.0)
    events = cm.on_worker_status_update('worker_2', c.WorkerState.BUSY, 5.0, 5.0, 30.0)
    # MUST NOT complete!
    assert len(events) == 0
    assert task_id in cm.active_coalitions


def test_three_robot_gather_allows_nav2_goal_tolerance_span():
    """3-robot GATHER span transitions to DELIVER and unanimously orders front-to-back toward Home Base."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    for w, x in (('worker_1', 3.5), ('worker_2', 4.0), ('worker_3', 1.0)):
        cm.on_worker_status_update(w, c.WorkerState.EXPLORING, x, -3.0, 1.0)
    task = cm.on_box_discovered('box_heavy_1', 3, 2.5, -3.0, 'worker_3', 10.0)
    assert task is not None
    targets = dict(zip(task['assigned_workers'], task['targets']))
    for w, (tx, ty) in targets.items():
        cm.on_worker_status_update(w, c.WorkerState.IDLE, tx, ty, 26.0)
    assert any(tc['phase'] == c.TaskPhase.DELIVER for tc in cm.active_coalitions.values())
    tc = next(iter(cm.active_coalitions.values()))
    # Closest worker to Home Base (-11.0, 0.0) is unanimously Leader (index 0)
    gx, gy = c.DELIVERY_GOAL
    dists = [
        ((cm.worker_poses[w][0] - gx) ** 2 + (cm.worker_poses[w][1] - gy) ** 2)
        for w in tc['assigned_workers']
    ]
    assert dists == sorted(dists)
    # Approaching from South (Y=-3.0), Leader takes north slot (+0.55) to avoid crossover
    assert tc['targets'][0][1] > 0.0
    assert tc['targets'][1][1] < 0.0


def test_spatial_deduplication_ignores_duplicate_visual_discovery():
    """Two visual camera reports within 0.85m of each other only create a single task."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    t1 = cm.on_box_discovered('vis_worker_1_001', 1, 3.0, 2.5, 'worker_1', 10.0)
    t2 = cm.on_box_discovered('vis_worker_2_001', 1, 3.25, 2.60, 'worker_2', 10.2)
    assert t1 is not None
    assert t2 is None
    assert len(cm.active_coalitions) == 1


def test_gather_opposite_side_arrivals_and_progressive_relaxation():
    """Opposite-side GATHER arrivals (1.44m apart) and >20s pushed-back teammates transition cleanly."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    cm.on_worker_status_update('worker_1', c.WorkerState.EXPLORING, 1.0, 2.5, 1.0)
    cm.on_worker_status_update('worker_2', c.WorkerState.EXPLORING, 3.0, 2.5, 1.0)
    task = cm.on_box_discovered('box_med_opp', 2, 2.0, 2.5, 'worker_1', 10.0)
    assert task is not None
    tid = task['task_id']

    # Robots stop at Nav2 tolerance outer edges on opposite sides (1.44m apart > old 1.05m bug)
    cm.on_worker_status_update('worker_1', c.WorkerState.BUSY, 2.0 - 0.72, 2.5, 12.0)
    events = cm.on_worker_status_update('worker_2', c.WorkerState.BUSY, 2.0 + 0.72, 2.5, 12.0)
    assert len(events) == 1
    assert events[0]['phase'] == c.TaskPhase.DELIVER
    assert cm.active_coalitions[tid]['phase'] == c.TaskPhase.DELIVER

    # Progressive >20s relaxation when pushed back to 1.05m from box (vs far robot still blocked)
    cm2 = CoalitionManager(algorithm_mode=c.AlgorithmMode.FCFS)
    cm2.on_worker_status_update('worker_1', c.WorkerState.EXPLORING, 1.0, 2.5, 1.0)
    cm2.on_worker_status_update('worker_2', c.WorkerState.EXPLORING, 3.0, 2.5, 1.0)
    task2 = cm2.on_box_discovered('box_med_push', 2, 2.0, 2.5, 'worker_1', 10.0)
    tid2 = task2['task_id']
    cm2.on_worker_status_update('worker_1', c.WorkerState.BUSY, 2.0, 2.5 - 1.05, 15.0)
    ev_early = cm2.on_worker_status_update('worker_2', c.WorkerState.BUSY, 2.0 + 0.55, 2.5, 15.0)
    assert ev_early == []
    assert cm2.active_coalitions[tid2]['phase'] == c.TaskPhase.GATHER
    # Distant robot (3.0m away) still stays in GATHER even after 20s
    ev_far = cm2.on_worker_status_update('worker_1', c.WorkerState.BUSY, 2.0 - 2.9, 2.5, 31.0)
    assert ev_far == []
    # Pushed-back robot at 1.05m cleanly transitions once elapsed > 20s
    ev_late = cm2.on_worker_status_update('worker_1', c.WorkerState.BUSY, 2.0, 2.5 - 1.05, 31.0)
    assert len(ev_late) == 1
    assert ev_late[0]['phase'] == c.TaskPhase.DELIVER


def test_duplicate_box3_waiting_with_one_exploring_resolves_immediately():
    """Two WAITING spotters on Box-3 + 1 EXPLORING peer immediately open auction instead of freezing."""
    # Case A: worker_2 already WAITING when worker_1 spots Box-3 -> resolve_deadlock opens auction immediately
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    cm.on_worker_status_update('worker_2', c.WorkerState.WAITING, 2.0, 2.5, 5.0)
    ev1 = cm.on_box_discovered('vis_worker_1_001', 3, 2.0, 2.5, 'worker_1', 10.0)
    assert ev1 is not None
    assert ev1['action'] == 'BID_REQUEST'
    assert set(ev1['eligible_workers']) == {'worker_2', 'worker_3'}

    # Case B: worker_2 reports duplicate Box-3 within 0.85m while queued -> opens auction immediately
    cm2 = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    cm2.worker_states['worker_1'] = c.WorkerState.WAITING
    cm2.pending_boxes['vis_worker_1_001'] = {
        'box_id': 'vis_worker_1_001',
        'box_type': 3,
        'x': 2.0,
        'y': 2.5,
        'discovered_by': 'worker_1',
        'discovery_time': 9.0,
        'required_robots': 3,
    }
    cm2.priority_queue.append('vis_worker_1_001')
    ev2 = cm2.on_box_discovered('vis_worker_2_001', 3, 2.15, 2.55, 'worker_2', 10.2)
    assert ev2 is not None
    assert ev2['action'] == 'BID_REQUEST'
    assert ev2['box_id'] == 'vis_worker_1_001'
    assert set(ev2['eligible_workers']) == {'worker_2', 'worker_3'}


def test_k2_deadlock_recruits_waiting_helpers_after_repeated_auction_failures():
    """Repeated failed auctions on Box-2 with 1 unresponsive free worker recruit a WAITING helper."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    cm.worker_states = {
        'worker_1': c.WorkerState.EXPLORING,  # Free, but unresponsive / Nav2 unready
        'worker_2': c.WorkerState.WAITING,
        'worker_3': c.WorkerState.WAITING,
    }
    ev_h = cm.on_box_discovered('box_heavy_1', 3, -8.0, -5.0, 'worker_2', timestamp=10.0)
    assert ev_h['action'] == 'BID_REQUEST'
    cm.check_auctions(timestamp=11.5)  # Close box_heavy_1 attempt 1 cleanly

    # Discover box_medium_4 -> attempt 1 opens immediately (allow_waiting_helpers=False)
    ev1 = cm.on_box_discovered('box_medium_4', 2, -2.0, 0.0, 'worker_3', timestamp=12.0)
    assert ev1['box_id'] == 'box_medium_4'
    assert ev1['eligible_workers'] == ['worker_1']
    cm.check_auctions(timestamp=13.5)  # Failure #1

    # Simulate 2 more failed auctions for box_medium_4 without worker_1 responding
    recruited_ev = None
    t_sim = 14.0
    for _ in range(12):
        evs = cm.check_auctions(timestamp=t_sim)
        for ev in evs:
            if ev.get('action') == 'BID_REQUEST' and ev.get('box_id') == 'box_medium_4':
                if 'worker_2' in ev.get('eligible_workers', []):
                    recruited_ev = ev
                    break
        if recruited_ev is not None:
            break
        t_sim += 1.5

    assert recruited_ev is not None
    assert 'worker_2' in recruited_ev['eligible_workers']
