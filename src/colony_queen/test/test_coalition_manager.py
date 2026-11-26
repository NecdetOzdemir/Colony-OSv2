"""
test_coalition_manager.py - Comprehensive unit tests for Colony-OS Queen CoalitionManager and FCFS.
"""

from colony_config import config as c
from colony_queen.coalition_manager import CoalitionManager


def test_box1_single_robot_dispatch():
    """Box-1 (Light) requires 1 robot. Finder should be dispatched immediately."""
    cm = CoalitionManager()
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
    cm = CoalitionManager()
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
    cm = CoalitionManager()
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
    cm = CoalitionManager()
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
    cm = CoalitionManager()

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
    cm = CoalitionManager()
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
    cm = CoalitionManager()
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
    """3-robot GATHER span (nominal 1.35m + Nav2 xy_goal_tolerance) must transition to DELIVER."""
    cm = CoalitionManager()
    for w, x in (('worker_1', 3.5), ('worker_2', 4.0), ('worker_3', 1.0)):
        cm.on_worker_status_update(w, c.WorkerState.EXPLORING, x, -4.14, 1.0)
    task = cm.on_box_discovered('box_heavy_1', 3, 2.0, -4.14, 'worker_3', 10.0)
    assert task is not None
    # Simulate all 3 workers arriving within Nav2 +/-0.12m of (-0.45, +0.45, +0.90) -> 1.55m outer span
    targets = dict(zip(task['assigned_workers'], task['targets']))
    xs_by_order = sorted(targets.items(), key=lambda kv: kv[1][0])
    west_w, (wx, wy) = xs_by_order[0]
    mid_w, (mx, my) = xs_by_order[1]
    east_w, (ex, ey) = xs_by_order[2]
    cm.on_worker_status_update(west_w, c.WorkerState.IDLE, wx - 0.10, wy, 26.0)
    cm.on_worker_status_update(mid_w, c.WorkerState.IDLE, mx, my, 26.0)
    events = cm.on_worker_status_update(east_w, c.WorkerState.IDLE, ex + 0.10, ey, 26.0)
    assert len(events) == 1
    assert events[0]['phase'] == c.TaskPhase.DELIVER
    # Frontmost (westernmost) robot must unanimously be Leader (index 0)
    assert events[0]['assigned_workers'][0] == west_w
    assert events[0]['assigned_workers'][1] == mid_w
    assert events[0]['assigned_workers'][2] == east_w
    # Approaching from South (Y=-4.14), Leader takes north slot (+0.45) to avoid crossover
    assert events[0]['targets'][0][1] > 0.0
    assert events[0]['targets'][1][1] < 0.0
