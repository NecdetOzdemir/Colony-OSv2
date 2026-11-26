"""
test_auction_allocator.py - Unit tests for Phase 5B market-based path-cost AUCTION mode.
"""

import math
from types import SimpleNamespace
from colony_config import config as c
from colony_queen.coalition_manager import CoalitionManager, AUCTION_RETRY_COOLDOWN
from colony_worker.worker_node import compute_path_length


def _pose(x: float, y: float):
    return SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y)))


def test_box1_direct_dispatch_without_auction():
    """A1: Box-1 assigns finder directly without opening a BidRequest auction."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    ev = cm.on_box_discovered('box_light_1', 1, 2.0, 4.0, 'worker_1', timestamp=10.0)
    assert ev is not None
    assert ev['action'] == 'ASSIGN_TASK'
    assert ev['assigned_workers'] == ['worker_1']
    assert ev['phase'] == c.TaskPhase.GATHER
    assert len(cm.auction_allocator.open_auctions) == 0


def test_box2_auction_selects_lowest_cost_worker_early_close():
    """Box-2 keeps finder fixed and picks lowest cost_distance helper once all eligible bid."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_medium_1', 2, 3.0, 0.0, 'worker_1', timestamp=10.0)
    assert bid_req is not None
    assert bid_req['action'] == 'BID_REQUEST'
    assert bid_req['box_id'] == 'box_medium_1'
    assert set(bid_req['eligible_workers']) == {'worker_2', 'worker_3'}

    task_id = bid_req['task_id']

    # First bid from worker_2 (longer path: 8.5m) -> still waiting for worker_3
    events_1 = cm.on_bid_received(task_id, 'worker_2', 8.5, timestamp=10.1)
    assert events_1 == []

    # Second bid from worker_3 (shorter path: 2.3m) -> all bids received, early close!
    events_2 = cm.on_bid_received(task_id, 'worker_3', 2.3, timestamp=10.2)
    assert len(events_2) == 1
    ev = events_2[0]
    assert ev['action'] == 'ASSIGN_TASK'
    assert ev['task_id'] == task_id
    assert ev['assigned_workers'] == ['worker_1', 'worker_3']
    assert ev['auction_summary']['reason'] == 'all_bids_received'
    assert math.isclose(ev['auction_summary']['decision_time_ms'], 200.0, abs_tol=1e-3)
    assert cm.worker_states['worker_1'] == c.WorkerState.BUSY
    assert cm.worker_states['worker_3'] == c.WorkerState.BUSY
    assert cm.worker_states['worker_2'] == c.WorkerState.EXPLORING


def test_box2_auction_tie_breaker_deterministic():
    """Equal cost bids pick deterministically by worker_id."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_medium_2', 2, 1.0, 2.0, 'worker_1', timestamp=20.0)
    task_id = bid_req['task_id']

    cm.on_bid_received(task_id, 'worker_3', 4.0, timestamp=20.1)
    events = cm.on_bid_received(task_id, 'worker_2', 4.0, timestamp=20.2)
    assert len(events) == 1
    assert events[0]['assigned_workers'] == ['worker_1', 'worker_2']


def test_box3_auction_orders_helpers_by_cost():
    """Box-3 requires finder + 2 helpers; closes once both eligible workers submit bids."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_heavy_1', 3, 4.0, -2.0, 'worker_3', timestamp=30.0)
    assert bid_req['action'] == 'BID_REQUEST'
    task_id = bid_req['task_id']

    assert cm.on_bid_received(task_id, 'worker_1', 6.2, timestamp=30.1) == []
    events = cm.on_bid_received(task_id, 'worker_2', 3.1, timestamp=30.2)
    assert len(events) == 1
    assert events[0]['assigned_workers'] == ['worker_3', 'worker_2', 'worker_1']


def test_auction_partial_bid_wins_after_timeout():
    """A2: If one helper fails planning (no bid), the single valid bidder wins at AUCTION_TIMEOUT."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_medium_3', 2, 2.0, -2.0, 'worker_1', timestamp=50.0)
    task_id = bid_req['task_id']

    # Only worker_3 submits a bid; worker_2 fails Nav2 planning and sends nothing
    assert cm.on_bid_received(task_id, 'worker_3', 5.0, timestamp=50.2) == []

    # Before timeout (0.8s elapsed) -> still open
    assert cm.check_auctions(timestamp=50.8) == []
    assert task_id in cm.auction_allocator.open_auctions

    # At timeout (1.0s elapsed) -> closes and awards to worker_3
    events = cm.check_auctions(timestamp=51.0)
    assert len(events) == 1
    assert events[0]['action'] == 'ASSIGN_TASK'
    assert events[0]['assigned_workers'] == ['worker_1', 'worker_3']
    assert events[0]['auction_summary']['reason'] == 'timeout'


def test_auction_zero_bids_requeues_and_retries_after_cooldown():
    """A2: If no bids arrive by timeout, box returns to priority_queue and re-auctions after cooldown."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_medium_4', 2, 5.0, 4.0, 'worker_1', timestamp=60.0)
    task_id = bid_req['task_id']

    # Timeout with 0 bids
    events = cm.check_auctions(timestamp=61.1)
    assert len(events) == 1
    assert events[0]['action'] == 'AUCTION_FAILED'
    assert 'box_medium_4' in cm.priority_queue
    assert 'box_medium_4' in cm.pending_boxes

    # During cooldown -> no spam BidRequest
    assert cm.check_auctions(timestamp=61.5) == []

    # After cooldown expires -> opens a fresh auction
    retry_events = cm.check_auctions(timestamp=61.1 + AUCTION_RETRY_COOLDOWN + 0.1)
    assert len(retry_events) == 1
    assert retry_events[0]['action'] == 'BID_REQUEST'
    assert retry_events[0]['box_id'] == 'box_medium_4'
    assert retry_events[0]['task_id'] != task_id


def test_auction_rejects_invalid_and_ineligible_bids():
    """NaN, negative, unknown task_id, finder, or BUSY worker bids must be ignored."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    bid_req = cm.on_box_discovered('box_medium_1', 2, 1.0, 0.0, 'worker_1', timestamp=10.0)
    task_id = bid_req['task_id']

    assert cm.on_bid_received('task_999', 'worker_2', 1.0, timestamp=10.1) == []
    assert cm.on_bid_received(task_id, 'worker_1', 0.1, timestamp=10.1) == []
    assert cm.on_bid_received(task_id, 'worker_2', float('nan'), timestamp=10.1) == []
    assert cm.on_bid_received(task_id, 'worker_2', -2.0, timestamp=10.1) == []
    assert cm.on_bid_received(task_id, 'worker_2', float('inf'), timestamp=10.1) == []
    assert len(cm.auction_allocator.open_auctions[task_id]['bids']) == 0


def test_k2_deadlock_resolution_in_auction_mode():
    """All 3 workers WAITING beside 3 Box-2s -> K2 opens auction recruiting WAITING helpers."""
    cm = CoalitionManager(algorithm_mode=c.AlgorithmMode.AUCTION)
    cm.worker_states['worker_1'] = c.WorkerState.WAITING
    cm.worker_states['worker_2'] = c.WorkerState.WAITING
    cm.worker_states['worker_3'] = c.WorkerState.WAITING

    for b_id, finder, t_disc in [
        ('box_med_A', 'worker_1', 100.0),
        ('box_med_B', 'worker_2', 105.0),
        ('box_med_C', 'worker_3', 110.0),
    ]:
        cm.pending_boxes[b_id] = {
            'box_id': b_id,
            'box_type': 2,
            'x': 1.0,
            'y': 0.0,
            'discovered_by': finder,
            'discovery_time': t_disc,
            'required_robots': 2,
        }
        cm.priority_queue.append(b_id)

    bid_req = cm.resolve_deadlock(timestamp=115.0)
    assert bid_req is not None
    assert bid_req['action'] == 'BID_REQUEST'
    assert bid_req['box_id'] == 'box_med_A'
    assert set(bid_req['eligible_workers']) == {'worker_2', 'worker_3'}

    cm.on_bid_received(bid_req['task_id'], 'worker_2', 9.0, timestamp=115.1)
    events = cm.on_bid_received(bid_req['task_id'], 'worker_3', 1.8, timestamp=115.2)
    assert len(events) == 1
    assert events[0]['action'] == 'ASSIGN_TASK'
    assert events[0]['assigned_workers'] == ['worker_1', 'worker_3']


def test_compute_path_length_helper():
    assert compute_path_length([]) == -1.0
    assert compute_path_length([_pose(1.0, 2.0)]) == 0.0
    poses = [_pose(0.0, 0.0), _pose(3.0, 4.0), _pose(3.0, 6.0)]
    assert math.isclose(compute_path_length(poses), 7.0, rel_tol=1e-6)
