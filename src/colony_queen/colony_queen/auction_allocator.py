"""
auction_allocator.py - Market-based path-cost auction allocator for Colony-OS (Phase 5B).

Pure-Python implementation without ROS dependencies for deterministic unit testing.
Finder remains fixed as the 1st coalition member; eligible helpers compete via
Nav2 real path-length bids within AUCTION_TIMEOUT.
"""

import math
from typing import Dict, List, Optional, Set, Tuple
from colony_config import config as c


class AuctionAllocator:
    """Manages open auctions, bid collection, early closing, and lowest-cost winner selection."""

    def __init__(
        self,
        worker_ids: Optional[List[str]] = None,
        auction_timeout: float = c.AUCTION_TIMEOUT,
    ):
        self.worker_ids: List[str] = list(worker_ids) if worker_ids else list(c.WORKER_IDS)
        self.auction_timeout: float = float(auction_timeout)
        self.open_auctions: Dict[str, dict] = {}
        self._box_to_task: Dict[str, str] = {}

    def has_open_auction_for_box(self, box_id: str) -> bool:
        return box_id in self._box_to_task

    def get_auction_finder_workers(self) -> Set[str]:
        """Workers currently waiting as fixed finders of open auctions."""
        return {a['finder_id'] for a in self.open_auctions.values()}

    def get_eligible_helpers(
        self,
        finder_id: str,
        worker_states: Dict[str, str],
        active_coalition_workers: Optional[Set[str]] = None,
        allow_waiting_helpers: bool = False,
    ) -> List[str]:
        """Return candidate helper workers eligible to bid for an auction."""
        excluded = set(active_coalition_workers or set())
        excluded.update(self.get_auction_finder_workers())
        if finder_id in excluded:
            return []

        eligible: List[str] = []
        for w_id in self.worker_ids:
            if w_id == finder_id or w_id in excluded:
                continue
            state = worker_states.get(w_id, c.WorkerState.EXPLORING)
            if state in (c.WorkerState.IDLE, c.WorkerState.EXPLORING):
                eligible.append(w_id)
            elif allow_waiting_helpers and state == c.WorkerState.WAITING:
                eligible.append(w_id)
        return eligible

    def open_auction(
        self,
        task_id: str,
        box_info: dict,
        eligible_helpers: List[str],
        timestamp: float,
        allow_waiting_helpers: bool = False,
    ) -> dict:
        """Register a new open auction and return the BID_REQUEST event dictionary."""
        box_id = box_info['box_id']
        needed_helpers = max(0, int(box_info['required_robots']) - 1)

        self.open_auctions[task_id] = {
            'task_id': task_id,
            'box_id': box_id,
            'box_info': dict(box_info),
            'finder_id': box_info['discovered_by'],
            'needed_helpers': needed_helpers,
            'eligible_workers': list(eligible_helpers),
            'allow_waiting_helpers': allow_waiting_helpers,
            'bids': {},
            'start_time': float(timestamp),
        }
        self._box_to_task[box_id] = task_id

        return {
            'action': 'BID_REQUEST',
            'task_id': task_id,
            'box_id': box_id,
            'box_type': int(box_info['box_type']),
            'finder_id': box_info['discovered_by'],
            'target_x': float(box_info['x']),
            'target_y': float(box_info['y']),
            'eligible_workers': list(eligible_helpers),
            'start_time': float(timestamp),
        }

    def record_bid(
        self,
        task_id: str,
        worker_id: str,
        cost_distance: float,
        active_coalition_workers: Optional[Set[str]] = None,
    ) -> Tuple[bool, bool]:
        """Record a bid for an open auction.

        Returns:
            (accepted, all_bids_received)
        """
        auction = self.open_auctions.get(task_id)
        if auction is None:
            return False, False

        active_set = active_coalition_workers or set()
        if worker_id not in auction['eligible_workers'] or worker_id in active_set:
            return False, False

        cost = float(cost_distance)
        if not math.isfinite(cost) or cost < 0.0:
            return False, False

        auction['bids'][worker_id] = cost
        remaining_eligible = [w for w in auction['eligible_workers'] if w not in active_set]
        all_received = len(remaining_eligible) > 0 and all(
            w in auction['bids'] for w in remaining_eligible
        )
        return True, all_received

    def get_expired_auction_ids(self, timestamp: float) -> List[str]:
        """Return task_ids of open auctions whose timeout window has elapsed."""
        now = float(timestamp)
        return [
            t_id
            for t_id, a in list(self.open_auctions.items())
            if (now - a['start_time']) >= self.auction_timeout
        ]

    def close_auction(
        self,
        task_id: str,
        timestamp: float,
        active_coalition_workers: Optional[Set[str]] = None,
        reason: str = 'timeout',
    ) -> Tuple[Optional[List[str]], Optional[dict]]:
        """Close an open auction and select lowest-cost valid helper(s).

        Returns:
            (assigned_workers_or_None, summary_dict)
        """
        auction = self.open_auctions.pop(task_id, None)
        if auction is None:
            return None, None

        box_id = auction['box_id']
        if self._box_to_task.get(box_id) == task_id:
            self._box_to_task.pop(box_id, None)

        active_set = active_coalition_workers or set()
        finder_id = auction['finder_id']
        needed = auction['needed_helpers']
        elapsed_ms = max(0.0, (float(timestamp) - auction['start_time']) * 1000.0)

        valid_bids = [
            (w_id, cost)
            for w_id, cost in auction['bids'].items()
            if w_id != finder_id and w_id not in active_set
        ]
        # Deterministic lowest cost_distance first; worker_id tie-breaker
        valid_bids.sort(key=lambda item: (item[1], item[0]))

        summary = {
            'task_id': task_id,
            'box_id': box_id,
            'box_info': auction['box_info'],
            'finder_id': finder_id,
            'needed_helpers': needed,
            'bids': dict(valid_bids),
            'reason': reason,
            'decision_time_ms': elapsed_ms,
        }

        if finder_id in active_set or len(valid_bids) < needed:
            summary['winners'] = None
            return None, summary

        winners = [finder_id] + [w_id for w_id, _ in valid_bids[:needed]]
        summary['winners'] = winners
        return winners, summary
