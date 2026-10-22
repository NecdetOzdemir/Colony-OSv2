"""
fcfs_allocator.py - First-Come First-Served worker coalition allocator for Colony-OS.
"""

from typing import List, Dict, Optional
from colony_config import config as c


class FCFSAllocator:
    """Allocates available workers to discovered boxes using First-Come First-Served."""

    def __init__(self, worker_ids: Optional[List[str]] = None):
        self.worker_ids = worker_ids or list(c.WORKER_IDS)

    def allocate(
        self,
        box_id: str,
        box_type: int,
        finder_id: str,
        worker_states: Dict[str, str],
        active_coalition_workers: Optional[set] = None,
        allow_waiting_helpers: bool = False
    ) -> Optional[List[str]]:
        """Attempt to allocate required workers for a discovered box.
        
        Args:
            box_id: Identifier of the discovered box.
            box_type: Box classification (1: Light/1 robot, 2: Medium/2 robots, 3: Heavy/3 robots).
            finder_id: ID of the worker that discovered the box.
            worker_states: Mapping of worker_id -> current state (EXPLORING, WAITING, BUSY, IDLE).
            active_coalition_workers: Set of workers currently engaged in an active coalition task.
            allow_waiting_helpers: If True (used during deadlock resolution), workers in WAITING
                                   state can also be recruited as helpers.
                                    
        Returns:
            List of assigned worker IDs in order, or None if insufficient workers available.
        """
        active_set = active_coalition_workers or set()
        if finder_id in active_set:
            return None

        required_robots = c.BOX_SPECS[box_type]['required_robots']
        assigned = [finder_id]

        if required_robots == 1:
            return assigned

        needed = required_robots - 1
        available_helpers = []

        for w_id in self.worker_ids:
            if w_id == finder_id or w_id in active_set:
                continue
            state = worker_states.get(w_id, c.WorkerState.EXPLORING)
            # Free workers: IDLE or EXPLORING
            if state in (c.WorkerState.IDLE, c.WorkerState.EXPLORING):
                available_helpers.append(w_id)
            elif allow_waiting_helpers and state == c.WorkerState.WAITING:
                available_helpers.append(w_id)

            if len(available_helpers) == needed:
                break

        if len(available_helpers) >= needed:
            assigned.extend(available_helpers[:needed])
            return assigned

        return None
