"""Shared Gazebo Fortress readiness utilities for Colony-OS spawners."""

import subprocess
import time
from typing import Any, Optional


def wait_for_gazebo(
    world_name: str,
    max_wait_sec: float = 30.0,
    logger: Optional[Any] = None,
) -> bool:
    """Wait until Gazebo simulation world is initialized and responding."""
    if logger is not None:
        logger.info(f'Waiting for Gazebo world "{world_name}"...')

    start_time = time.time()
    while time.time() - start_time < max_wait_sec:
        try:
            res = subprocess.run(
                ['ign', 'service', '-l'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3.0,
            )
            if f'/world/{world_name}' in res.stdout:
                if logger is not None:
                    logger.info('Gazebo world is ready!')
                return True
        except Exception:
            pass
        time.sleep(1.0)

    if logger is not None:
        logger.warn('Timeout waiting for Gazebo service list; will attempt spawn directly.')
    return False
