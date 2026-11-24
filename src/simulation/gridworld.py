"""Lightweight closed-loop navigation simulation with deadline-constrained perception.

THIS IS A SIMPLIFIED, SYMBOLIC SIMULATION, NOT A PHYSICAL ROBOT OR A PHYSICS SIMULATOR.

World
    N x N grid, start (0, 0), goal (N-1, N-1). A random fraction of cells are hazards
    (a path from start to goal always exists). The map is split into four quadrant
    "zones", each with an environmental condition (clean or a corruption) drawn per
    episode.

Perception mechanism (explicit)
    Before entering a cell it has not visited, the robot observes it: a CIFAR-10 *test*
    image is drawn whose class group matches the cell (hazard cell -> animal class,
    free cell -> vehicle class), rendered under the zone's condition. The perception
    strategy chooses which model's prediction to use; the predicted class group is the
    robot's belief about the cell. CIFAR classes are stand-ins for "hazard" vs
    "traversable" observations; the mapping is arbitrary and purely symbolic.

Control loop (one tick = one control period of length D ms)
    * perception latency L > D  -> deadline miss: the robot holds position this tick
      (safe fallback) and re-observes next tick;
    * predicted hazard          -> cell marked blocked, robot replans (no move);
    * predicted free            -> robot moves; if the cell is a hazard -> collision,
      episode ends in failure.
    Episodes also fail after ``max_ticks`` (timeout) or if no path remains.

Metrics: success, collision, timeout/stuck, path length (moves), ticks and wall time to
completion (ticks x D), exploration coverage (cells observed / reachable cells),
mean decision latency.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

HAZARD_CLASSES = (2, 3, 4, 5, 6, 7)   # bird, cat, deer, dog, frog, horse
FREE_CLASSES = (0, 1, 8, 9)           # airplane, automobile, ship, truck


@dataclass
class EpisodeResult:
    success: bool
    collision: bool
    timeout: bool
    stuck: bool
    moves: int
    ticks: int
    time_ms: float
    coverage: float
    mean_decision_latency_ms: float
    deadline_misses: int
    false_hazards: int


def _bfs(blocked: np.ndarray, start, goal):
    n = blocked.shape[0]
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            path = [c]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        r, k = c
        for dr, dk in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            nr, nk = r + dr, k + dk
            if 0 <= nr < n and 0 <= nk < n and not blocked[nr, nk] and (nr, nk) not in prev:
                prev[(nr, nk)] = c
                q.append((nr, nk))
    return None


def make_world(n: int, hazard_density: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean hazard map with a guaranteed start-goal path."""
    while True:
        h = rng.random((n, n)) < hazard_density
        h[0, 0] = h[n - 1, n - 1] = False
        if _bfs(h, (0, 0), (n - 1, n - 1)) is not None:
            return h


def zone_of(cell, n: int) -> int:
    r, k = cell
    return 2 * int(r >= n // 2) + int(k >= n // 2)


class Perception:
    """Per-episode interface between the simulator and a perception strategy.

    ``pick(record_idx, rng)`` must return (decision index, end-to-end latency in ms).
    """

    def __init__(self, pools: dict, pred_group: np.ndarray, pick):
        self.pools = pools              # (zone condition, is_hazard) -> array of record indices
        self.pred_group = pred_group    # (n_records, 3) predicted "is hazard" per model
        self.pick = pick


def run_episode(world: np.ndarray, zone_conditions: list[str], perception: Perception, deadline_ms: float,
                rng: np.random.Generator, max_ticks: int = 150) -> EpisodeResult:
    n = world.shape[0]
    pos, goal = (0, 0), (n - 1, n - 1)
    known_blocked = np.zeros_like(world)
    visited = {pos}
    observed = {pos}
    moves = ticks = misses = false_haz = 0
    lats = []
    reachable = int((~world).sum())
    while ticks < max_ticks:
        if pos == goal:
            return EpisodeResult(True, False, False, False, moves, ticks, ticks * deadline_ms,
                                 len(observed) / reachable, float(np.mean(lats)) if lats else 0.0, misses, false_haz)
        path = _bfs(known_blocked, pos, goal)
        if path is None:
            return EpisodeResult(False, False, False, True, moves, ticks, ticks * deadline_ms,
                                 len(observed) / reachable, float(np.mean(lats)) if lats else 0.0, misses, false_haz)
        nxt = path[1]
        ticks += 1
        if nxt in visited:            # already known to be free: no perception needed
            pos = nxt
            moves += 1
            continue
        hazard = bool(world[nxt])
        pool = perception.pools[(zone_conditions[zone_of(nxt, n)], hazard)]
        rec = int(pool[rng.integers(0, len(pool))])
        k, lat = perception.pick(rec, rng)
        lats.append(lat)
        observed.add(nxt)
        if lat > deadline_ms:
            misses += 1
            continue                  # hold position, observe again next tick
        if perception.pred_group[rec, k]:
            known_blocked[nxt] = True
            false_haz += int(not hazard)
            continue
        if hazard:
            return EpisodeResult(False, True, False, False, moves, ticks, ticks * deadline_ms,
                                 len(observed) / reachable, float(np.mean(lats)), misses, false_haz)
        pos = nxt
        visited.add(nxt)
        moves += 1
    return EpisodeResult(False, False, True, False, moves, ticks, ticks * deadline_ms,
                         len(observed) / reachable, float(np.mean(lats)) if lats else 0.0, misses, false_haz)
