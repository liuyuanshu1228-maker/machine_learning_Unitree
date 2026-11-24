import numpy as np

from src.simulation.gridworld import Perception, _bfs, make_world, run_episode, zone_of


def _perception(world_n=6, correct=True, latency=1.0):
    # records 0 (hazard image) and 1 (free image); model predictions per record x 3 models
    pools = {(c, h): np.array([0 if h else 1]) for c in ["clean"] for h in (True, False)}
    truth = np.array([True, False])
    pred = np.stack([truth if correct else ~truth] * 3, 1)
    return Perception(pools, pred, lambda r, rng: (0, latency))


def test_world_has_path_and_free_endpoints():
    w = make_world(8, 0.3, np.random.default_rng(0))
    assert not w[0, 0] and not w[7, 7]
    assert _bfs(w, (0, 0), (7, 7)) is not None


def test_perfect_perception_reaches_goal_without_collision():
    rng = np.random.default_rng(1)
    w = make_world(6, 0.25, rng)
    r = run_episode(w, ["clean"] * 4, _perception(correct=True), deadline_ms=2.0, rng=rng)
    assert r.success and not r.collision and r.moves >= 10  # Manhattan distance on 6x6 = 10


def test_always_wrong_perception_collides_or_gets_stuck():
    rng = np.random.default_rng(2)
    w = make_world(6, 0.25, rng)
    w[0, 1] = True  # make sure there is a hazard next to the start
    r = run_episode(w, ["clean"] * 4, _perception(correct=False), deadline_ms=2.0, rng=rng)
    assert not r.success


def test_late_perception_never_moves():
    rng = np.random.default_rng(3)
    w = make_world(6, 0.0, rng)
    r = run_episode(w, ["clean"] * 4, _perception(latency=5.0), deadline_ms=2.0, rng=rng, max_ticks=20)
    assert r.timeout and r.moves == 0 and r.deadline_misses == 20


def test_zone_of_quadrants():
    assert zone_of((0, 0), 10) == 0 and zone_of((9, 9), 10) == 3 and zone_of((0, 9), 10) == 1
