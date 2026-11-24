# Closed-loop simulation methodology

**Scope.** This is a simplified symbolic grid-world, not a physics simulator and not a
physical robot. No physical robot validation was performed in this project. Its purpose is to
check whether differences in classification-level metrics turn into differences in a task
outcome when perception errors and perception *delays* feed back into decisions.

## World
- 10 x 10 grid, start (0,0), goal (9,9), hazard density 0.25, with at least one free path
  guaranteed (`make_world`).
- Four quadrant zones. Each zone gets an environmental condition drawn uniformly per
  episode from {clean, low_light s1, contrast s3, gaussian_noise s1, motion_blur s1},
  all of them *seen* conditions.

## Perception → decision mechanism
1. The robot plans a shortest path on its belief map (unknown cells assumed free) with BFS.
2. Before entering an unvisited cell it requests a perception. The simulator draws a
   **real CIFAR-10 test record** for that cell's zone condition whose true class group
   matches the cell: animal classes (bird, cat, deer, dog, frog, horse) for hazards,
   vehicle classes (airplane, automobile, ship, truck) for free cells. The class mapping
   is arbitrary and symbolic.
3. The perception strategy picks a model. The outcome is that model's **actual stored
   prediction** for the record, reduced to "hazard / free". The latency is drawn from the
   measured distribution for (model, thread budget), plus measured full-path overheads.
4. One control tick lasts D ms:
   - latency > D → deadline miss, the robot holds position and re-observes next tick;
   - predicted hazard → cell marked blocked (a false alarm can block the only path);
   - predicted free → move; if the cell is actually a hazard → **collision** (failure).
5. Failure also occurs by timeout (150 ticks) or when no path remains ("stuck").

## Protocol
3 seeds x 100 episodes x 9 budgets (T ∈ {1,2,4} x D ∈ {2,4,8} ms) x 7 strategies.
Within a seed every strategy sees identical worlds and zone draws. The learned selector
and the tuned baselines are used unchanged from the classification experiments: no
parameter was tuned on the simulation.

## Measured outputs
Success, collision, timeout, stuck rates; moves and simulated time (ticks x D) for
successful episodes; exploration coverage (observed cells / free cells); mean decision
latency; deadline misses; false-hazard detections.

## Known mismatch (important for interpretation)
The selector was trained to predict **10-class correctness** and optimises a utility that
penalises late answers (μ). In the simulation only the **binary hazard/free** decision
matters, and a late answer costs only one tick of waiting. A strategy that is often late
but rarely wrong (for example, always-medium at 1 thread with D = 2 ms) can therefore do
better in the simulation than the utility-optimal policy. This is reported as a finding
about objective mismatch (RQ5), not corrected after the fact.
