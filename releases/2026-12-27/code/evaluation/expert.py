"""Reference-path expert on the navigation mesh. Python 3.8, no rendering."""
import math

import numpy as np

STEP, TURN = 0.25, math.radians(15)


def heading(rotation):
    """Yaw of a habitat quaternion, zero along -z, positive to the left."""
    w, y = rotation.w, rotation.y
    return 2 * math.atan2(y, w)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ReferenceExpert:
    """Follows the annotated path waypoint by waypoint, then stops at the goal."""
    def __init__(self, sim, episode, reach=0.75, goal=0.75):
        import habitat_sim
        self.sim, self.reach, self.goal = sim, reach, goal
        self.finder = sim.pathfinder if hasattr(sim, "pathfinder") else sim._sim.pathfinder
        self.path_type = habitat_sim.ShortestPath
        points = [np.asarray(p, dtype=np.float32) for p in (episode.reference_path or [])]
        target = np.asarray(episode.goals[0].position, dtype=np.float32)
        if not points or np.linalg.norm(points[-1] - target) > 0.5:
            points.append(target)
        self.points, self.next = points, 0

    def route(self, a, b):
        path = self.path_type()
        path.requested_start, path.requested_end = a, b
        return path.points if self.finder.find_path(path) else None, path.geodesic_distance

    def update(self):
        """Advance past every waypoint reached so far. A later waypoint may be reached first."""
        p = self.sim.get_agent_state().position
        for i in range(len(self.points) - 1, self.next - 1, -1):
            if np.linalg.norm(self.points[i] - p) < (self.goal if i == len(self.points) - 1 else self.reach):
                self.next = i + 1
                break
        # A waypoint that was passed at a distance is done: never send the robot back to it.
        while self.next < len(self.points) - 1:
            here, following = self.points[self.next], self.points[self.next + 1]
            left = self.route(p, following)[1]
            if not math.isfinite(left) or left > self.route(here, following)[1]:
                break
            self.next += 1

    def pose(self):
        """Position, heading and waypoint index, stored with every label so that it can be checked later."""
        state = self.sim.get_agent_state()
        return [round(float(x), 3) for x in state.position] + [round(heading(state.rotation), 3), self.next]

    def plan(self, limit=3):
        """Up to ``limit`` equal primitives, simulated on the mesh from the current pose. None if unreachable."""
        self.update()
        state = self.sim.get_agent_state()
        if self.next >= len(self.points):
            # The goal was reached before. Stopping stays right nearby, and farther away there is no label.
            return [0] if np.linalg.norm(self.points[-1] - state.position) < 2.0 else None
        p, yaw = np.asarray(state.position, dtype=np.float32), heading(state.rotation)
        index, actions = self.next, []
        while len(actions) < limit:
            while index < len(self.points) and np.linalg.norm(self.points[index] - p) < (
                    self.goal if index == len(self.points) - 1 else self.reach):
                index += 1
            if index >= len(self.points):
                action = 0
            else:
                points, _ = self.route(p, self.points[index])
                if points is None or len(points) < 2:
                    return actions or None
                ahead = next((q for q in points[1:] if np.linalg.norm((np.asarray(q) - p)[[0, 2]]) > 0.1), points[-1])
                d = np.asarray(ahead) - p
                turn = wrap(math.atan2(-d[0], -d[2]) - yaw)
                # Far targets allow a small heading error, which avoids needless 15 degree corrections.
                margin = TURN * 0.8 if np.linalg.norm(d[[0, 2]]) > 1.0 else TURN / 2
                action = 1 if abs(turn) <= margin + 1e-3 else (2 if turn > 0 else 3)
            if actions and action != actions[0]:
                break
            actions.append(action)
            if action == 0:
                break
            if action == 1:
                target = p + np.array([-math.sin(yaw), 0, -math.cos(yaw)], dtype=np.float32) * STEP
                q = np.asarray(self.finder.try_step(p, target), dtype=np.float32)
                if np.linalg.norm(q - p) < 0.05:  # blocked: turn toward open space instead of pushing the wall
                    break
                p = q
            else:
                yaw = wrap(yaw + (TURN if action == 2 else -TURN))
        return actions
