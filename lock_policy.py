"""Immediate first lock followed by robust updates from new registered keyframes."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, hypot, isfinite, pi, radians, sin


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def close(a, b, distance, heading):
    return hypot(a[0] - b[0], a[1] - b[1]) < distance and abs(wrap(a[2] - b[2])) < heading


@dataclass(frozen=True)
class Observation:
    keyframe: int
    time_s: float
    pose: tuple[float, float, float]
    viewpoint: tuple[float, float, float]


class SingleFrameLock:
    def __init__(self):
        self.anchor = None
        self.first = None
        self.stable = False
        self.support = ()
        self.recent = deque(maxlen=8)
        self.seen = set()

    def update(self, observation: Observation):
        if observation.keyframe in self.seen or not all(map(isfinite, observation.pose)):
            return False
        self.seen.add(observation.keyframe)
        self.recent.append(observation)
        if self.first is None:
            self.first = observation
            self.anchor = observation.pose
            self.support = (observation.keyframe,)
            return True

        active = [item for item in self.recent if observation.time_s - item.time_s <= 15.0]
        nearby = [item for item in active if close(item.pose, self.anchor, .30, radians(5))]
        candidates = [item for item in active if close(item.pose, observation.pose, .30, radians(5))]
        if len(candidates) >= 3 and len(candidates) > len(nearby):
            accepted = candidates
        elif observation in nearby:
            accepted = nearby
        else:
            return False

        # Prefer a tight supporting triple when available. It also defines stability.
        tight = next((group for group in combinations(reversed(accepted), 3)
                      if observation in group and all(close(a.pose, b.pose, .10, radians(5))
                         and not close(a.viewpoint, b.viewpoint, .09, radians(11))
                         for a, b in combinations(group, 2))), None)
        if tight is not None:
            accepted = tight
        poses = [item.pose for item in accepted]
        self.anchor = (sum(p[0] for p in poses)/len(poses), sum(p[1] for p in poses)/len(poses),
                       atan2(sum(sin(p[2]) for p in poses), sum(cos(p[2]) for p in poses)))
        self.support = tuple(item.keyframe for item in accepted)
        self.stable = tight is not None
        return True
