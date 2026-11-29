"""Planar frame transforms and camera viewpoint spacing."""
from math import cos, hypot, radians, sin

from lock_policy import wrap


def compose(pose, relative):
    x, y, yaw = pose
    dx, dy, dyaw = relative
    c, s = cos(yaw), sin(yaw)
    return x + c*dx - s*dy, y + s*dx + c*dy, wrap(yaw + dyaw)


def inverse(pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    return -c*x - s*y, s*x - c*y, -yaw


def independent_view(pose, previous):
    return all(hypot(p[0]-pose[0], p[1]-pose[1]) >= .09 or
               abs(wrap(p[2]-pose[2])) >= radians(11) for p in previous)
