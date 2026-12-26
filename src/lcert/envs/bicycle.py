"""Planar kinematic bicycle with the rear axle as the pose reference."""

from __future__ import annotations

import math

from ..config import ConfigurationError, require_positive
from .dubins import Pose, advance_dubins


def advance_bicycle(pose: Pose, speed: float, steering: float, wheelbase: float, dt: float) -> Pose:
    """Advance the rear axle for one interval of constant speed and steering.

    The front wheel angle is in radians, positive to the left and strictly
    between -pi/2 and pi/2. As in the Dubins model, speed and dt are positive.
    Wheelbase is the distance between the axles, in the same units as the pose.

    >>> advance_bicycle(Pose(0.0, 0.0, 0.0), speed=2.0, steering=0.0, wheelbase=3.0, dt=0.5)
    Pose(position_x=1.0, position_y=0.0, heading=0.0)
    """
    inputs = {'speed': speed, 'wheelbase': wheelbase, 'dt': dt}
    speed = require_positive(inputs, 'speed')
    wheelbase = require_positive(inputs, 'wheelbase')
    dt = require_positive(inputs, 'dt')
    if (isinstance(steering, bool) or not isinstance(steering, (int, float))
            or not -math.pi / 2 < steering < math.pi / 2):
        raise ConfigurationError('steering must be in (-pi/2, pi/2) radians')

    # Constant steering gives constant curvature, including zero for a straight line.
    turn_rate = speed * math.tan(steering) / wheelbase
    return advance_dubins(pose, turn_rate, speed, dt)
