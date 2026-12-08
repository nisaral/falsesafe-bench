"""Dubins-path geometry helpers.

Provides ``wrap_angle``, the ``Pose``, ``Circle`` and ``ArenaSettings``
dataclasses, and the ``advance_dubins`` and ``segment_distance`` helpers
used by the Dubins environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import ConfigurationError, require_integer, require_positive


def wrap_angle(angle: float) -> float:
        """Wrap an angle in radians into the range [-pi, pi).

    >>> import math
    >>> wrap_angle(0.0)
    0.0
    >>> round(wrap_angle(3 * math.pi / 2), 4)
    -1.5708
    """
        return (angle + math.pi) % math.tau - math.pi


@dataclass(frozen=True)
class Pose:
    """A 2D position with a heading angle in radians.

    >>> Pose(1.0, 2.0, 0.5).to_list()
    [1.0, 2.0, 0.5]
    """
    position_x: float
    position_y: float
    heading: float

    def __post_init__(self):
        if not all(math.isfinite(value) for value in self.to_list()):
            raise ConfigurationError('Pose must be finite')

    def to_list(self) -> list[float]:
        return [self.position_x, self.position_y, self.heading]

    @classmethod
    def from_list(cls, values) -> Pose:
        """Build a Pose from ``[x, y, heading]``; the heading is wrapped.

        >>> Pose.from_list([1, 2, 0])
        Pose(position_x=1.0, position_y=2.0, heading=0.0)
        """
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ConfigurationError('Pose must contain position_x, position_y, and heading')
        return cls(float(values[0]), float(values[1]), wrap_angle(float(values[2])))


@dataclass(frozen=True)
class Circle:
    """A circle defined by its center and a positive radius.

    >>> Circle(0.0, 0.0, 1.0).to_list()
    [0.0, 0.0, 1.0]
    """
    
    
    center_x: float
    center_y: float
    radius: float

    def __post_init__(self):
        if not all(math.isfinite(value) for value in self.to_list()) or self.radius <= 0:
            raise ConfigurationError('Circle coordinates must be finite and radius positive')

    def to_list(self) -> list[float]:
        return [self.center_x, self.center_y, self.radius]


@dataclass(frozen=True)
class ArenaSettings:
    """Settings for a rectangular arena with circular obstacles.

    ``bounds`` is ``(min_x, max_x, min_y, max_y)``. Robots must stay
    inside the bounds shrunk by ``robot_radius``.

    >>> settings = ArenaSettings(
    ...     bounds=(0.0, 10.0, 0.0, 10.0), dt=0.1, max_steps=100, speed=1.0,
    ...     turn_rate=1.0, robot_radius=0.5, goal_radius=0.5,
    ...     collision_substeps=2, process_turn_noise_std=0.0, obstacles=())
    >>> settings.inside(Pose(5.0, 5.0, 0.0))
    True
    >>> settings.inside(Pose(0.2, 5.0, 0.0))
    False
    """
    
    
    bounds: tuple[float, float, float, float]
    dt: float
    max_steps: int
    speed: float
    turn_rate: float
    robot_radius: float
    goal_radius: float
    collision_substeps: int
    process_turn_noise_std: float
    obstacles: tuple[Circle, ...]

    @classmethod
    def from_dict(cls, config: dict) -> ArenaSettings:
        
        """Build validated settings from a config dictionary.

        Raises ``ConfigurationError`` for bad bounds, noise or obstacles.

        >>> config = {'bounds': [0, 10, 0, 10], 'dt': 0.1, 'max_steps': 100,
        ...           'speed': 1.0, 'turn_rate': 1.0, 'robot_radius': 0.5,
        ...           'goal_radius': 0.5, 'collision_substeps': 2}
        >>> ArenaSettings.from_dict(config).bounds
        (0.0, 10.0, 0.0, 10.0)
        """
        
        bounds = config.get('bounds')
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ConfigurationError('arena.bounds must be [min_x, max_x, min_y, max_y]')
        bounds = tuple(float(value) for value in bounds)
        if not all(math.isfinite(value) for value in bounds):
            raise ConfigurationError('Bounds must be finite')
        if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise ConfigurationError('Arena bounds are reversed or empty')
        noise = float(config.get('process_turn_noise_std', 0.0))
        if not math.isfinite(noise) or noise < 0:
            raise ConfigurationError('Process turn noise must be finite and nonnegative')
        obstacles = []
        for values in config.get('obstacles', []):
            if not isinstance(values, list) or len(values) != 3:
                raise ConfigurationError('Obstacle must be [center_x, center_y, radius]')
            obstacles.append(Circle(*(float(value) for value in values)))
        return cls(bounds, require_positive(config, 'dt'), require_integer(config, 'max_steps', 1),
                   require_positive(config, 'speed'), require_positive(config, 'turn_rate'),
                   require_positive(config, 'robot_radius'), require_positive(config, 'goal_radius'),
                   require_integer(config, 'collision_substeps', 1), noise, tuple(obstacles))

    def inside(self, pose: Pose) -> bool:
        """Return True if the robot at ``pose`` is fully inside the arena bounds."""
        return (self.bounds[0] + self.robot_radius <= pose.position_x <= self.bounds[1] - self.robot_radius
                and self.bounds[2] + self.robot_radius <= pose.position_y <= self.bounds[3] - self.robot_radius)


def advance_dubins(pose: Pose, turn_rate: float, speed: float, dt: float) -> Pose:
    """Move a Dubins robot forward for ``dt`` seconds and return the new Pose.

    The robot moves at constant ``speed`` while turning at ``turn_rate``
    (radians per second). Raises ``ValueError`` for non-finite inputs or
    non-positive ``speed`` or ``dt``.

    >>> advance_dubins(Pose(0.0, 0.0, 0.0), 0.0, 1.0, 1.0)
    Pose(position_x=1.0, position_y=0.0, heading=0.0)
    """
    
    if not all(math.isfinite(value) for value in (turn_rate, speed, dt)) or dt <= 0 or speed <= 0:
        raise ValueError('Dubins speed and dt must be positive; inputs must be finite')
    half_turn = 0.5 * turn_rate * dt
    distance = speed * dt * (math.sin(half_turn) / half_turn if half_turn != 0 else 1.0)
    middle_heading = pose.heading + half_turn
    return Pose(pose.position_x + distance * math.cos(middle_heading),
                pose.position_y + distance * math.sin(middle_heading),
                wrap_angle(pose.heading + 2.0 * half_turn))


def segment_distance(start: tuple[float, float], end: tuple[float, float],
                     point: tuple[float, float]) -> float:
    
    """Return the shortest distance from ``point`` to the segment ``start``-``end``.

    >>> segment_distance((0.0, 0.0), (4.0, 0.0), (2.0, 1.0))
    1.0
    """
    
    delta_x, delta_y = end[0] - start[0], end[1] - start[1]
    squared_length = delta_x**2 + delta_y**2
    fraction = ((point[0] - start[0]) * delta_x + (point[1] - start[1]) * delta_y) / squared_length if squared_length else 0.0
    fraction = min(1.0, max(0.0, fraction))
    return math.hypot(start[0] + fraction * delta_x - point[0],
                      start[1] + fraction * delta_y - point[1])
