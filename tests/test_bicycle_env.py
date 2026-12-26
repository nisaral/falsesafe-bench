import math

import pytest

from lcert.config import ConfigurationError
from lcert.envs.bicycle import Pose, advance_bicycle


def test_straight_rollout_from_nonzero_pose():
    pose = Pose(1.0, -2.0, math.pi / 3)
    for _ in range(20):
        pose = advance_bicycle(pose, speed=3.0, steering=0.0, wheelbase=2.5, dt=0.1)

    assert pose.to_list() == pytest.approx([4.0, -2.0 + 3 * math.sqrt(3), math.pi / 3])


@pytest.mark.parametrize('direction', [-1, 1])
def test_constant_steering_traces_circle(direction):
    wheelbase, radius, speed = 2.5, 6.0, 4.0
    steering = direction * math.atan(wheelbase / radius)
    dt = math.tau * radius / (speed * 64)
    pose = Pose(0.0, 0.0, 0.0)

    for step in range(1, 65):
        pose = advance_bicycle(pose, speed, steering, wheelbase, dt)
        distance = math.hypot(pose.position_x, pose.position_y - direction * radius)
        assert distance == pytest.approx(radius, abs=1e-12)
        if step == 16:
            quarter_turn = [radius, direction * radius, direction * math.pi / 2]
            assert pose.to_list() == pytest.approx(quarter_turn)

    assert pose.to_list() == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


@pytest.mark.parametrize('field', ['speed', 'wheelbase', 'dt'])
@pytest.mark.parametrize('value', [0, -1, math.inf, math.nan, True])
def test_positive_parameters(field, value):
    inputs = dict(speed=2.0, steering=0.1, wheelbase=2.0, dt=0.1)
    inputs[field] = value
    with pytest.raises(ConfigurationError, match=field):
        advance_bicycle(Pose(0.0, 0.0, 0.0), **inputs)


@pytest.mark.parametrize('steering', [-math.pi / 2, math.pi / 2, math.pi, math.nan, math.inf, True])
def test_invalid_steering(steering):
    with pytest.raises(ConfigurationError, match='steering'):
        advance_bicycle(Pose(0.0, 0.0, 0.0), 2.0, steering, 2.0, 0.1)
