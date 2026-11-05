from __future__ import annotations

import math

import numpy as np
import pytest

from rby1_cable_assembly.stability_source import (
    PHYSX_REPORTED,
    POSE_DIFFERENCE,
    StabilityTrace,
    make_pose_difference_evaluator,
    pose_difference_link_velocities,
    stability_velocity_source,
)

DT = 1.0 / 240.0


def stationary(samples=9, bodies=2):
    poses = np.zeros((1, samples, bodies, 7))
    poses[..., 3] = 1.0
    return poses


def test_frozen_physx_source_stays_the_default():
    assert stability_velocity_source(None) == PHYSX_REPORTED
    assert stability_velocity_source({"name": "dt"}) == PHYSX_REPORTED
    assert stability_velocity_source({"stability_velocity_source": POSE_DIFFERENCE}) == POSE_DIFFERENCE


def test_unknown_velocity_source_is_rejected():
    with pytest.raises(ValueError, match="unknown stability velocity source"):
        stability_velocity_source({"stability_velocity_source": "ignore"})


def test_stationary_poses_measure_zero():
    velocities = pose_difference_link_velocities(stationary(), DT)
    assert velocities.shape == (1, 9, 2, 6)
    assert np.allclose(velocities, 0.0)


def test_translation_is_recovered_and_the_last_sample_keeps_the_final_interval():
    poses = stationary(samples=5)
    speed = 0.006
    poses[:, :, 1, 1] = np.arange(5) * speed * DT
    velocities = pose_difference_link_velocities(poses, DT)
    assert np.allclose(velocities[0, :, 1, 1], speed)
    assert np.allclose(velocities[0, :, 0], 0.0)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rate", [0.06, -0.9])
def test_world_angular_rate_is_recovered_about_each_axis(axis, rate):
    poses = stationary(samples=5)
    for sample in range(5):
        half = 0.5 * rate * sample * DT
        poses[0, sample, 1, 3] = math.cos(half)
        poses[0, sample, 1, 4 + axis] = math.sin(half)
    expected = np.zeros(3)
    expected[axis] = rate
    assert np.allclose(pose_difference_link_velocities(poses, DT)[0, :, 1, 3:], expected, atol=1e-9)


def test_rotation_measures_world_frame_when_the_body_starts_turned():
    poses = stationary(samples=2)
    half = math.pi / 4.0  # base attitude: 90 degrees about world Z
    base = np.array((math.cos(half), 0.0, 0.0, math.sin(half)))
    step = 0.05 * DT / 2.0  # then spin about world X
    wx, xx = math.cos(step), math.sin(step)
    poses[0, 0, 1, 3:] = base
    w, x, y, z = base
    poses[0, 1, 1, 3:] = (wx * w - xx * x, wx * x + xx * w, wx * y - xx * z, wx * z + xx * y)
    assert np.allclose(pose_difference_link_velocities(poses, DT)[0, 0, 1, 3:], (0.05, 0.0, 0.0), atol=1e-9)


def test_quaternion_sign_flip_is_not_a_rotation():
    poses = stationary(samples=2)
    poses[0, 1, 1, 3:] = -poses[0, 0, 1, 3:]
    assert np.allclose(pose_difference_link_velocities(poses, DT), 0.0)


def test_single_sample_fails_closed():
    assert np.isnan(pose_difference_link_velocities(stationary(samples=1), DT)).all()


def test_rejects_invalid_shape_and_time_step():
    with pytest.raises(ValueError, match="shape"):
        pose_difference_link_velocities(np.zeros((9, 2, 7)), DT)
    with pytest.raises(ValueError, match="positive"):
        pose_difference_link_velocities(stationary(), 0.0)


def fake_frozen_evaluator(calls):
    def evaluate(poses, velocities, *frames, **limits):
        calls.append(np.asarray(velocities))
        speed = np.linalg.norm(np.asarray(velocities)[..., 1, :3], axis=-1)
        angular = np.linalg.norm(np.asarray(velocities)[..., 1, 3:], axis=-1)
        return {
            "depth_m": np.full(speed.shape, 0.0183),
            "relative_linear_speed_m_s": speed,
            "relative_angular_speed_rad_s": angular,
            "stable": speed <= limits["max_relative_linear_speed_m_s"],
        }

    return evaluate


def test_poses_decide_and_solver_values_stay_on_record():
    calls = []
    trace = StabilityTrace()
    evaluate = make_pose_difference_evaluator(fake_frozen_evaluator(calls), DT, trace)
    solver = np.zeros((1, 9, 2, 6))
    solver[..., 1, 1] = 0.0107
    solver[..., 1, 4] = 0.87
    decision = evaluate(stationary(), solver, "entry", min_depth_m=0.018, max_relative_linear_speed_m_s=0.005)
    assert decision["stable"].all()
    assert len(calls) == 2
    report = trace.report(DT)
    assert report["limits_changed"] is False
    assert report["windows_at_depth"] == 1
    assert report["last_sample"]["pose_difference_relative_linear_speed_m_s"] == 0.0
    assert report["last_sample"]["physx_reported_relative_linear_speed_m_s"] == pytest.approx(0.0107)
    assert report["peak_at_depth"]["physx_reported_relative_angular_speed_rad_s"] == pytest.approx(0.87)


def test_real_motion_still_fails_the_limit():
    poses = stationary()
    poses[:, :, 1, 1] = np.arange(9) * 0.006 * DT
    evaluate = make_pose_difference_evaluator(fake_frozen_evaluator([]), DT, StabilityTrace())
    decision = evaluate(poses, np.zeros((1, 9, 2, 6)), min_depth_m=0.018, max_relative_linear_speed_m_s=0.005)
    assert not decision["stable"].any()


def test_history_keeps_both_velocity_views_at_a_fixed_interval():
    evaluate = make_pose_difference_evaluator(fake_frozen_evaluator([]), DT, trace := StabilityTrace())
    solver = np.zeros((1, 9, 2, 6))
    solver[..., 1, 4] = 0.87
    for _ in range(31):
        evaluate(stationary(), solver, min_depth_m=0.018, max_relative_linear_speed_m_s=0.005)
    history = trace.report(DT)["history"]
    assert [entry["window"] for entry in history] == [1, 31]
    assert history[0]["physx_reported_relative_angular_speed_rad_s"] == pytest.approx(0.87)
    assert history[0]["pose_difference_relative_angular_speed_rad_s"] == 0.0
