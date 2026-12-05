from dataclasses import replace
import numpy as np
import pytest

from pyrobo import ChassisDynamics, DifferentialDrive, DynamicsConfig, Drag


@pytest.mark.parametrize('mode', ['track', 'coast', 'soft_stop', 'estop'])
@pytest.mark.parametrize('limits', [False, True])
@pytest.mark.parametrize('friction', [0., .06, .6])
def test_scalar_differential_matches_array_forces_states_and_all_flags(mode, limits, friction):
    rng = np.random.default_rng(830)
    config = DynamicsConfig(friction=friction, yaw_deceleration=1.6,
        enforce_acceleration_limits=limits, clamp_velocity_reference=limits,
        longitudinal_drag=Drag(1., .3, 3.), yaw_drag=Drag(.096, 0., .84))
    plant = ChassisDynamics(DifferentialDrive(), config)
    state = rng.uniform(-1, 1, (16, 10))
    state[:4, 3:5] = [[0., 0.], [1e-9, -1e-9], [1e-4, -1e-4], [-.8, .3]]
    scalar, array = state.copy(), state.copy()
    for _ in range(20):
        command = rng.uniform(-2, 2, (16, 2))
        command[:3] = 0.
        h = rng.choice([.001, .02, .08, .1])
        scalar, f1, t1, flags1 = plant._substep(scalar, command, h, mode, diagnostics=True)
        array, f2, t2, flags2 = plant._substep_array(array, command, h, mode, diagnostics=True)
        np.testing.assert_allclose(scalar, array, atol=2e-9, rtol=1e-9)
        np.testing.assert_allclose(f1, f2, atol=2e-9, rtol=1e-9)
        np.testing.assert_allclose(t1, t2, atol=2e-9, rtol=1e-9)
        assert flags1.keys() == flags2.keys()
        for key in flags1: np.testing.assert_array_equal(flags1[key], flags2[key], err_msg=key)


def test_batch_threshold_does_not_change_predictions():
    plant = ChassisDynamics(config=replace(DynamicsConfig(), substep=.1))
    states = np.tile([1., 2., .4, .5, -.3, 0., 0., .2, .1, 0.], (17, 1))
    commands = np.tile([.7, -.4], (17, 1))
    big = plant.integrate(states, commands, .37)
    for count in [1, 8, 16]:
        small = plant.integrate(states[:count], commands[:count], .37)
        np.testing.assert_allclose(small, big[:count], atol=2e-10, rtol=1e-10)


def test_custom_reference_and_drag_hooks_keep_array_semantics():
    class CustomDrive(DifferentialDrive):
        def references(self, command):
            v, w = super().references(command)
            return v*.3, w*.2

    class CustomDrag(Drag):
        def __call__(self, speed): return 2*super().__call__(speed)
        def derivative(self, speed): return 2*super().derivative(speed)

    states = np.tile([0., 0., .5, .2, .1, 0., 0., 0., 0., 0.], (4, 1))
    commands = np.tile([.3, .7], (4, 1))
    for plant in [ChassisDynamics(CustomDrive()),
                  ChassisDynamics(config=DynamicsConfig(longitudinal_drag=CustomDrag()))]:
        actual = plant._substep(states, commands, .1, 'track')[0]
        expected = plant._substep_array(states, commands, .1, 'track')[0]
        np.testing.assert_array_equal(actual, expected)
