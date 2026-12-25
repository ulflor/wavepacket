import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

import wavepacket as wp
import wavepacket.typing as wpt

from .helpers import adjoint_operator_test


def dummy_func(data: wpt.RealData) -> wpt.RealData:
    return data


@pytest.fixture
def grid() -> wp.grid.Grid:
    return wp.grid.Grid(
        [wp.grid.PlaneWaveDof(10, 20, 10), wp.testing.DummyDof(np.ones(2), np.ones(2))]
    )


@pytest.fixture
def op(grid) -> wp.operator.PlaneWaveFbrOperator:
    return wp.operator.PlaneWaveFbrOperator(grid, 0, dummy_func)


def test_reject_bad_constructor_args(grid):
    with pytest.raises(wp.InvalidValueError):
        wp.operator.PlaneWaveFbrOperator(grid, 2, dummy_func)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.PlaneWaveFbrOperator(grid, "invalid", dummy_func, 2)

    with pytest.raises(wp.BadGridError):
        wp.operator.PlaneWaveFbrOperator(grid, 1, dummy_func)


def test_apply_to_wave_function(grid, op):
    k = 3 * 2 * math.pi / 10.0
    psi = wp.builder.product_wave_function(grid, [wp.special.PlaneWave(k), dummy_func])

    result = op.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(result, psi.data * k, atol=1e-12, rtol=0)


def test_apply_to_density(grid, op):
    psi = wp.testing.random_state(grid, 45)
    psi_result = op.apply(psi, 0.0)
    rho = wp.builder.pure_density(psi)

    expected_left = wp.builder.direct_product(psi_result, psi).data
    got_left = op.apply_from_left(rho.data, 0.0)
    assert_allclose(got_left, expected_left, atol=1e-12, rtol=0)

    expected_right = wp.builder.direct_product(psi, psi_result).data
    got_right = op.apply_from_right(rho.data, 0.0)
    assert_allclose(got_right, expected_right, atol=1e-12, rtol=0)


def test_negative_indices(grid):
    op_positive = wp.operator.PlaneWaveFbrOperator(grid, grid.dof_names[0], dummy_func)
    op_negative = wp.operator.PlaneWaveFbrOperator(grid, -2, dummy_func)
    psi = wp.testing.random_state(grid, 42)
    rho = wp.builder.pure_density(psi)

    result_positive = op_positive.apply_to_wave_function(psi.data, 0.0)
    result_negative = op_negative.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)

    result_positive = op_positive.apply_from_left(rho.data, 0.0)
    result_negative = op_negative.apply_from_left(rho.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)

    result_positive = op_positive.apply_from_right(rho.data, 00)
    result_negative = op_negative.apply_from_right(rho.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)


def test_cutoff(grid_1d):
    cutoff = 0.5
    raw_op = wp.operator.PlaneWaveFbrOperator(grid_1d, 0, dummy_func)
    cut_op = wp.operator.PlaneWaveFbrOperator(grid_1d, 0, dummy_func, cutoff)

    dof = grid_1d.dofs[0]
    unit_psi = np.ones(grid_1d.shape)
    unit_psi = dof.from_fbr(unit_psi, 0)

    # assert the precondition that our original data is beyond the cutoff
    raw_values = raw_op.apply_to_wave_function(unit_psi, 0.0)
    raw_values = np.real(dof.to_fbr(raw_values, 0))
    assert np.any(raw_values > 2 * cutoff)
    assert np.any(raw_values < -2 * cutoff)

    cut_values = cut_op.apply_to_wave_function(unit_psi, 0.0)
    cut_values = np.real(dof.to_fbr(cut_values, 0))
    print(f"cut: {cut_values}")
    assert np.all(cut_values <= cutoff * 1.0001)
    assert np.all(cut_values >= -cutoff * 1.0001)


def test_cartesian_kinetic_energy_rejects_bad_arguments(grid_1d):
    with pytest.raises(wp.InvalidValueError):
        wp.operator.CartesianKineticEnergy(grid_1d, 0, -1)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.CartesianKineticEnergy(grid_1d, 0, 0)


def test_adjoint(grid_1d):
    cutoff = np.max(grid_1d.dofs[0].fbr_points) / 2
    op = wp.operator.PlaneWaveFbrOperator(grid_1d, 0, lambda x: (1 + 1j) * x, cutoff=cutoff)

    adjoint_operator_test(op)
