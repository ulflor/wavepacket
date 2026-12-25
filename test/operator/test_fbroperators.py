import numpy as np
import pytest
from numpy.testing import assert_allclose

import wavepacket as wp
import wavepacket.typing as wpt

from .helpers import adjoint_operator_test


def dummy_func(data: wpt.RealData) -> wpt.RealData:
    return 2.5 * data


@pytest.fixture
def grid() -> wp.grid.Grid:
    return wp.grid.Grid(
        [
            wp.testing.DummyDof(np.ones(3), np.ones(3)),
            wp.grid.PlaneWaveDof(10, 20, 10),
            wp.testing.DummyDof(np.ones(2), np.ones(2)),
        ]
    )


@pytest.fixture
def op(grid) -> wp.operator.FbrOperator1D:
    return wp.operator.FbrOperator1D(grid, 1, dummy_func)


def test_reject_bad_indices(grid):
    with pytest.raises(wp.InvalidValueError):
        wp.operator.FbrOperator1D(grid, 3, dummy_func)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.FbrOperator1D(grid, -4, dummy_func)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.FbrOperator1D(grid, "invalid", dummy_func)


def test_apply_to_wave_function(op, grid):
    dof = grid.dofs[1]
    assert isinstance(dof, wp.grid.PlaneWaveDof)
    k = dof.fbr_points[4]

    psi = wp.builder.product_wave_function(
        grid, [dummy_func, wp.special.PlaneWave(k), dummy_func]
    )

    expected = dummy_func(k) * psi.data
    got = op.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(got, expected, atol=1e-12, rtol=0)


def test_apply_to_density_operator(op, grid):
    psi = wp.testing.random_state(grid, 43)
    psi_result = op.apply(psi, 0.0)
    rho = wp.builder.pure_density(psi)

    expected_left = wp.builder.direct_product(psi_result, psi).data
    got_left = op.apply_from_left(rho.data, 0.0)
    assert_allclose(got_left, expected_left, atol=1e-12, rtol=0)

    expected_right = wp.builder.direct_product(psi, psi_result).data
    got_right = op.apply_from_right(rho.data, 0.0)
    assert_allclose(got_right, expected_right, atol=1e-12, rtol=0)


def test_negative_indices(grid):
    op_positive = wp.operator.FbrOperator1D(grid, grid.dof_names[1], dummy_func)
    op_negative = wp.operator.FbrOperator1D(grid, -2, dummy_func)
    psi = wp.testing.random_state(grid, 47)
    rho = wp.builder.pure_density(psi)

    result_positive = op_positive.apply_to_wave_function(psi.data, 0.0)
    result_negative = op_negative.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)

    result_positive = op_positive.apply_from_left(rho.data, 0.0)
    result_negative = op_negative.apply_from_left(rho.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)

    result_positive = op_positive.apply_from_right(rho.data, 0.0)
    result_negative = op_negative.apply_from_right(rho.data, 0.0)
    assert_allclose(result_positive, result_negative, atol=1e-12, rtol=0)


def test_cutoff(grid_1d):
    cutoff = 2
    raw_op = wp.operator.FbrOperator1D(grid_1d, 0, dummy_func)
    cut_op = wp.operator.FbrOperator1D(grid_1d, 0, dummy_func, cutoff=cutoff)

    dof = grid_1d.dofs[0]
    unit_psi = np.ones(grid_1d.shape)
    unit_psi = dof.from_fbr(unit_psi, 0)

    # assert the precondition that our original data is beyond the cutoff
    raw_values = raw_op.apply_to_wave_function(unit_psi, 0.0)
    raw_values = np.real(dof.to_fbr(raw_values, 0))
    assert np.any(raw_values > 1.4 * cutoff)
    assert np.any(raw_values < -1.4 * cutoff)

    cut_values = cut_op.apply_to_wave_function(unit_psi, 0.0)
    cut_values = np.real(dof.to_fbr(cut_values, 0))
    print(f"cut: {cut_values}")
    assert np.all(cut_values <= cutoff * 1.0001)
    assert np.all(cut_values >= -cutoff * 1.0001)


def test_rotational_kinetic_energy_rejects_bad_arguments():
    bad_grid = wp.grid.Grid(wp.grid.PlaneWaveDof(1, 2, 3))
    good_grid = wp.grid.Grid(wp.grid.SphericalHarmonicsDof(5, 0))

    with pytest.raises(wp.BadGridError):
        wp.operator.RotationalKineticEnergy(bad_grid, 0, 1)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.RotationalKineticEnergy(good_grid, 0, -1)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.RotationalKineticEnergy(good_grid, 0, 0)


def test_adjoint(grid_1d):
    cutoff = np.max(grid_1d.dofs[0].fbr_points) / 2
    op = wp.operator.FbrOperator1D(grid_1d, 0, lambda x: (1 + 1j) * x, cutoff=cutoff)

    adjoint_operator_test(op)
