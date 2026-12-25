import pytest
from numpy.testing import assert_allclose

import wavepacket as wp
import wavepacket.typing as wpt

from .helpers import adjoint_operator_test


def generator(grid: wp.grid.Grid) -> wpt.ComplexData:
    return 2 * grid.dvr_points_nd(0) + 3 * grid.dvr_points_nd(1)


def test_fail_on_invalid_generator_output(grid_2d):
    with pytest.raises(Exception):
        wp.operator.PotentialND(grid_2d, lambda grid: grid.dvr_points(0))


def test_apply_to_data(grid_2d):
    psi = wp.testing.random_state(grid_2d, 42)
    rho = wp.builder.pure_density(psi)
    potential_values = generator(grid_2d)

    op = wp.operator.PotentialND(grid_2d, generator)

    result = op.apply_to_wave_function(psi.data, 0.0)
    expected = psi.data * potential_values
    assert_allclose(result, expected, rtol=0, atol=1e-12)

    result = op.apply_from_left(rho.data, 0.0)
    expected = wp.builder.direct_product(op.apply(psi, 0.0), psi)
    assert_allclose(result, expected.data, rtol=0, atol=1e-12)

    result = op.apply_from_right(rho.data, 0.0)
    expected = wp.builder.direct_product(psi, op.apply(psi, 0.0))
    assert_allclose(result, expected.data, rtol=0, atol=1e-12)


def test_cutoff():
    dof = wp.grid.PlaneWaveDof(1, 10, 5)
    grid = wp.grid.Grid([dof, dof])
    potential_values = generator(grid)

    psi = wp.builder.unit_wave_function(grid)
    op = wp.operator.PotentialND(grid, generator, cutoff=10)
    result = op.apply_to_wave_function(psi.data, 0.0)

    small_values = potential_values < 10
    large_values = potential_values >= 10

    assert_allclose(result[small_values], potential_values[small_values], rtol=0, atol=1e-12)
    assert_allclose(result[large_values], 10, rtol=0, atol=1e-12)


def test_adjoint(grid_1d):
    real_op = wp.operator.PotentialND(grid_1d, lambda g: g.dofs[0].dvr_points)
    complex_op = wp.operator.PotentialND(grid_1d, lambda g: 1j * g.dofs[0].dvr_points)

    adjoint_operator_test(real_op)
    adjoint_operator_test(complex_op)
