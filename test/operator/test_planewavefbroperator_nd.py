import numpy as np
from numpy.testing import assert_allclose
import pytest

import wavepacket as wp
from wavepacket.operator import (
    CartesianKineticEnergy,
    CartesianKineticEnergyND,
    PlaneWaveFbrOperatorND,
)
import wavepacket.typing as wpt


def gen_1d(x: wpt.RealData) -> wpt.RealData:
    return x


def gen_nd(grid: wp.grid.Grid) -> wpt.ComplexData:
    if len(grid.dofs) == 3:
        return grid.fbr_points_nd(0) - 0.5j * grid.dvr_points_nd(1) - grid.fbr_points_nd(2)
    else:
        assert len(grid.dofs) == 2
        return grid.fbr_points_nd(0) + grid.fbr_points_nd(1)


def test_reject_wrong_grid_shape(grid_2d):
    with pytest.raises(Exception):
        PlaneWaveFbrOperatorND(grid_2d, lambda g: g.dofs[0].dvr_points)


def test_reject_non_fft_grid():
    dof = wp.grid.SphericalHarmonicsDof(5, 0)
    grid = wp.grid.Grid([dof, dof])

    with pytest.raises(wp.BadGridError):
        PlaneWaveFbrOperatorND(grid, lambda g: g.dvr_points_nd(0))


def test_apply_operator():
    dof = wp.grid.PlaneWaveDof(-10, 10, 18)
    rot = wp.grid.SphericalHarmonicsDof(5, 0)
    grid = wp.grid.Grid([dof, rot, dof])

    psi = wp.testing.random_state(grid, 7 * 9)
    psi /= np.sqrt(wp.trace(psi))
    rho = wp.builder.pure_density(psi)

    ref = (
        wp.operator.PlaneWaveFbrOperator(grid, 0, gen_1d)
        - 0.5j * wp.operator.Potential1D(grid, 1, gen_1d)
        - wp.operator.PlaneWaveFbrOperator(grid, 2, gen_1d)
    )
    op = PlaneWaveFbrOperatorND(grid, gen_nd)
    op_psi = op.apply(psi, 0.0)

    result = op.apply_to_wave_function(psi.data, 0.0)
    expected = ref.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(result, expected, rtol=0, atol=1e-12)

    result = op.apply_from_left(rho.data, 0.0)
    expected = wp.builder.direct_product(op_psi, psi).data
    assert_allclose(result, expected, rtol=0, atol=1e-12)

    result = op.apply_from_right(rho.data, 0.0)
    expected = ref.apply_from_right(rho.data, 0.0)
    assert_allclose(result, expected, rtol=0, atol=1e-12)

    # Just for completeness, let us take a final test
    op_rho = wp.grid.State(grid, op.apply_from_left(rho.data, 0.0))
    rho_op = wp.grid.State(grid, op.apply_from_right(rho.data, 0.0))
    exp_op = wp.expectation_value(op, psi, 0.0)
    assert_allclose(wp.trace(op_rho), exp_op, rtol=0, atol=1e-12)
    assert_allclose(wp.trace(op_rho), wp.trace(rho_op), rtol=0, atol=1e-12)


def test_cutoff():
    dof = wp.grid.PlaneWaveDof(-10, 10, 10)
    grid = wp.grid.Grid([dof, dof])
    cutoff = 0.1

    def from_fbr(data):
        tmp = dof.from_fbr(data, 0)
        return dof.from_fbr(tmp, 1)

    def to_fbr(data):
        tmp = dof.to_fbr(data, 0)
        return dof.to_fbr(tmp, 1)

    data = from_fbr(np.ones(grid.shape) / np.sqrt(grid.size))
    psi = wp.grid.State(grid, data)
    assert wp.trace(psi) == pytest.approx(1, abs=1e-12)

    # Make sure our uncut operator has values well outside the truncation range
    op_raw = PlaneWaveFbrOperatorND(grid, gen_nd)
    psi_raw = op_raw.apply_to_wave_function(psi.data, 0.0)

    psi_raw_fbr = np.real(to_fbr(psi_raw))
    assert np.any(psi_raw_fbr > 2 * cutoff)

    # now truncate
    op_truncated = PlaneWaveFbrOperatorND(grid, gen_nd, cutoff=cutoff)
    psi_truncated = op_truncated.apply_to_wave_function(psi.data, 0.0)

    psi_truncated_fbr = np.real(to_fbr(psi_truncated))
    assert np.all(psi_truncated_fbr < 1.001 * cutoff)
    assert np.all(psi_truncated_fbr > -1.001 * cutoff)


def test_cartesian_kinetic_energy_rejects_bad_args():
    dof = wp.grid.PlaneWaveDof(-10, 10, 5)
    rot = wp.grid.SphericalHarmonicsDof(5, 0)
    grid = wp.grid.Grid([dof, rot, dof])

    with pytest.raises(wp.InvalidValueError):
        CartesianKineticEnergyND(grid, {})

    with pytest.raises(wp.InvalidValueError):
        CartesianKineticEnergyND(grid, {"3": 1.2})

    with pytest.raises(wp.InvalidValueError):
        CartesianKineticEnergyND(grid, {1: 2.0})

    with pytest.raises(wp.InvalidValueError):
        CartesianKineticEnergyND(grid, {0: -1.0})
    with pytest.raises(wp.InvalidValueError):
        CartesianKineticEnergyND(grid, {0: 0.0})


def test_cartesian_kinetic_energy(grid_2d):
    psi = wp.testing.random_state(grid_2d, 2)
    rho = wp.builder.pure_density(psi)

    op = CartesianKineticEnergyND(grid_2d, {0: 1.0, 1: 2.0})
    ref_op = CartesianKineticEnergy(grid_2d, 0, 1.0) + CartesianKineticEnergy(grid_2d, 1, 2.0)

    psi_op = op.apply_to_wave_function(psi.data, 0.0)
    psi_ref = ref_op.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(psi_op, psi_ref, rtol=0, atol=1e-12)

    rho_op = op.apply_from_left(rho.data, 0.0)
    rho_ref = ref_op.apply_from_left(rho.data, 0.0)
    assert_allclose(rho_op, rho_ref, rtol=0, atol=1e-12)

    rho_op = op.apply_from_right(rho.data, 0.0)
    rho_ref = ref_op.apply_from_right(rho.data, 0.0)
    assert_allclose(rho_op, rho_ref, rtol=0, atol=1e-12)
