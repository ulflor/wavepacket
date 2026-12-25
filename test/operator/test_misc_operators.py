from typing import Tuple

import numpy as np
import pytest
from numpy.testing import assert_allclose

import wavepacket as wp
from wavepacket.testing import assert_close

from .helpers import adjoint_operator_test


def orthogonal_states(grid: wp.grid.Grid) -> Tuple[wp.grid.State, wp.grid.State]:
    assert grid.ndim == 2
    lower_half = np.ones(grid.shape)
    lower_half[grid.dofs[0].size // 2 :, :] = 0.0

    s1 = wp.grid.State(grid, lower_half)
    s2 = wp.grid.State(grid, 1 - lower_half)

    return wp.normalize(s1), wp.normalize(s2)


def test_invalid_projection_inputs(grid_1d):
    good_state = wp.testing.random_state(grid_1d, 42)
    bad_state = wp.builder.unit_density(grid_1d)
    zero_state = wp.builder.zero_wave_function(grid_1d)

    with pytest.raises(wp.BadStateError):
        wp.operator.Projection(bad_state)

    with pytest.raises(wp.BadStateError):
        wp.operator.Projection(zero_state)

    with pytest.raises(wp.InvalidValueError):
        wp.operator.Projection([])

    with pytest.raises(wp.BadStateError):
        wp.operator.Projection([good_state, bad_state])

    with pytest.raises(wp.BadStateError):
        wp.operator.Projection([good_state, zero_state])

    other_grid = wp.grid.Grid(wp.grid.ChannelDof(2))
    other_grid_state = wp.testing.random_state(other_grid, 42)
    with pytest.raises(wp.BadGridError):
        wp.operator.Projection([good_state, other_grid_state])


def test_project_wave_function(grid_2d):
    p, q = orthogonal_states(grid_2d)
    projection = wp.operator.Projection(p)

    psi = 0.7 * p + 0.8 * q
    result = projection.apply_to_wave_function(psi.data, 0.0)
    assert_allclose(result, 0.7 * p.data, rtol=0, atol=1e-12)


def test_normalize_wave_function(grid_1d):
    p = wp.testing.random_state(grid_1d, 42)
    projection = wp.operator.Projection(p)
    other_projection = wp.operator.Projection(2 * p)

    psi = wp.testing.random_state(grid_1d, 43)
    assert_close(projection.apply(psi, 0), other_projection.apply(psi, 0), 1e-12)


def test_project_density_operator(grid_1d):
    p = wp.testing.random_state(grid_1d, 42)
    projection = wp.operator.Projection(p)

    psi = wp.testing.random_state(grid_1d, 43)
    projected = projection.apply(psi, 0.0)
    rho = wp.builder.pure_density(psi)

    result_left = projection.apply_from_left(rho.data, 0.0)
    expected_left = wp.builder.direct_product(projected, psi).data
    assert_allclose(result_left, expected_left, rtol=0, atol=1e-12)

    result_right = projection.apply_from_right(rho.data, 0.0)
    expected_right = wp.builder.direct_product(psi, projected).data
    assert_allclose(result_right, expected_right, rtol=0, atol=1e-12)


def test_project_states_onto_subspace(grid_2d):
    states = [wp.testing.random_state(grid_2d, seed) for seed in range(4)]
    states = wp.orthonormalize(states)

    subspace = states[1:]
    projection = wp.operator.Projection(subspace)

    projected = wp.builder.zero_wave_function(grid_2d)
    for s in subspace:
        projected = projected + 1.3 * s
    psi = 5.0 * states[0] + projected
    rho = wp.builder.pure_density(psi)

    got_psi = projection.apply(psi, 0)
    assert_close(got_psi, projected, 1e-12)

    expected_from_left = wp.builder.direct_product(projected, psi).data
    got_from_left = projection.apply_from_left(rho.data, 0.0)
    assert_allclose(got_from_left, expected_from_left, rtol=0, atol=1e-12)

    expected_from_right = wp.builder.direct_product(psi, projected).data
    got_from_right = projection.apply_from_right(rho.data, 0.0)
    assert_allclose(got_from_right, expected_from_right, rtol=0, atol=1e-12)


def test_non_orthogonal_states(grid_1d):
    basis = [wp.testing.random_state(grid_1d, seed) for seed in range(4)]
    orthogonal_basis = wp.orthonormalize(basis)

    projection1 = wp.operator.Projection(basis)
    projection2 = wp.operator.Projection(orthogonal_basis)
    input_state = wp.testing.random_state(grid_1d, 10)

    assert_close(projection1.apply(input_state, 0), projection2.apply(input_state, 0), 1e-12)


def test_reject_incorrectly_sized_tensor(grid_1d):
    tensor = np.ones(grid_1d.shape)
    with pytest.raises(wp.InvalidValueError):
        wp.operator.TensorOperator(grid_1d, tensor)


def test_apply_tensor_operator():
    dof1 = wp.grid.PlaneWaveDof(1, 2, 5)
    dof2 = wp.grid.ChannelDof(2)
    grid = wp.grid.Grid([dof1, dof2])

    psi = wp.testing.random_state(grid, 42)

    target_psi = wp.testing.random_state(grid, 43)
    tensor = wp.builder.direct_product(target_psi, psi).data
    const = 2j
    op = wp.operator.TensorOperator(grid, const * tensor)

    # wave function
    result = op.apply_to_wave_function(psi.data, 0)
    expected = target_psi.data * const * wp.trace(psi)
    assert_allclose(expected, result, rtol=0, atol=1e-12)

    # density operator from left
    rho = wp.builder.pure_density(psi)
    result = op.apply_from_left(rho.data, 0)
    expected = wp.builder.direct_product(target_psi, psi).data * const * wp.trace(psi)
    assert_allclose(expected, result, rtol=0, atol=1e-12)

    # density operator from right
    tensor = wp.builder.direct_product(psi, target_psi).data
    op = wp.operator.TensorOperator(grid, const * tensor)
    result = op.apply_from_right(rho.data, 0)
    expected = wp.builder.direct_product(psi, target_psi).data * const * wp.trace(psi)
    assert_allclose(expected, result, rtol=0, atol=1e-12)


def test_tensor_operator_copies_input():
    grid = wp.grid.Grid(wp.grid.PlaneWaveDof(1, 2, 5))
    tensor = np.arange(25.0).reshape(grid.operator_shape)
    op = wp.operator.TensorOperator(grid, tensor)

    tensor[:, :] = 0
    test_state = wp.testing.random_state(grid, 42)
    result = op.apply(test_state, 0)

    assert wp.trace(result) > 1e-12


def test_adjoint(grid_2d):
    psi = wp.testing.random_state(grid_2d, 1)
    projector = wp.operator.Projection(psi)
    adjoint_operator_test(projector)

    const = wp.operator.Constant(grid_2d, 1 + 1j)
    adjoint_operator_test(const)

    tensor_op = wp.operator.TensorOperator(
        grid_2d,
        (1 + 1j)
        * np.arange(grid_2d.size**2).reshape(grid_2d.operator_shape).astype(np.float64),
    )
    adjoint_operator_test(tensor_op)
