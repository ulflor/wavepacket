import pytest
import wavepacket as wp


def adjoint_operator_test(op: wp.operator.OperatorBase) -> None:
    adjoint_op = op.adjoint()

    bra = wp.testing.random_state(op.grid, 42).data
    ket = wp.testing.random_state(op.grid, 9 * 7).data
    op_psi = op.apply_to_wave_function(ket, 0.0)
    adjoint_psi = adjoint_op.apply_to_wave_function(bra, 0.0)

    scalar1 = (bra.conj() * op_psi).sum()
    scalar2 = (adjoint_psi.conj() * ket).sum()
    assert scalar1 == pytest.approx(scalar2, abs=1e-12)
