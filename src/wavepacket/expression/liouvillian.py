from enum import Enum
from typing import override

import wavepacket as wp

from .expressionbase import ExpressionBase


class CommutatorLiouvillian(ExpressionBase):
    """
    Represents a commutator expression in a Liouville von-Neumann equation.

    Given an operator `H`, this commutator expression is given by
    :math:`\\mathcal{L}(\\hat \\rho) = -\\imath (\\hat H \\hat \\rho - \\hat \\rho \\hat H)`.

    Parameters
    ----------
    op : wp.operator.OperatorBase
        The operator to commute with the density operator.

    Notes
    -----
    The extra factor of -i is added to ensure that the commutator can be directly
    plugged into a Liouville von-Neumann equation. defined as
    :math:`\\frac{\\partial \\hat \\rho}{\\partial t} = \\mathcal{L}(\\hat \\rho)`.
    If you need the raw commutator, you have to multiply the result with
    the imaginary number.
    """

    def __init__(self, op: wp.operator.OperatorBase) -> None:
        self._op = op
        super().__init__(op.time_dependent)

    @override
    def apply(self, state: wp.grid.State, t: float) -> wp.grid.State:
        if state.grid != self._op.grid:
            raise wp.BadGridError("Input state is defined on the wrong grid.")

        if not state.is_density_operator():
            raise wp.BadStateError("CommutatorLiouvillian requires a density operator.")

        left = self._op.apply_from_left(state.data, t)
        right = self._op.apply_from_right(state.data, t)
        return wp.grid.State(state.grid, -1j * (left - right))


class OneSidedLiouvillian(ExpressionBase):
    """
    An expression that simply applies an operator from the left or right of a density operator.

    This operator is basically the same as the :py:class:`wavepacket.expression.SchroedingerEquation`
    but applies the operator onto a density operator, and it lacks the factor of "-1j".

    This expression is found occasionally in the context of open quantum systems or when relaxing
    a density operator to a thermal state.

    Parameters
    ----------
    op : wp.operator.OperatorBase
        The operator to apply with the density operator.
    side: wp.expression.OneSidedLiouvillian.Side
        If the operator should be applied from the LEFT or RIGHT of the density operator.
    """

    class Side(Enum):
        LEFT = 0
        RIGHT = 1

    def __init__(self, op: wp.operator.OperatorBase, side: Side = Side.LEFT) -> None:
        self._op = op
        self._side = side

        super().__init__(op.time_dependent)

    @override
    def apply(self, state: wp.grid.State, t: float) -> wp.grid.State:
        if state.grid != self._op.grid:
            raise wp.BadGridError("Input state is defined on the wrong grid.")

        if not state.is_density_operator():
            raise wp.BadStateError("CommutatorLiouvillian requires a density operator.")

        if self._side == OneSidedLiouvillian.Side.LEFT:
            result = self._op.apply_from_left(state.data, t)
            return wp.grid.State(state.grid, result)
        else:
            result = self._op.apply_from_right(state.data, t)
            return wp.grid.State(state.grid, result)


class LindbladLiouvillian(ExpressionBase):
    """
    Liouvillian of Lindblad form.

    You can add this Liouvillian to a normal commutator to add some environment effects.
    The functional form is
    :math:`\\gamma (\\hat L \\hat \\rho \\hat L^\\dagger - \\frac{1}{2} \\{\\hat L^\\dagger \\hat L, \\hat \\rho \\})`

    Parameters
    ----------
    op: wp.operator.OperatorBase
        The operator :math:`\\hat L` to apply to the density operator.
        The operator may be time-dependent.
    gamma: float
        The relaxation rate :math:`\\gamma`.
    """

    def __init__(self, op: wp.operator.OperatorBase, gamma: float) -> None:
        self._op = op
        self._adjoint_op = op.adjoint()
        self._gamma = gamma

        super().__init__(op.time_dependent)

    def apply(self, state: wp.grid.State, t: float) -> wp.grid.State:
        if not state.is_density_operator():
            raise wp.BadStateError("LindbladLiouvillian requires a density operator.")
        if state.grid != self._op.grid:
            raise wp.BadGridError("Input state is defined on the wrong grid.")

        l_rho = self._op.apply_from_left(state.data, t)
        rho_l_dagger = self._adjoint_op.apply_from_right(state.data, t)
        term1 = self._adjoint_op.apply_from_right(l_rho, t)
        term2 = self._adjoint_op.apply_from_left(l_rho, t)
        term3 = self._op.apply_from_right(rho_l_dagger, t)

        return wp.grid.State(state.grid, self._gamma * (term1 - 0.5 * (term2 + term3)))
