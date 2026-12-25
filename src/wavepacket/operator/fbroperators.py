from collections.abc import Mapping
from typing import Callable, Final, override

import numpy as np

import wavepacket as wp
import wavepacket.typing as wpt

from ._clipping import clip_real
from .operatorbase import OperatorBase


class PlaneWaveFbrOperator(OperatorBase):
    """
    Base class for one-dimensional operators that are diagonal in a plane wave basis.

    The :py:class:`wavepacket.grid.PlaneWaveDof` describes an expansion of
    the wave function in plane waves. In the corresponding FBR, derivatives
    are diagonal and essentially transform into a multiplication with the
    wave vector / FBR grid.

    Functionally, this operator is identical to
    :py:class:`wavepacket.operator.FbrOperator1D`, but uses the faster FFT
    transformation instead of a matrix multiplication.

    Parameters
    ----------
    grid : wp.grid.Grid
        The grid on which the operator is defined.
    dof : wpt.IndexOrName
        The index or name of the degree of freedom along which the operator is defined.
    generator : wpt.Generator
        A callable that gives the operator value for each FBR point.
    cutoff: float | None, default None
        If set, truncate all operator values whose absolute real value is above the cutoff.
        Default is not to truncate.

    Raises
    ------
    wp.InvalidValueError
        If the supplied degree of freedom is invalid or not a plane wave expansion.

    See Also
    --------
    wp.operator.PlaneWaveFbrOperatorND: for the full-dimensional variant.
    """

    def __init__(
        self,
        grid: wp.grid.Grid,
        dof: wpt.IndexOrName,
        generator: wpt.Generator,
        cutoff: float | None = None,
    ) -> None:
        dof_index = grid.get_index(dof)

        if not isinstance(grid.dofs[dof_index], wp.grid.PlaneWaveDof):
            raise wp.BadGridError(
                f"PlaneWaveFbrOperator requires a PlaneWaveDof, but got {grid.dofs[dof_index].__class__}"
            )

        self._wf_index = dof_index
        self._ket_index = grid.normalize_index(dof_index)
        self._bra_index = grid.ndim + self._ket_index

        # shifting the data here allows us to skip the fftshift() on the input data in apply*()
        data = generator(grid.dofs[dof_index].fbr_points).copy()

        if cutoff is not None:
            data = clip_real(data, -cutoff, cutoff)

        shifted_data = np.fft.ifftshift(data)
        self._wf_data = grid.broadcast(shifted_data, dof_index)
        self._ket_data = grid.operator_broadcast(shifted_data, dof_index)
        self._bra_data = grid.operator_broadcast(shifted_data, dof_index, is_ket=False)

        self._params = (dof, data)

        super().__init__(grid, False)

    @override
    def apply_to_wave_function(self, psi: wpt.ComplexData, t: float) -> wpt.ComplexData:
        psi_fft = np.fft.fft(psi, axis=self._wf_index)
        return np.fft.ifft(psi_fft * self._wf_data, axis=self._wf_index)

    @override
    def apply_from_left(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        rho_fft = np.fft.fft(rho, axis=self._ket_index)
        return np.fft.ifft(rho_fft * self._ket_data, axis=self._ket_index)

    @override
    def apply_from_right(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        rho_fft = np.fft.ifft(rho, axis=self._bra_index)
        return np.fft.fft(rho_fft * self._bra_data, axis=self._bra_index)

    @override
    def adjoint(self):
        return PlaneWaveFbrOperator(
            self.grid, self._params[0], lambda x: np.conj(self._params[1])
        )


class CartesianKineticEnergy(PlaneWaveFbrOperator):
    """
    Operator that implements a one-dimensional kinetic energy in Cartesian coordinates.

    The form of the operator is :math:`-\\frac{1}{2m} \\ \\frac{\\partial^2}{\\partial x^2}`.
    It requires the degree of freedom to be a :py:class:`wavepacket.grid.PlaneWaveDof`.

    Parameters
    ----------
    grid : wp.grid.Grid
        The grid on which the operator is defined.
    dof_index : int
        Degree of freedom along which the operator acts
    mass : float
        The mass of the particle.
    cutoff: float | None, default=None
        If set, truncate all operator values whose absolute real value is above the cutoff.
        Default is not to truncate.

    Attributes
    ----------
    mass: float, readonly
        The mass of the particle

    Raises
    ------
    wp.InvalidValueError
        If the mass is not positive, or if the degree of freedom does not describe a
        plane wave expansion.
    """

    def __init__(
        self, grid: wp.grid.Grid, dof_index: int, mass: float, cutoff: float | None = None
    ) -> None:
        if mass <= 0:
            raise wp.InvalidValueError(f"Particle mass must be positive, but is {mass}")

        self.mass: Final[float] = mass

        super().__init__(
            grid, dof_index, lambda fbr_points: fbr_points**2 / (2 * mass), cutoff
        )


class FbrOperator1D(OperatorBase):
    """
    Base class for one-dimensional operators that are diagonal in the FBR.

    Whereas :py:class:`wavepacket.operator.Potential1D` describes potentials, which
    can be multiplied with a wave function or density operator at each grid point,
    this class describes operators that can be multiplied with a state at each FBR
    grid point. Examples would be a rotational kinetic energies along individual
    degrees of freedom.

    The numerics boil down to a matrix multiplication along the respective
    degree of freedom. For a faster alternative along plane wave degrees of freedom,
    see :py:class:`wavepacket.operator.PlaneWaveFbrOperator`

    Parameters
    ----------
    grid : wp.grid.Grid
        The grid on which the operator is defined.
    dof : wpt.IndexOrName
        Index / Name of degree of freedom along which the operator acts
    generator : wpt.Generator
        A callable that gives the operator value for each FBR point.
    cutoff: float | None, default None
        If set, truncate all operator values whose absolute real value is above the cutoff.
        Default is not to truncate.
    """

    def __init__(
        self,
        grid: wp.grid.Grid,
        dof: wpt.IndexOrName,
        generator: wpt.Generator,
        cutoff: float | None = None,
    ) -> None:
        dof_index = grid.get_index(dof)
        dof_obj = grid.dofs[dof_index]

        fbr_values = generator(dof_obj.fbr_points).copy()
        if cutoff is not None:
            fbr_values = clip_real(fbr_values, -cutoff, cutoff)

        matrix = np.diagflat(fbr_values)
        matrix = dof_obj.from_fbr(matrix, 0)
        matrix = dof_obj.from_fbr(matrix, 1, False)

        self._ket_index = grid.normalize_index(dof_index)
        self._bra_index = grid.ndim + self._ket_index
        self._matrix = matrix

        self._params = (dof, fbr_values)

        super().__init__(grid, False)

    @override
    def apply_to_wave_function(self, psi: wpt.ComplexData, t: float) -> wpt.ComplexData:
        swapped_psi = np.swapaxes(psi, 0, self._ket_index)
        result = np.tensordot(self._matrix, swapped_psi, (1, 0))
        return np.swapaxes(result, 0, self._ket_index)

    @override
    def apply_from_left(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        swapped_rho = np.swapaxes(rho, 0, self._ket_index)
        result = np.tensordot(self._matrix, swapped_rho, (1, 0))
        return np.swapaxes(result, 0, self._ket_index)

    @override
    def apply_from_right(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        swapped_rho = np.swapaxes(rho, 0, self._bra_index)
        result = np.tensordot(self._matrix, swapped_rho, (0, 0))
        return np.swapaxes(result, 0, self._bra_index)

    @override
    def adjoint(self):
        return FbrOperator1D(self.grid, self._params[0], lambda x: np.conj(self._params[1]))


class RotationalKineticEnergy(FbrOperator1D):
    """
    Convenience class that implements a typical rotational kinetic energy term.

    The form of the operator is :math:`-\\frac{\\hat L^2}{2I}`
    in terms of the angular momentum operator and a moment of inertia.
    It requires the degree of freedom to be a :py:class:`wavepacket.grid.SphericalHarmonicsDof`.

    Parameters
    ----------
    grid : wp.grid.Grid
        The grid on which the operator is defined.
    dof_index : int
        Degree of freedom along which the operator acts
    inertia : float
        The fixed moment of inertia of the rotor.
    cutoff: float | None, default None
        If set, truncate all operator values whose absolute real value is above the cutoff.
        Default is not to truncate.

    Attributes
    ----------
    inertia: float, readonly
        The fixed moment of inertia of the rotor.

    Raises
    ------
    wp.InvalidValueError
        If the moment of inertia is not positive, or if the degree of freedom does not describe a
        spherical harmonics expansion.
    """

    def __init__(
        self, grid: wp.grid.Grid, dof_index: int, inertia: float, cutoff: float | None = None
    ) -> None:
        if inertia <= 0:
            raise wp.InvalidValueError(f"Moment of inertia must be positive, but is {inertia}")

        if not isinstance(grid.dofs[dof_index], wp.grid.SphericalHarmonicsDof):
            raise wp.BadGridError(
                f"Degree of freedom should be a SphericalHarmonicsDof, but is {grid.dofs[dof_index].__class__}"
            )

        self.inertia: Final[float] = inertia

        super().__init__(
            grid,
            dof_index,
            lambda fbr_points: fbr_points * (fbr_points + 1) / (2 * inertia),
            cutoff=cutoff,
        )


class PlaneWaveFbrOperatorND(OperatorBase):
    """
    Class that implements a multidimensional operator in momentum space.

    The operator performs an FFT over all degrees of freedom expanded in plane waves,
    multiplies the wave function with submitted data at each grid point, and transforms
    back.

    The main purpose of this operator over py:class`wp.operator.PlaneWaveFbrOperator`
    is efficiency. Instead of transforming each degree of freedom and multiplying with a
    one-dimensional potential in FBR, a multidimensional transformation is considerably faster.
    The other reason is compactness, because you only need to define a single operator.

    Parameters
    ----------
    grid: wp.grid.Grid
        The grid on which the operator is defined.
    generator: Callable[[wp.grid.Grid], wpt.ComplexData]
        The generator for the operator values. It gets the grid as input and returns
        a full-dimensional tensor to be multiplied with the state at each grid point.
    cutoff: float | None, default None
        If set, truncate all operator values whose absolute real value is above the cutoff.

    Raises
    ------
    wp.BadGridError
        Raised if the grid has no plane wave degree of freedom.
        This operator is pointless for such a grid.

    See Also
    --------
    wp.operator.PlaneWaveFbrOperator: for the one-dimensional variant.
    """

    def __init__(
        self,
        grid: wp.grid.Grid,
        generator: Callable[[wp.grid.Grid], wpt.ComplexData],
        cutoff: float | None = None,
    ) -> None:
        if not any(isinstance(d, wp.grid.PlaneWaveDof) for d in grid.dofs):
            raise wp.BadGridError(
                "PlaneWaveFbrOperatorND requires at least one PlaneWaveDof in the grid."
            )

        self._axes = [
            n for n, d in enumerate(grid.dofs) if isinstance(d, wp.grid.PlaneWaveDof)
        ]
        self._bra_axes = [n + grid.ndim for n in self._axes]

        unit_shape = len(grid.dofs) * (1,)
        data = generator(grid).copy()
        assert data.shape == grid.shape

        if cutoff is not None:
            data = clip_real(data, -cutoff, cutoff)

        self._wf_data = data
        self._ket_data = data.reshape(data.shape + unit_shape)
        self._bra_data = data.reshape(unit_shape + data.shape)

        self._wf_data = np.fft.ifftshift(self._wf_data, axes=self._axes)
        self._ket_data = np.fft.ifftshift(self._ket_data, axes=self._axes)
        self._bra_data = np.fft.ifftshift(self._bra_data, axes=self._bra_axes)

        self._params = data

        super().__init__(grid, False)

    @override
    def apply_to_wave_function(self, psi: wpt.ComplexData, t: float) -> wpt.ComplexData:
        psi_fft = np.fft.fftn(psi, axes=self._axes)
        return np.fft.ifftn(self._wf_data * psi_fft, axes=self._axes)

    @override
    def apply_from_left(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        rho_fft = np.fft.fftn(rho, axes=self._axes)
        return np.fft.ifftn(self._ket_data * rho_fft, axes=self._axes)

    @override
    def apply_from_right(self, rho: wpt.ComplexData, t: float) -> wpt.ComplexData:
        rho_fft = np.fft.ifftn(rho, axes=self._bra_axes)
        return np.fft.fftn(rho_fft * self._bra_data, axes=self._bra_axes)

    @override
    def adjoint(self):
        return PlaneWaveFbrOperatorND(self.grid, lambda g: np.conj(self._params))


class CartesianKineticEnergyND(PlaneWaveFbrOperatorND):
    """
    Implementation of a multidimensional kinetic energy in Cartesian coordinates.

    The form of the operator is :math:`\sum_i -\\frac{1}{2m_i} \\ \\frac{\\partial^2}{\\partial x_i^2}`,
    where the sum runs over multiple degrees of freedom.
    It requires the degrees of freedom to be a :py:class:`wavepacket.grid.PlaneWaveDof`.
    You could achieve the same result by summing multiple instances of
    :py:class`wavepacket.operator.CartesianKineticEnergy`, except that the multidimensional
    expression is more compact to write down and has better truncation.

    Parameters
    ----------
    grid : wp.grid.Grid
        The grid on which the operator is defined.
    masses : Mapping[wpt.IndexOrName, float]
        The mass along each degree of freedom.
        The operator acts only on those degrees that are listed here.
    cutoff: float | None, default=None
        If set, truncate all operator values whose absolute real value is above the cutoff.
        Default is not to truncate.

    Raises
    ------
    wp.InvalidValueError
        If any mass is not positive, or if the degree of freedom is invalid or does not describe a
        plane wave expansion.
    """

    def __init__(
        self,
        grid: wp.grid.Grid,
        masses: Mapping[wpt.IndexOrName, float],
        cutoff: float | None = None,
    ) -> None:
        if not masses:
            raise wp.InvalidValueError("Cartesian kinetic energy requires at least one mass.")
        for key in masses:
            index = grid.get_index(key)
            if not isinstance(grid.dofs[index], wp.grid.PlaneWaveDof):
                raise wp.InvalidValueError(f"Dof '{key}' is not a PlaneWaveDof.")
            if masses[key] <= 0:
                raise wp.InvalidValueError(f"Mass must be positive, but was '{masses[key]}'.")

        def generator(g: wp.grid.Grid) -> wpt.ComplexData:
            result = np.zeros(g.shape)
            for dof_label, mass in masses.items():
                result += g.fbr_points_nd(dof_label) ** 2 / (2 * mass)
            return result

        super().__init__(grid, generator, cutoff)
