Architecture overview
=====================

Common concepts
---------------

The focus of Wavepacket is on flexible setups of simple quantum systems.
To get there, the code ended up with a few common concepts.

* To abstract away the difference between wave functions and density operators,
  a class :py:class:`wavepacket.grid.State` has been introduced.
* Most utility functions and classes can operate on wave functions as well as
  density operators transparently.

  Where the difference can lead to confusion and errors, functionality may not be offered.
  For example, the wave function norm is the square root of the
  of the corresponding density operator (trace) norm. This has been extremely confusing
  when switching between the two objects, so Wavepacket does not offer a `norm()`
  function, it offers :py:func:`wavepacket.trace` instead,
* Classes in Wavepacket are immutable after creation.
  This allows you to recycle objects without side effects; for example,
  when you have set up a Hamiltonian for the field-free case, you can
  sum it with the laser interaction to get the Hamiltonian  for the system with a laser field.
  All classes and packages follow a strict hierarchy as described in the subsequent section.

  The Python interpreter does not always guarantee this immutability,
  and we did not cover every potential pitfall. Avoid breaking this guarantee, however,
  because doing so can corrupt object consistency (and therefore results) in
  subtle ways. In particular, if you create a :py:class:`wavepacket.grid.State`
  directly from a numpy array (very advanced use case), forget about this array and
  do not modify it afterwards.


Main classes
------------

From the bottom up, the main class hierarchy in Wavepacket is as follows:

* :py:class:`wavepacket.grid.DofBase`

    This class describes the basis expansion / grid representation along a single degree
    of freedom (DOF).

* :py:class:`wavepacket.grid.Grid`

    Multiple degrees of freedom can be combined into a multidimensional expansion / grid.

* :py:class:`wavepacket.grid.State`

    Once a grid is set up, you can define wave functions or density operators on this grid.

* :py:class:`wavepacket.operator.OperatorBase`

    You can also define operators on the grid, which take the coefficient vector of a state,
    and transform it into another coefficient vector.

* :py:class:`wavepacket.expression.ExpressionBase`

    From operators, you build up (the right-hand side of) an equation of motion as a
    sum of expressions. The expression also defines the state on which to act (in contrast
    to the operator that is flexible in its use).

* :py:class:`wavepacket.solver.SolverBase`

    Once you have defined the equation of motion, you can solve it.


Packages
--------

Wavepacket is split into several subpackages with hierarchical dependencies.
From lowest to highest layer, these are:

:py:mod:`wavepacket.grid`
    Contains all classes that describe the representation of a state (the grid),
    These include degrees of freedom, :py:class:`wavepacket.grid.Grid` itself,
    and the class :py:class:`wavepacket.grid.State`.

:py:mod:`wavepacket.builder`
    Contains functions to generate an initial wave function or density operator.
    These functions require a grid on which to create the state.

:py:mod:`wavepacket.special`
    Contains special functions. These are mostly typical pulse shapes
    like squared sine shapes, or typical shapes for initial wave functions,
    such as Spherical harmonics.

:py:mod:`wavepacket.operator`
    Contains operator classes. Operators are always defined on a specific grid,
    hence this module requires the grid module.

:py:mod:`wavepacket.expression`
    Contains classes that define differential equations.
    These can be a Schroedinger equation or various Liouvillians.
    As these entities wrap an operator, this module requires the operator module.

:py:mod:`wavepacket.solver`
    Contains actual Solvers for the differential equations.
    Hence, this module requires knowledge of the expression module.


Three other modules stand apart from this hierarchy:

* :py:mod:`wavepacket.unit` defines factors to convert data that is not in atomic units.
* :py:mod:`wavepacket.typing` contains definitions for type hinting.
* :py:mod:`wavepacket.testing` contains some test helpers,
  for example :py:func:`wavepacket.testing.assert_close` to compare two states with each other.
* The top-level package holds exception classes and general utility functions,
  such as :py:func:`wavepacket.trace` or :py:func:`wavepacket.expectation_value`.

With these concepts in mind, most functionality should be readily explorable.
