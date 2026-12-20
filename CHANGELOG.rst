=========
ChangeLog
=========

0.7
---

Breaking changes:

Major changes:

New documentation / examples:

Minor changes:

Bug fixes:

0.6
---

Breaking changes:

- Dropped support for Python 3.11

- renamed some function arguments from "dof_index" to "dof"; this affects those
  that now accept degree of freedom names in addition to indices.

Major changes:

- (#57) Added a "filter" argument to the propagate() function that allows modification
        of the state after each propagation time step.

- (#28) Added a SubspaceTransformation to transform into a subspace
        spanned by a basis, for example, by a few Hamiltonian eigenstates.
  - added a SubspaceTransformation class
  - added a utility function to transform operators given a Transformation
  - added a TensorOperator into which every other operator can be transformed

- (#68) Added a package with standard unit conversions

- (#71) You can assign names to degrees of freedom in a grid.
        These are used for output (plotting, logging), and for
        optional more readable referencing the degree of freedom in lieu of indices.

- (#10) Added classes for multidimensional potentials, and multidimensional operators in
        (plan-wave) FBR, in particular CartesianKineticEnergyND.

New documentation / examples:

- (#57) Relaxation tutorial demonstrates automatic normalization using a filter.
- (#57) Chebychev tutorial demonstrates how to add absorbing boundary conditions
        using a filter

Minor changes:

- (#51) Lots of typing improvements and static checker fixes after upgrade to
        Python 3.12
- (#61) Added mypy settings
- (#71) Channel operators throw more often on errors (invalid channels)
- (#71) The grid class got a "ndim" property for the number of dimensions / degrees of freedom
- (#10) The grid class got new functions dvr_points_nd() and fbr_points_nd()
- (#10) Non-physical density operators with negative diagonal entries have their trace calculated correcly.
- (#72) upgraded documentation dependencies

Bug fixes:

- (#61) Fixed some incorrect handling of "t = None"
        fixed changing argument names when overriding a function

0.5
---

Breaking changes:

Major changes:

- (#39) Added a PartialTraceTransformation to trace out all but one degree of freedom

- (#25) Added coupled channels consisting of a degree of freedom, a transformation,
  two operators and a few convenience functions.

New documentation / examples:

- (#39) Effect of an environment on system states (decoherence) for a simple example
- (#25) Introduction and usage of coupled channels

Minor changes:

- documented use of atomic units in the code

Bug fixes:

- (#63) removed some warnings due to incorrect formula escaping
  - fixed a type error with recent scipy versions when using a SphericalHarmonicsDof
- (#41) fixed broken references in the documentation

0.4.1
-----

Minor changes:

- (#56) Added acceptance / regression tests, also for CI

Bug fixes:

- The SinSquare function had an incorrect implementation without the "square" part

- population() could return complex values for density operators.
  The imaginary part was negligible, but the type was still wrong.
  The return values are also no longer (negligible) negative values.

- log() calculated <x> only for the first degree of freedom,
  and reported it for all other degrees of freedom as well.
  Also, fixed a typo in the output.

- Stacked1DPlot threw an exception if you exceeded the number of plots.
  It now overwrites the last plot as it is documented.

0.4
---

Breaking changes:

- (#44) Moved functionality around: all utility functions are in the main namespace,
    all callables in a new "special" namespace.
- (#55) Swapped arguments for plotting functions to be consistent with how
    solver.propagate() returns them

Major changes:

- (#37) Added contour plots for two-dimensional systems.
- (#35) Added documentation on the convergence of equally-spaced grids
  and absorbing boundary conditions
- (#48) Added documentation on the convergence of ODE solvers

Minor changes:

- (#52) added unit_wave_function() to generate a wave function consisting of ones
- (#43) copied some user input arrays to avoid accidental side effects
- (#37) When calculating the density, you can optionally calculate the reduced
  density along some degree of freedom.
- (#37) When plotting data, the potentials are evaluated at the time of plotting.
  This may be interesting for time-dependent potentials.
- (#55) Gaussian accepts floats, not only arrays, and can be used for pulse shapes
- (#55) Comprehensible error message when adding an incorrect object to an operator
- (#16) Added code coverage and black+isort formatting

Bug fixes:

- (#35) 1D plots calculated abs(energy) instead of real(energy),
  and did not treat unnormalized wave functions correctly.
- (#48) The calculation of the population lacked an abs(), so the populations could
  be negative.
- (#16) SoftRectangularFunction had no soft turnoff
- Random wave functions were set up in the DVR, not in the default representation.
  In general, this should cause an incorrect norm, but could change results in more
  subtle ways.

0.3
---

- (#32) added ChebychevSolvers
  - added a ChebychevSolver for real-time propagation
  - added RelaxationSolver for imaginary-time propagation
  - added function to normalize a state
  - Added various documentation on Chebychev solver use, relaxation,
    and polynomial solver theory

- (#24) added ExpressionSum and OneSidedLiouvillian for more complex expressions

- (#31) added diagonalize() function for operator eigenstates and -energies

- (#11) operator truncation and systematic handling of operator time-dependence

- (#12) Added some documentation on the construction of thermal states

- (#12) Changed the implementation of builder.random_wave_function();
  it now constructs random numbers exp(i * phi) because these are more useful.

- (#13) Tutorials and demos also can be downloaded as Jupyter notebooks
  and mostly render fine as notebooks.

- significantly improved type information, simplified attributes,
  implemented some annotation best practices


0.2
---

- (#18) added spherical harmonics expansion:
  degree of freedom, operator, generator

- (#19) added time-dependent functions and laser fields as operators,
  including helper functions for sin**2 and rectangular pulses with soft turn-on

- (#20) added functionality related to projections
  - projection operator for projecting onto a state or subspace
  - population() function to easily calculate populations of target states
  - Gram-Schmidt orthogonalization and normalization

- (#21) added more initial states
  random wave functions, zero densities and wave functions, unit density
- (#21) added function grid.fbr_density() to calculate density in FBR

- (#22) 1D plotting helpers
  - added plotting classes StackedPlot1D and SimplePlot1D
  - added a tutorial on plotting

- (#23) Added a notebook with the PendularStates demos converted from the older versions

- (#15) added CI build using tox for different Python versions
        Wavepacket now supports every Python >= 3.11


0.1
---

Initial release.

Scope is the simulation of a harmonic oscillator with an ordinary ODE solver,
plus a bit of introductory documentation and a demo.

That is, infrastructure, not so much content.
