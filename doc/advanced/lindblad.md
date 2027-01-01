---
file_format: mystnb
kernelspec:
    name: python3
---

# Lindblad equations

## When (not) to use Lindblad equations

The generic form of the Lindblad equation is

$$
    \dot \rho(t) = -\imath [\hat H_s^{\mathrm{eff}}, \rho(t)]
        + \gamma (\hat L \hat \rho \hat L^\dagger - \frac{1}{2} [\hat L^\dagger \hat L, \hat \rho]_+)
$$

in terms of a jump operator $\hat L$ and relaxation rate $\gamma$.
You can model different channels by using multiple jump operators and relaxation rates.
The system Hamiltonian is also modified by the environment (e.g., Lamb shift),
although this may not always be considered.

Before blindly applying Lindblad equations to all sorts of problems,
be aware where you are in the space of possible theories.
To arrive at the Lindblad quantum master equation, we have approximated most severely.
In the standard derivation from first principles (TODO: References), we assume that:

* the total state of the universe is a direct product of a system density and a thermalized environment
  with only minor perturbations.
* these perturbations can be treated within second-order perturbation theory
* the environment has no memory (Markov approximation)
* non-resonant terms can be ignored.

These severe approximations are the major drawback of the Lindlad equations.
One consequence is that Lindblad equations can have unphysical properties,
for example, they may not be invariant under a coordinate translation.

One might wonder why we should even consider using a Lindblad equation.
First of all, Lindblad equations are relatively simple to set up compared to,
for example, non-Markovian master equations.
They are also the only quantum master equation whose time evolution superoperator fulfills
$\mathcal{U}(t, t_0) = \mathcal{U}(t, t_1) \mathcal{U}(T-1, t_0) (t_0 \leq t_1 \leq t)$.
That is, the time evolution depends only on the system density, not on additional memory terms,
which makes Lindblad equations attractive for analytical studies.
Finally, dephasing (loss of coherence) and relaxation (relaxation to thermal equilibrium) can be
modeled separately, which improves the understanding of relevant processes.

Given these advantages and disadvantages,
we suggest that you use Lindblad equations for extending analytical results,
or for adding "some environment effects" to an isolated system.
Try to avoid Lindblad equations with multiple or time-dependent jump operators,
or with too detailed bath models; chances are you optimize on the wrong
level of approximation.
If, for example, you have a good ab initio model for the bath,
using MCTDH is both more accurate _and_ more direct (TODO: find a good reference).


## Demo system

As simple but non-trivial example system, we use the trusty harmonic oscillator.

```{code-cell}
import numpy as np
import wavepacket as wp

dof = wp.grid.PlaneWaveDof(-10, 10, 96)
grid = wp.grid.Grid(dof)

kinetic = wp.operator.CartesianKineticEnergy(grid, 0, mass=1, cutoff=40)
potential = wp.operator.Potential1D(grid, 0, lambda x: 0.5 * x**2, cutoff=40)
hamiltonian = kinetic + potential

left = wp.special.Gaussian(-5, 0, rms=0.5)
right = wp.special.Gaussian(5, 0, rms=0.5)
psi0 = math.sqrt(0.5) * (
        wp.builder.product_wave_function(grid, left)
        + wp.builder.product_wave_function(grid, right)
)
rho0 = wp.builder.pure_density(psi0)
```

To enforce coherence effects, we have chosen two displaced Gaussians.

```{code-cell}
free_sys = wp.expression.CommutatorLiouvillian(hamiltonian)
solver = wp.solver.OdeSolver(free_sys, math.pi * 7 / 9)
plotter = wp.plot.StackedPlot1D(5, psi0, potential, hamiltonian)
for t, rho in solver.propagate(rho0, 0, 4):
    plotter.plot(t, rho)
```

Now let us check how this system fares in a thermal environment

## Pure relaxation

Lindblad equations allow us to separate relaxation effects (i.e., population transfer) from
pure dephasing (i.e., loss of coherence).
It can be checked that a non-diagonal entry in the jump operator, $L_{mn} (m \neq n)$,
causes a population transfer from state n to m with a rate $\Gamma_{m\to n} = \gamma L_{mn}^2$.

As first attempt, let us try out the coordinate operator as jump operator; in the
energy eigenstate representation, only the first off-diagonals are non-zero, so we would
expect successive  relaxation between neighboring eigenstates.

```{code-cell}
x = wp.operator.Potential1D(grid, 0, lambda x: x)

lindblad = wp.expression.LindbladLiouvillian(x, 1.0)

solver = wp.solver.OdeSolver(free_sys + lindblad, math.pi * 7 / 9)
plotter = wp.plot.StackedPlot1D(5, psi0, potential, hamiltonian)
for t, rho in solver.propagate(rho0, 0, 4):
    plotter.plot(t, rho)
```

These results are odd.
Most importantly, the average energy _increases_ significantly.
Also, the final state has a double-peak structure,
significantly different from the Gaussian state that we expect in thermal equilibrium.

What went wrong?
Well, this specific Lindblad equation does not push the system state to thermal equilibrium.
Formally, we can introduce this property through a detailed balance condition;
for a thermal initial state, the rates to and from a given energy eigenstate should cancel,
$\Gamma_{n\to m} \rho_{nn} = \Gamma_{m\to n} \rho_{mm}$.
Side note: This equation only needs to hold for the total transition rates,
but formulas get easier if we require this for every single transition.
Rearranging the terms and assuming only transitions between neighboring eigenstates gives

$$
    \frac{L_{n,n+1}}{L_{n+1,n}} = \mathrm{e}^{-\beta/2 (E_{n+1} - E_n)}
    .
$$

Now we run into an interesting problem.
The detailed balance condition is defined in the basis of energy eigenstates,
so we need to set up the jump operator in this basis.
Setting up a Lindblad equation always requires an expensive diagonalization of the Hamiltonian,
or a good approximation of these.

The first 40 states are sufficient for a faithful representation of the initial state,
so we truncate the basis to speed up the calculations.
We denote objects in the truncated basis by the suffix _red(uced).
If you dig through the complex setup, you can see that the original basis is only used
for the initial setup, and for plotting the results.

```{code-cell}
def relaxation_matrix(energies, beta):
    N = len(energies)
    matrix = np.zeros([N, N])
    for lower in range(N-1):
        matrix[lower, lower+1] = np.sqrt(lower+1)
        matrix[lower+1, lower] = np.sqrt(lower+1) * np.exp(-beta/2 * (energies[lower+1] - energies[lower]))
    return matrix

energy_and_states = [x for x in wp.diagonalize(hamiltonian)]
states = [s for E, s in energy_and_states[:40]]
energies = [E for E, s in energy_and_states[:40]]

trafo = wp.grid.SubspaceTransformation(states)
hamiltonian_red = wp.grid.Potential1D(trafo.target_grid, lambda _: np.array(energies))
rho0_red = trafo.transform(rho0)

beta = 0.25
jump_operator = wp.operator.TensorOperator(trafo.target_grid, relaxation_matrix(energies, beta))
liouvillian = (wp.expression.CommutatorLiouvillian(hamiltonian_red)
    + wp.expression.LindbladLiouvillian(jump_operator, gamma=0.1))

solver = wp.solver.OdeSolver(liouvillian, math.pi * 7 / 9)
plotter = wp.plot.StackedPlot1D(5, psi0, potential, hamiltonian)
for t, rho_red in solver.propagate(rho0_red, 0, 4):
    rho = trafo.transform_back(rho_red)
    plotter.plot(t, rho)
```

The plots demonstrate how the state rapidly looses energy and thermalizes while retaining still
some coherence over the course of the relaxation.
The choice of matrix elements is based on the idea from our first guess.
We assume that the system-bath interaction is bilinear and contains the system's coordinate operator,
which is a sum of creation and annihilation operators and whose matrix elements scale with $\sqrt(n+1)$.

A final note: Be aware that the relaxation term introduces small coherence terms.
While these are negligible for most applications, this fact can be surprising.


## Pure dephasing

If the jump operator has diagonal elements, then the coherence terms of the density matrix, $\rho_{mn}$,
decay with a rate $\gamma/2 (L_{mm} - L_{nn})^2$ without any changes to the populations.
The thermalized system state is always stable because it has no off-diagonal elements in the
energy eigenstate basis.

Again, we want to remove only decoherence terms in the energy eigenstate basis,
because only this basis guarantees a time-independent final state.
The specific choice of decoherence terms is not based on any theory,
but only serves for illustration.
As an additional check, we can check the size of the coherence terms.

```{code-cell}
dephasing_op = wp.operator.Potential1D(energy_grid, 0, lambda _: np.arange(40))
liouvillian = (wp.expression.CommutatorLiouvillian(hamiltonian_red)
    + wp.expression.LindbladLiouvillian(dephasing_op, gamma=0.1)

solver = wp.solver.OdeSolver(liouvillian, math.pi * 7 / 9)
plotter = wp.plot.StackedPlot1D(5, psi0, potential, hamiltonian)
for t, rho_red in solver.propagate(rho0_red, 0, 4):
    rho = trafo.transform_back(rho_red)
    plotter.plot(t, rho)
    print(f"t={t},  max={np.abs(rho_red.data - np.diag(np.diag(rho_red.data))).max()}")
```

Because we have pure dephasing without relaxation,
the wave function remains in highly excited states.
These states typically oscillate around the origin,
and these oscillations persist even after the coherence terms are mostly gone.
