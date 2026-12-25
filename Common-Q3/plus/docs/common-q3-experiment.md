# Common-energy Q3 experiment

This opt-in Python API is developed in an isolated MuMax+ 1.2.2 checkout. Standard MuMax+ ferromagnets and the default finite-difference solver keep their original APIs. Import `Q3Film` from `mumaxplus.experimental.common_q3`.

`Q3Film` represents the physical degrees of freedom on a constrained Q3 space. The independent nodal weights are the integrated basis weights multiplied by the saturation magnetization. Both sides of the refinement transition contribute to one exchange and interfacial DMI energy. The regular cuboids store the projected magnetization and supply the dipole field. They add no independent magnetic states.

- The default `reference` backend uses the archived CPU implementation to apply the stored Newell tensor to the projected state. The caller supplies a float64 kernel octant for the actual cuboid dimensions in the order xx, yy, zz, xy.
- The explicitly selected `mumax-fft` backend uses a private double-precision MuMax+ world with no periodic replicas. It stores each projected vector as a direction and a magnitude in the host carrier's `magnetization` and `msat`, then applies the existing self demagnetization FFT. The resulting field returns to the physical states by the same sparse transpose. The carrier is used for field evaluation.
- `energy_and_field` returns the scalar energy in joules and the nodal field in tesla. `llg_rhs` supplies the nodal Gilbert right-hand side in inverse seconds. Q3 time stepping is outside the native MuMax+ TimeSolver.

For example, with a kernel loaded from the matching reference archive:

```python
from mumaxplus.experimental.common_q3 import Q3Film

film = Q3Film.from_rectangle(
    (-4., 4., -4., 4.),
    2.,
    patch_halfwidth_nm=2.,
    aux_nm=0.5,
    thickness_nm=2.,
    Ms_A_per_m=8e5,
    A_J_per_m=13e-12,
    D_J_per_m2=1e-3,
    kernel_octant=matching_octant,
)
energy_J, field_T = film.energy_and_field(independent_nodal_spins)
```

This interface targets a rectangular one-layer ferromagnetic film and a uniform material DMI coefficient. DMI uses the Q3 energy derivative in both backends. The native FFT and Q3 energy validation scopes are recorded in the local test receipts. The earlier paper wave results are from the archived CPU implementation.

## Lossless strip dynamics

`Q3Strip` implements the finite, one-layer strip with in-plane bias and natural ends. It constructs its own equilibrium and local tangent basis. The nodal metric is the integrated moment. A four-stage, eighth-order Gauss method advances the linearized equation, with two complex shifted solves per step. Every native complex dipole action evaluates the real and imaginary inputs separately. The same physical master is projected into each mesh before integration.

The entry point is `mumaxplus.experimental.common_q3.Q3Strip`. Pass the registered strip plan and a copy of the chosen geometry. Supply the archived laboratory-frame physical source, its H2 coordinates, and a worker resource guard. The returned dictionary contains times in ps, the whitened tangent trajectory, the height-averaged profile, eight complex port signals and energy histories in joules.

```python
from mumaxplus.experimental.common_q3 import Q3Strip

strip = Q3Strip(plan, case)
strip.set_initial_field(master["source_nodes_nm"], master["forward"], master["reverse"])
result = strip.integrate("forward", 0.1, 4., guard=guard, progress=print)
```

The primary path uses the private MuMax+ double-precision FFT for both equilibrium and propagation. The auxiliary kernel symbol check uses three native impulse probes. Passing `reference_kernel` explicitly selects the CPU reference operator. All sparse assembly and time stepping are performed on the CPU. `World.timesolver` is independent of this Q3 interface.

## Three-component dynamics

`Q3Midpoint` advances unit-length nodal spins under a fixed `Q3Film` energy. It evaluates the Landau–Lifshitz form of Gilbert damping at the arithmetic midpoint. This extension is defined off the unit sphere. Newton–GMRES uses the full nonlocal Jacobian and a reusable local sparse factorization. No endpoint projection or spin rescaling is applied. A step returns the new state, midpoint field in tesla, internal vector residual and number of Newton updates.

For a weak packet, store displacement from the fixed laboratory equilibrium. This also permits evaluating the energy change directly using the quadratic expansion about that equilibrium. The following example uses the registered strip, case and common master introduced above. Run it inside a resource-limited worker with the isolated DOUBLE binding.

```python
import numpy as np
from mumaxplus.experimental.common_q3 import Q3Film, Q3Midpoint

film = Q3Film(strip.model, case["aux_nm"],
              D_J_per_m2=plan["D_J_per_m2"],
              bias_T=(0., plan["bias_y_T"], 0.), backend="mumax-fft")
method = Q3Midpoint(film, strip.m, gamma_rad_s_T=plan["gamma_rad_s_T"],
                    alpha=0.0, dt_ps=0.005)
z0, _ = strip.source("forward")
delta = strip.cartesian(z0)
square = np.sum(delta**2, axis=1, keepdims=True)
u = delta - strip.m * (square / (1 + np.sqrt(1 - square)))
energy0 = method.excess_J(u)
for step in range(800):
    guard("Q3 midpoint")
    u, b_mid, residual, iterations = method.advance_offset(u)
spins = strip.m + u
energy4 = method.excess_J(u)
```

The displacement has shape `(N, 3)`, in float64 laboratory coordinates. `advance` accepts full spins. `advance_offset` accepts only the displacement. The latter preserves small longitudinal increments when computing the energy balance. For positive constant damping, each predicted energy loss is `dt_seconds * gamma * alpha / (1 + alpha**2) * sum(J * norm(m_mid × B_mid)**2)`. Include the work of the residual when checking the discrete balance. A static bias, magnetostatics and DMI can all exert a net torque. Check the integrated change of moment against that torque.

Use the short run to test energy, damping and the weak-amplitude limit. Transmission requires observations after the packet has reached the interface. Comparing a nonlinear packet with a linear reference changes the model and cannot establish spatial convergence of the nonlinear system.
