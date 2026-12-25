# Short steps on the mixed strip

Start with the [common Q3 example](common-q3-experiment.md). To use the validated refinement, import the optional implementations directly.

```python
from mumaxplus.experimental.common_q3.repeated import LastActionFilm
from mumaxplus.experimental.common_q3.short_step import ShortStepMidpoint

film = LastActionFilm(strip.model, case["aux_nm"],
                      D_J_per_m2=plan["D_J_per_m2"],
                      bias_T=(0., plan["bias_y_T"], 0.), backend="mumax-fft")
method = ShortStepMidpoint(film, strip.m, gamma_rad_s_T=plan["gamma_rad_s_T"],
                           alpha=0.0, dt_ps=0.00125)
```

Use the same initial spin chart and displacement loop as in the example. Select the reverse master and 0.25 nm auxiliary pitch for the refined reverse packet. The full 72 ps trajectory uses 57,600 steps at this setting. The original 0.005 and 0.0025 ps reverse comparison exceeded the specified H-norm threshold. The refined pair uses 0.0025 and 0.00125 ps.

The single-entry cache compares shape, dtype and the bytes of the logical array in C order. Its input and output are separate copies. Use a single owner per instance. Keep the material, mesh, field operators and constraints fixed. Any change to the model requires a fresh film and integrator.

The short-step variant uses stationary preconditioned corrections to solve the same Newton system as the default GMRES path. Every correction tests the full residual including the dipole action. The method raises on failure after at most twelve corrections. Use the original method and separate step checks for other problems. The stationary solver has no general convergence guarantee.

These classes do not alter global precision, the native finite-difference solver or its integration method. CPU algebra fixtures in `test/test_common_q3_short_step.py` check cache isolation, agreement with GMRES and failure without fallback. Quantitative checks on the DMI strip are reported separately.
