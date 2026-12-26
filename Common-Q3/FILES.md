# Input and output dictionary

## Inputs

| File in inputs/ | Purpose |
|---|---|
| strip-protocol.json | Geometry, material, observation and arrival windows from the linear CPU design. Its dt_ps, main_alpha, limits and original reference pitch describe that older protocol. The portable launcher explicitly selects the nonlinear steps from q3.py plan, zero damping, and pitch 0.5 nm forward or 0.25 nm reverse. |
| midpoint-plan.json | Original midpoint control definition and tolerances for single-trajectory checks. |
| common-physical-master.npz | Stored 6,253-node H2 source fields for the two directions and the coordinates in nm. Every mixed run projects the same physical input. |
| kernel-a05.npy | Original 0.5 nm auxiliary tensor octant with shape (4, 16, 640). |
| kernel-a025.npy | Existing 0.25 nm tensor restricted to the needed displacement range, shape (4, 32, 1280). Direct extraction of kernel_main6[:, :32, :1280] from the archived raw-kernel.npz with SHA-256 57b577093d4e10206591959196e349de3e115efca3bfc0ee794d10805edfcdbb. |

The kernel components are xx, yy, zz and xy in that order, with x varying fastest. The CPU time comparison uses them to evaluate the quadratic forms for new states. The native dipole field in a trajectory comes from the private MuMax+ body.

## Output of run

Each raw.npz is a NumPy archive without pickled objects. Numeric fields are SI unless a unit is given in the key. The full vector order is x, y, z.

| Keys | Meaning |
|---|---|
| q, J, nodes_nm | Equilibrium spins, positive integrated moment weights in A m² and (x, y) nodal coordinates in nm |
| dt_ps, aux_nm, source_nm | Midpoint step in ps, auxiliary pitch and launch coordinate in nm |
| times_ps, offsets | Observation times and dimensionless deviations from q, shapes (samples,) and (samples, independent nodes, 3) |
| tangent_seed, initial_field, initial_cartesian | Tangent input at nodes and the 0.5 nm cuboid averages of the tangent input and initial displacement |
| source_signal, source_weights | Complex source displacement and its normalized spatial integration weights |
| ports_nm, signals | Eight signed coordinates and complex displacements, averaged over 6 nm in x and the full strip cross section. The real and imaginary parts are the x and z deviations. Only four downstream positions enter each direction's transmission test. |
| x_probe_nm, height_average_xz | Section coordinates and paired x and z displacements on the observation mesh |
| excess_J | Excitation energy in joules at all steps including step zero |
| diagnostics | Per-step length deviation, midpoint residual, scaled energy imbalance, scaled moment imbalance, Newton updates |

The 4 ps output has 11 saved observations. A 72 ps output has 181. The original example in expected/a0-fine.npz has its historical field names. Its sampled times are times_ps[sample_indices]. The portable program uses a common raw format for both durations. A CSV copy of the original eleven source samples is included for inspection. Neither the original trajectory nor its comparison values initialize the solver.

The expected directory contains original offline records in receipt.json and replay.json. patch-verification.json identifies the original Q3 implementation, excluding the new distribution scripts. To interpret performance figures, distinguish the offline verifier's small resource budget from the cost of physical propagation.

## Output of compare

The two reports are `comparison-forward/completed.json` and `comparison-reverse/completed.json` under the result root. Each compares the saved trajectories in that direction.

| Field | Interpretation |
|---|---|
| time_pairs | Within each mesh, H and J errors and four downstream probe comparisons. The smaller step is the reference. The original mixed reverse failure and the refined decision are both retained. |
| mixed_time_pair_used, qualified_clocks | The pair selected for the mixed mesh and the combined outcome of that pair and the H2 pair |
| tangent_initial_relative, cartesian_initial_relative | Relative differences from H2 after averaging on 0.5 × 0.5 × 2 nm observation cells |
| four_ports | Mixed versus H2 at 2.5 fs. Each probe record gives wave_relative, phase_rms_deg and phase_samples. |
| matched_qualified, reproduces_archived_time_pattern | The first checks the matched comparison. The second also checks the expected history of the time decisions. |

Waveform RMS uses all samples in each arrival window, with half weight at both endpoints. Phase RMS uses samples at or above 10% of the peak reference amplitude in that window. It weights the wrapped phase differences by squared reference amplitude and the same endpoint factors. These weights describe a signal comparison, not incident or reflected power.

The native trajectory driver requires a positive lower estimate for the tangent Hessian at the relaxed equilibrium. In the separate comparison, the CPU reconstructs the tangent quadratic form from the saved equilibrium and the supplied kernel. It checks nonnegative values for the sampled differences and positive values for the sampled reference states. These tests do not compute the full Hessian spectrum.

The mixed 5 fs and 2.5 fs cases use GMRES for the midpoint corrections. The mixed 1.25 fs and both H2 steps use the short-step solver. Supplementary Section S3.3 describes the strip solvers. The limited GMRES cross-checks belong to the older solver records. The H2 pilots compare the first three steps. The historical mixed 1.25 fs solver comparison spans 4 ps.

## Separate archived-data route

Extract the separate Common-Q3-CPiP-Data.zip. In Common-Q3-Data/ run the integrity check first.

    python -B -I -X utf8 verify_files.py

Use the data README for the offline 4 ps and 72 ps route in reproduction/verify_reproduction.py. The q3.py compare command accepts only new runs produced with one release manifest and one local build. It cannot mix archived pilots or arrays with new runs.

In Common-Q3-Data/historical/ use CPython 3.12 and NumPy 2.4.2 to inspect the 39 original decisions.

    python -B -I -X utf8 verify.py --with-half --with-h2

The recorded status is REFINED_PASS_PRIOR_FAIL. The verifier reconstructs signals from saved observations. Its H metric uses archived quadratic sums. It cannot reproduce a trajectory or a full intermediate-field audit. The historical records predate the portable driver. The companion data also document the subsequent 4 ps and 72 ps reproductions. The comparison command in the present program instead evaluates newly generated nonlinear time pairs. It does not repeat the archive's linear, damping, doubled-input and cache tests or the earlier finite-film benchmarks.

For the original reverse time-pair failure, see diagnostics/reverse-clock.json in the data archive. Its exchange and time partitions use different groupings. The coarse half overlaps the transition region. For the separate linearized CPU and native comparison at fixed mesh, see linear-control/README.md. The offline trace checks do not rerun that comparison.

## Additional CPU example

See rf1/README.md for the independent CPU workflow. Dataset S1 accompanies this edition. The original strip CSV and driver labels S14 and S17 are historical; use the archive key in Section S6.3. The current time-step table is S3.
