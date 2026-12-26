# Common-Q3 for MuMax+ | CPiP source distribution

Common-Q3 couples a locally refined cubic magnetic mesh to the regular-grid MuMax+ demagnetizing-field solver. The two element sizes share one field and one energy with exchange, interfacial Dzyaloshinskii–Moriya interaction, Zeeman and dipole terms.

The CPU integrates the constrained cubic field over auxiliary cells. A private MuMax+ body receives the magnitude and direction of each cell average separately. The GPU evaluates the auxiliary demagnetizing field, including kernel construction and FFT convolution. The CPU applies the transpose of the averaging map to return the energy derivative to both sides of the transition. It also handles the local interactions and implicit midpoint integration.

The source, example, expected output and both launch fields are included. A native toolchain, CUDA GPU and Python dependencies are required for new trajectories. To inspect the saved results without running the solver, see [the companion data instructions](FILES.md#separate-archived-data-route).

### What was reproduced

The packaged driver reproduced the mixed forward **4 ps** example. Against the archived record at 2.5 fs the relative RMS differences were 6.34e-12 for the displacement and 4.73e-12 for the source signal, with 2.73e-10 degrees of phase RMS.

The original packaged driver and its private DOUBLE build reproduced **nine 72 ps trajectories**, with 181 observations per trajectory. Eight used the standard command. The mixed reverse 1.25 fs run used the separate timing screen in Section 3. For repeats against the archived runs on the **same mesh at the same step**, the largest downstream waveform difference was 1.21414e-9% and the largest phase RMS difference was 4.79675e-10 degrees. The [provenance record](provenance/reproduction.json) identifies the tested archive. This edition preserves the strip solver, inputs and expected outputs. It adds the RF1 harmonic example as a separate directory. The portable version of the exception launcher has had a static review only.

### How the transmission comparison was selected

In reverse propagation, the mixed 5/2.5 fs pair **failed** the 0.1% whole-field tangent energy test at 0.136740%, even though the largest probe waveform difference was only 0.000901%. The mixed 2.5/1.25 fs pair passed at 0.035195%. Both directions on uniform H2 and the forward direction on the mixed mesh passed the 5/2.5 fs comparison. The shared step across all accepted pairs is therefore **2.5 fs**. For the reverse comparison, it is the larger step in the accepted mixed pair and the smaller one in the H2 pair.

The table compares the mixed 2/4 nm mesh with the uniform 2 nm mesh (H2) at that common step. Each direction uses the same auxiliary pitch on both meshes. Waveform and phase maxima can occur at different downstream probes. Positions are signed distances from the transition.

| Direction | Auxiliary pitch (nm) | Arrival window (ps) | Maximum relative waveform RMS | Maximum phase RMS |
|---|---|---|---|---|
| Forward | 0.5 | 25.6–57.6 | 0.008179% at +56 nm | 0.001198° at +48 nm |
| Reverse | 0.25 | 32.0–67.2 | 0.007369% at −12 nm | 0.004164° at −12 nm |

The comparison includes the projection of the initial field and propagation through the strip. Both solutions can share a dipole discretization error. Broadband packet reflectance, independent nonlinear H2 spatial convergence, cross-machine reproducibility and cost advantages over adaptive finite elements remain open.

## Local harmonic drive (CPU only)

The [RF1 example](rf1/README.md) covers Figure 5, Figure S3 and Tables S6 and S7. Use its offline reader to inspect the local susceptibility data without starting a simulation. The comparison tests where to place the fine elements. Centering them on the excitation reduced the response discrepancy and peak private memory relative to the respective coarse and fine controls. We found no speedup over uniform fine elements. These results are separate from the DMI strip below.

## 1. Start without a GPU calculation

Extract to a short writable path. Open a terminal in the folder containing q3.py. Use 64-bit CPython 3.12. The two commands below use the standard library only.

    python -B -I q3.py inspect
    python -B -I q3.py plan

The first checks the package manifest, five model inputs and the archived receipt. The second lists available cases. Both leave the binding unloaded. The historical failure listed by inspect belongs to the original mixed reverse step pair.

Follow [BUILD.md](BUILD.md) to build the local DOUBLE binding in a clean environment. For every subsequent command, use that environment's Python. An example on Windows is .venv\Scripts\python.exe. These checks create no magnetic body and take no integration steps.

    python -B -I q3.py check-build
    python -B -I q3.py check-import

Check-build verifies the source and local binary against the build receipt. Check-import hides CUDA devices from this process, imports the private binding and checks its precision, version, loaded paths and Q3 classes. Neither provides a physical pass.

## 2. Complete 4 ps example

Only an explicit run command starts a new trajectory. Use an idle GPU and a fresh writable output root outside this distribution. Each call runs one case in its own process. Existing case directories are never reused, modified or resumed.

    python -B -I q3.py run mixed-forward-2p5 --ps 4 --root ../q3-out --allow-gpu-execution

This is the nominal amplitude, undamped launch at x = -80 nm, a 0.0025 ps midpoint step, 1,600 steps, and eleven sampled states including the endpoints. The strip is 320 x 8 x 2 nm with interfacial D = +1 mJ/m², a +0.8 T bias along y and a 2 nm to 4 nm element transition. The exact laboratory-frame input and the nodal coordinates come from inputs/common-physical-master.npz. The 0.5 nm observation spacing is independent of the dipole pitch.

Expected output is supplied in [expected/a0-fine.npz](expected/a0-fine.npz), with a readable source trace in [expected/pilot.csv](expected/pilot.csv). The archive records 3,967 spin nodes and initial excitation energy 3.485186283604225e-27 J. See expected/replay.json under outcomes / a0-fine for the original controls. The reference stores every integration time. Use sample_indices for its eleven saved states. The portable raw.npz stores those eleven observation times directly.

The example writes [the output arrays](FILES.md#output-of-run) to `../q3-out/mixed-forward-2p5-4ps/raw.npz` and records the checks in the same directory's `completed.json`. Look for `example.agreement` equal to true. The limits are 0.001 for the relative RMS differences in displacement and complex source signal, and 0.1 degree for phase RMS. This tests the installation. It does not establish transmission or bitwise reproducibility. The companion data archive includes historical 4 ps checks with damping, zero and doubled input.

## 3. Bidirectional runs

Use all names in the table for a complete reproduction. The suffix is the step in femtoseconds. Use one 4 ps pilot and then one 72 ps run for each of the nine names. Reuse the successful pilot from Section 2 for mixed-forward-2p5. For each name, use the same result parent, package and build. No sweep starts automatically.

| Direction | Mesh | Names |
|---|---|---|
| Forward | Mixed | mixed-forward-5, mixed-forward-2p5 |
| Forward | H2 | H2-forward-5, H2-forward-2p5 |
| Reverse | Mixed | mixed-reverse-5, mixed-reverse-2p5, mixed-reverse-1p25 |
| Reverse | H2 | H2-reverse-5, H2-reverse-2p5 |

For example, after the first pilot use the following command for the corresponding full run.

    python -B -I q3.py run mixed-forward-2p5 --ps 72 --root ../q3-out --allow-gpu-execution

A full run verifies the 4 ps pilot and checks the first 4 ps of the full trace against it. A completed trajectory has status TRAJECTORY_ONLY. The pair is evaluated separately. Preserve any incomplete or failed output for diagnosis.

### Timing screen for the last reverse case

The default command requires a projected runtime below 10,800 s. It uses 1.3 × 18 × the pilot integration time plus 120 s. For mixed-reverse-1p25, the recorded 485.454 s pilot gave a projection of 11,479.620 s. A separate launcher used 1.2 in place of 1.3, giving 10,605.803 s. Only the projection changed. The propagation, thresholds, output checks, 10,800 s hard limit and 4 GiB process cap were identical.

To apply that historical screen, use the following command **in place of** the default 72 ps command for this case only. First run its 4 ps pilot with q3.py. The optional launcher rejects any other case or duration. If the projection still exceeds the cap, the run will not start.

    python -B -I launch20.py run mixed-reverse-1p25 --ps 72 --root ../q3-out --allow-gpu-execution

The original exception launcher used local paths. This portable version accepts a result root and locates the program beside itself. It was checked statically. [Reproduction provenance](provenance/reproduction.json) identifies both launchers and the tested package. [The original manifest](provenance/tested-manifest.sha256) records the historical input, code and document hashes.

### Compare each direction

After all rows of one direction are complete, run the corresponding comparison once. It loads the local binding for the Q3 namespace but uses archived CPU kernels for the quadratic forms. It starts no time integration.

    python -B -I q3.py compare forward --root ../q3-out
    python -B -I q3.py compare reverse --root ../q3-out

Figure 1 shows the transfer between the Q3 field and the dipole grid. The mixed-mesh runs at 2.5 fs provide the space-time maps in Figure 2. The reports in comparison-forward and comparison-reverse cover time refinement (Figure 3 and Table S3) and transmitted signals (Figure 4). The archived port_errors docstring in driver/score.py uses the earlier numbering for the transmission plot, now Figure 4.

The JSON reports express relative differences as fractions and phase differences in degrees. The table above converts relative waveform differences to percent. Each time pair requires H and J errors and maximum waveform error at most 0.001, and phase RMS at most 0.1 degree. At the matched step, both the tangent and Cartesian initial fields must agree to within 0.001 after averaging on the common 0.5 nm observation grid. Every downstream probe must meet a waveform limit of 0.02 and a phase limit of 1 degree. No phase, time or amplitude fit is made. [FILES.md](FILES.md#output-of-compare) specifies the sampling, phase mask and quadratic forms.

The expected statuses are MATCHED_PASS forward and REFINED_PASS_PRIOR_FAIL reverse. Inspect reproduces_archived_time_pattern as well as matched_qualified. A different original failure is labeled and a missing 5 fs trajectory prevents comparison. Status NOT_QUALIFIED returns 2. Input or resource errors return a nonzero code.

## 4. Scope and files

- [BUILD.md](BUILD.md), requirements.txt, build_double.py and bootstrap.py specify and isolate the local build. See [NOTICE.md](NOTICE.md) for provenance and licenses.
- plus/ contains the native sources, pybind11, upstream Python package and the experimental common_q3 module, including its linear solver. Use this README for the packaged examples. The upstream examples and class documentation describe additional APIs.
- driver/propagate.py handles the nonlinear strip and CPU time norm. driver/score.py evaluates time, initial-state and transmission differences. driver/limits.py restricts only the worker. q3.py is the entry point.
- [FILES.md](FILES.md) identifies all inputs, outputs, units and the independent replay route for the saved results.
- SHA256SUMS.txt covers this release. The added CPU test and revised documentation give this edition a different manifest identity from v6. All pre-existing source code, inputs and expected files remain byte-identical. Start with a fresh result root because the driver rejects records from a different manifest or build.

The target platform is Windows x64. A worker uses one allowed logical CPU, below-normal priority, a 4 GiB process private-commit limit and a 10,800 s wall deadline. GPU memory is separate. The hard memory guard needs Windows Job Object support. The alternate Linux guard requires an existing private cgroup v2 limited to 4 GiB or less. Linux is unvalidated. Do not use these examples to schedule jobs on an occupied machine.
