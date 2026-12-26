# Common-Q3 data and offline checks

## Dataset S1

Extract the [main ZIP](https://github.com/gyuyoungpark/common-q3/archive/refs/heads/main.zip) once. It contains `Common-Q3/`, `Checks-S1/` and `Dataset-S1.zip`. Leave the dataset compressed. The two archived studies have distinct geometries and units. Their mesh names are local to each study.

| Paper | Where to look |
|---|---|
| Section 4.1, Supplementary Table S1 and Fig. S2 | Original linearized probe CSVs at the dataset root and the stored pairings in Checks-S1/results |
| Section 4.4, Fig. 5, Tables S6 and S7 | RF1/analysis.json, RF1/comparisons.csv, RF1/medians.csv and RF1/cost.csv |
| Supplementary Fig. S3 | RF1/profiles.npz, RF1/pickup_check.json and the per-process fields in RF1/runs |
| Figures 2–4 and Tables S3 and S4 | [Three-component strip data](#three-component-strip-data) |

From the directory containing Common-Q3/ and Dataset-S1.zip run the following commands. Only the plots require NumPy and ReportLab. These commands do not launch simulations.

    python -I -B Common-Q3/rf1/verify_records.py Dataset-S1.zip
    python -I -B Checks-S1/rf_figures.py Dataset-S1.zip new-figures

See [the offline guide](Checks-S1/README.md) for the remaining checks. The receipts identify the inputs used for each study. See [Paper archives](#paper-archives) for exact file identities.

## Three-component strip data

[Download Common-Q3-CPiP-Data.zip](https://github.com/gyuyoungpark/common-q3/releases/download/v6/Common-Q3-CPiP-Data.zip) only for the full trajectory and reproduction checks. The data cover a 320 × 8 × 2 nm strip with interfacial DMI. The archive uses historical identifiers. The following paths are relative to Common-Q3-Data/.

## Find the original measurements

| Main figure | Source in this archive |
|---|---|
| 2 · Propagation across the interface | historical/arrays/forward-72-fine.npz and reverse-72-fine.npz, mixed mesh, 2.5 fs. The space-time profiles use height_average_xz, x_probe_nm and times_ps. |
| 3 · Time refinement | For each direction and step pair in reproduction/summary.json, read directions → forward or reverse → clocks → pair → original. The original H and J norms and waveform differences correspond to current Table S3 (historical S17). |
| 4 · Transmission against uniform H2 | The mixed records in Figure 2 and their uniform-forward-72-fine.npz and uniform-reverse-72-fine.npz comparators in historical/arrays/. The archived columns of reproduction/matched-ports.csv give the original probe values. |

## Read the results

| Question | File | Scope |
|---|---|---|
| Did the 4 ps forward installation example agree? | Pilot observations (`reproduction/pilot-source.csv`) · Checks (`reproduction/pilot-check.json`) | Eleven launch samples before transmission |
| Do repeated runs match their archived counterparts? | Nine paired trajectories (`reproduction/traces.csv`) | Same mesh, time step and launch direction |
| Which time steps qualified? | Five step pairs (`reproduction/time-pairs.csv`) | H, J, waveform and phase tests on the same mesh |
| How close are the mixed mesh and uniform H2? | Eight probe comparisons (`reproduction/matched-ports.csv`) | Different meshes at 2.5 fs, four downstream locations per direction |
| How closely does the native dipole solver follow the CPU control? | Linearized CPU records and geometry (`linear-control/README.md`) | Same mixed mesh, 72 ps in each direction |
| Where are the original controls? | Historical collection (`historical/README.md`) | 39 decisions, including the initial failed reverse comparison |

The CSVs in reproduction/ use fractions for relative RMS differences and degrees for phase. Multiply fractions by 100 for percentages. The printed-table transcriptions use their own units, including percent and percentage points.

## Supporting evidence

The run index (`reproduction/run-index.json`) separates identifiers for the tested software from those of the accompanying public program archive. The public identifiers refer to the program ZIP distributed with those trajectories and its SHA256SUMS.txt. The earlier public identifiers are retained under prior_public_distribution. Documentation updates did not change the solver or the reported trajectories.

- Reverse time-step diagnostic (`diagnostics/README.md`) identifies the original 5/2.5 fs pair and gives the signed quadratic terms, time windows and overlapping element selections behind the discussion in Section 4.2 and Supplementary Section S3. These archived shares describe the first failed comparison only.
- Historical tables S1–S15 (`supplement-tables/README.md`) reproduce the table rows at manuscript precision. Secondary film, periodic-cell and spectral results are available here as table values. Their complete original array sets are outside this archive.
- Linearized CPU controls (`linear-control/README.md`) identify the native and CPU observations used in Section 4.1 and Supplementary Section S2.3. The supplied offline scripts do not independently recompute the CPU-to-native comparison, the four reverse diagnostic shares or the supporting table rows.

## Verify without starting a simulation

Use CPython 3.12. Run the first two commands with the standard library alone. They check the manifest, trajectory provenance, stored comparison records and recorded criteria. The second command should report REPRODUCED_WITH_PRIOR_REVERSE_FAILURE.

    python -B -I -X utf8 verify_files.py
    python -B -I -X utf8 reproduction/verify_reproduction.py

The next two commands require NumPy (the historical environment used 2.4.2). They read sampled arrays without importing MuMax+ or using a GPU. The first command verifies the 39 original decisions. The second additionally compares the 4 ps example and the repeated 72 ps records, reconstructs the probe measurements and checks the five J-norm time pairs. Neither command integrates the equations.

    python -B -I -X utf8 historical/verify.py --with-half --with-h2
    python -B -I -X utf8 reproduction/verify_reproduction.py --replay

The original verifier evaluates the H norm from recorded sums. The repeat checker compares previously saved H evaluations. Neither rebuilds the Hessian. The repeat records (`reproduction/README.md`) describe the separate Cartesian check and the scope of each output. The [program guide](Common-Q3/README.md) covers new trajectories and time comparisons. Keep archived outputs separate from a new run.

## Interpretation

The mixed reverse 5/2.5 fs pair failed the 0.1% whole-field energy-norm criterion. The 2.5/1.25 fs pair passed. A successful check must retain both decisions. The matched transmission comparison uses 2.5 fs for both meshes. The reference shares the dipole pitch with the mixed mesh in each direction. Agreement on this strip does not establish broadband reflectance, independent nonlinear spatial convergence, portability across hardware or a cost advantage over adaptive finite elements.

## Paper archives

Use the [repository](https://github.com/gyuyoungpark/common-q3) for ongoing work. For the exact files cited in the paper, the [local response archive](https://github.com/gyuyoungpark/common-q3/releases/tag/v7) and [original strip archive](https://github.com/gyuyoungpark/common-q3/releases/tag/v6) remain fixed. [RELEASE-SHA256SUMS.txt](RELEASE-SHA256SUMS.txt) identifies the three ZIP files in the local response archive. The optional transfer check reads the [original program ZIP](https://github.com/gyuyoungpark/common-q3/releases/download/v7/Common-Q3-CPiP-Program.zip) and verifies its SHA-256 before loading the finite-element modules.

## Attribution and reuse

The upstream MuMax+ citation and license are preserved in historical/CITATION.cff and historical/LICENSE. They credit the upstream software. Refer to the accompanying Common-Q3 article and the data record when using these trajectories. The verification scripts follow the accompanying GPL-3.0-only software terms. The original numerical research data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data attribution and scope](LICENSE-DATA.md). The archive assigns no additional rights to third-party material.

