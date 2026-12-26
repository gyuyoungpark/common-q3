# Checks-S1 | Common-Q3

These checks use archived signals and a static scalar field. They never run a micromagnetic trajectory. The strip driver covers the three-component examples. This supplement does not regenerate the original linearized CPU fields.

Run the commands from `Checks-S1/` in the extracted repository. The probe check reads the included `../Dataset-S1.zip`. Only `transfer.py` needs the [exact program ZIP](https://github.com/gyuyoungpark/common-q3/releases/download/v7/Common-Q3-CPiP-Program.zip). Save it next to `Dataset-S1.zip` and keep it compressed. Choose a fresh output folder. Python 3.10 or later suffices for the probe analysis. The static test uses NumPy and SciPy. Only the optional vector plots require ReportLab.

```text
python -B -I probes.py ../Dataset-S1.zip rerun
python -B -I transfer.py ../Common-Q3-CPiP-Program.zip rerun/transfer.json
python -B -I plots.py rerun rerun/figures
```

## Provenance

- The scripts check the SHA-256 of both input archives. Both old and extended ZIP digests are pinned. The archived audit.json and transfer.json identify the original packages. The four strip CSV files and the FE source modules used by these checks are byte-identical.
- The included time-pairs.csv is the unchanged reproduction/time-pairs.csv from Common-Q3-CPiP-Data.zip, [v6](https://github.com/gyuyoungpark/common-q3/releases/tag/v6), Gyuyoung Park, CC BY 4.0. Its source archive SHA-256 is f8eb1967902b5f6de9c8ce453d9dbddcadced678d06f9a92c5db8a477846c898. These three-component time-step pairs are separate from Dataset S1.
- The signal and order results are post-processing of the archived data. They use the same units and data licence (CC BY 4.0). The scripts accompany the GPL-3.0-only program.

## What to check

1. results/audit.json verifies all eight records, 181 samples at four probes per record, and the six archived comparisons. It checks 24 pairs of probe scores and six pairs of maxima against Dataset S1. Rounding may differ in the last digits across libraries.
2. results/pairs.csv reports percentages and degrees. Rows 3, 4, 5 and 7 give the reverse two-by-two comparison at 0.05 ps. Row 7 is a post hoc comparison of R-H1a025 against R-H1a05. The same limits of 0.2 percent and 0.1 degree apply. All differences are unshifted. The two maxima need not occur at the same probe.
3. results/probes.csv reports waveform fractions and RMS phase in degrees. The integration intervals include both endpoints. Waveform uses all samples in the interval. Phase uses the baseline amplitude mask and squared amplitude weights defined in Section S2.1.
4. results/orders.csv uses log base two of successive increments. H2_pairwise follows Table S1. H2_fixed_finest holds the normalization, phase mask and weights fixed using the signal at 0.125 nm. The spatial estimator uses only two increments from three dipole spacings on uniform H2. The separate time estimator uses the reverse mixed-mesh energy norm from Table S3. Neither gives a bound on the continuum error.
5. results/transfer.json records cell-mean and moment errors. The static test imports only the pinned independent FE files from the source ZIP, builds a uniform 1 nm mesh and checks the exact half- and quarter-interval averages. It does not measure the wave packet's projection on the null space. A lower bound of zero at the finer spacing does not certify injectivity.
6. plots.py draws the first two supplementary figures from these checks. The curves in Fig. S1 are the known polynomial. The lines in Fig. S2 join paired increments, with no fit or extrapolation.

## Local harmonic drive (RF1)

Run these commands from this checks directory. The first example reads the adjacent Common-Q3/ directory.
The second needs only NumPy, ReportLab and the data ZIP.

    python -I -B ../Common-Q3/rf1/verify_records.py ../Dataset-S1.zip
    python -I -B rf_figures.py ../Dataset-S1.zip rf-figures

The checker verifies recorded costs, reference limits, plan and field hashes.
The plots use the original element extents, analytic drive and archived
complex responses. Figure 5 compares all meshes with H1a. Table S6 also
gives the primary H2 comparisons. Figure S3 uses profiles.npz and shows
the width-averaged transverse component in units of 10^-6. No field solver
runs in these commands. RF1 data are CC BY 4.0, scripts GPL-3.0-only.
