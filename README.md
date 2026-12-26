# Common-Q3

**Independent refinement of the magnetization mesh and dipole grid in micromagnetic simulations**

Gyuyoung Park · Center for Semiconductor Technology, Korea Institute of Science and Technology (KIST)

Common-Q3 evaluates a constrained cubic finite-element magnetization on a separate, uniform dipole grid. Each cell passes the magnitude and direction of its average to the MuMax+ solver. The transpose projection returns the energy derivative to the magnetic nodes on both sides of the mesh transition.

**[Download Common-Q3 with Dataset S1 and offline checks](https://github.com/gyuyoungpark/common-q3/archive/refs/heads/main.zip)**

We maintain one working copy on `main`. Extract the ZIP once and leave `Dataset-S1.zip` compressed. The [program](Common-Q3/README.md), [verification scripts](Checks-S1/README.md) and [data guide](DATA.md) are in the same folder. The optional [full strip trajectories](https://github.com/gyuyoungpark/common-q3/releases/download/v6/Common-Q3-CPiP-Data.zip) are a separate download (599 MB).

## Local harmonic susceptibility

A 20 GHz transverse drive with a 5.5 nm spatial period tests where refinement matters. This CPU test uses exchange and free-space dipole interactions with zero DMI. The three candidates use the same 0.25 nm dipole spacing.

| Magnetic mesh | Independent spins | Response difference from H2 | Decision |
|---|---:|---:|---|
| Uniform 4 nm | 1,261 | 5.256% | Fail |
| Centered 2 nm patch | 2,581 | Below 0.000001% | Pass |
| Displaced 2 nm patch | 2,581 | 5.080% | Fail |

With a finer reference (1 nm elements, 0.125 nm dipole grid), the centered patch differed by 0.123%. Its median peak Windows private commit was 242.3 MiB, compared with 375.4 MiB on uniform H2. Median assembly and solve times were 2.153 and 2.106 s in three processes per mesh. There was no measured speedup. Agreement in the driven response does not certify the weak exterior field or a need for a large environment.

From the extracted folder, check the saved records with Python. This step needs no GPU and runs no simulation.

```shell
python -I -B Common-Q3/rf1/verify_records.py Dataset-S1.zip
```

See the [RF1 guide](Common-Q3/rf1/README.md) for the optional CPU run and [Checks-S1](Checks-S1/README.md) for plotting.

## Original strip results

Download [Common-Q3-CPiP-Data.zip](https://github.com/gyuyoungpark/common-q3/releases/download/v6/Common-Q3-CPiP-Data.zip) and unpack it. From the extracted directory, check the inventory with Python 3.12. These checks do not require a GPU or a simulation.

```shell
cd Common-Q3-Data
python -B -I -X utf8 verify_files.py
python -B -I -X utf8 reproduction/verify_reproduction.py
```

The second check should report `REPRODUCED_WITH_PRIOR_REVERSE_FAILURE`. Read [the data guide](DATA.md) for the scope of each test, optional NumPy replay, sampled data and the failure history. The archive includes a file manifest.

## Run the program

The [Common-Q3](Common-Q3/) directory contains the source, example inputs and expected outputs.

Start in the program directory with the two standard-library checks.

```shell
cd Common-Q3
python -B -I q3.py inspect
python -B -I q3.py plan
```

For a fresh trajectory, follow the [isolated double-precision build](Common-Q3/BUILD.md) and [4 ps pilot instructions](Common-Q3/README.md). The tested target is Windows x64 with a CUDA-capable NVIDIA GPU. The package includes source and inputs. Binary dependencies and compiled solvers are excluded.

## What the strip comparison measures

In a 320 × 8 × 2 nm strip with interfacial DMI and dipolar interactions, a weak packet crosses from 2 to 4 nm elements or in the opposite direction. At 2.5 fs the mixed mesh and the uniform 2 nm comparator share the dipole grid within each direction. Across four downstream probes per launch, the largest differences over the specified arrival windows are as follows.

| Direction | Auxiliary pitch | Relative waveform RMS | Masked phase RMS |
|---|---:|---:|---:|
| Fine to coarse | 0.5 nm | 0.008179% | 0.001198° |
| Coarse to fine | 0.25 nm | 0.007369% | 0.004164° |

The reverse mixed 5/2.5 fs pair exceeded the 0.1% whole-field energy-norm criterion at 0.136740%. The 2.5/1.25 fs comparison passed at 0.035195%. The archive preserves both decisions.

The measurements concern transmission over 72 ps. The shared dipole error, independent nonlinear spatial convergence, broadband packet reflectance and a cost advantage over adaptive finite elements remain open.

## Attribution and licenses

For reproducible citations, record the commit you used. The [data guide](DATA.md#paper-archives) links to the fixed files cited in the paper.

- Common-Q3 code and verification scripts use [GPL-3.0-only](LICENSE). Bundled components keep their own notices.
- The original numerical research data use [CC BY 4.0](LICENSE-DATA.md).
- See [CITATION.cff](CITATION.cff), [source provenance](Common-Q3/NOTICE.md), the [MuMax+ software paper](https://doi.org/10.1038/s41524-025-01893-y) and the [upstream project](https://github.com/mumax/plus). This extension is maintained separately.
