# Local susceptibility on a patterned strip

This CPU example accompanies Section 4.4 and Supplementary Section S5.4. It solves one harmonic small-signal problem at 20 GHz, with exchange and dipolar interactions, zero DMI and a transverse drive of spatial period 5.5 nm. It does not time-step the propagating strip or call a native MuMax+ installation.

## Read the stored comparison first

Download Dataset-S1.zip supplied with this edition. From this directory use Python 3.12 to verify the archived RF1 records, including the order of the runs, costs and reference decisions.

    python -I -B verify_records.py /path/to/Dataset-S1.zip

The check uses the standard library only. The RF1 folder in the dataset has the responses, field arrays and per-process timing records. Checks-S1.zip provides the plotting script for Figs. 5 and S3.

Uniform 4 nm elements and the displaced patch missed the driven response limit. A patch centered on the drive met it. In the timing repeats, the centered patch used fewer independent spins and less peak private commit than uniform 2 nm elements. The median time from assembly to solution was slightly longer and the ranges overlapped. This does not show a speedup or establish accuracy in the weak exterior field.

## Optional new simulation

Use a fresh writable copy of this directory on Windows x64 with 64-bit CPython 3.12.12, NumPy 2.4.2, SciPy 1.17.0 and psutil 7.2.2. No installation of the strip extension is needed. The unchanged worker targets logical CPU 15 and needs a process affinity mask containing that index. Windows must allow a nested job object for its 4 GiB per-worker limit. Do not invoke the replay on a machine without those resources. Run only if you intend to start all 13 small harmonic solves.

    python -I -B replay.py
    python -I -B analyze.py
    python -I -B pickup_check.py

The replay uses one below-normal-priority worker at a time. Each has a 10,800 s deadline. It refuses a pre-existing runs directory. analyze.py writes analysis.json and cost.csv in the same directory. pickup_check.py independently evaluates the observable on the stored cell means. Neither analysis launches a solve. Compare the primary and finer decisions and the four reference edges with RF1/analysis.json in Dataset S1. Timing and memory depend on the host. Retain failed controls when comparing results.

## Provenance

The published strip archive identified by plan.json is the v6 base. Its CPU FE and finite demagnetization modules are mirrored under inputs/_reference so the CPU example can run in an isolated directory. The two N*.npy arrays hold the nonnegative tensor lags for this film. Their signatures and those of the original larger kernel tables appear in inputs.json. The tables were cropped without changing the physical kernel. The auxiliary grid owns no magnetic moment.

The solver, analysis and acquisition records are from the original RF1 test. replay.py is the included-input launcher, not the original acquisition queue. It reads the same inputs and omits the private file-system checks against the larger external tables. The original queue and table-extraction sources are supplied solely for provenance. No physical run was repeated for this edition. The pre-run seal is a local hash and timestamp, not a third-party registration.

Code is GPL-3.0-only. The numerical inputs and original RF1 results are provided by Gyuyoung Park under CC BY 4.0. See the parent LICENSE and NOTICE.md.
