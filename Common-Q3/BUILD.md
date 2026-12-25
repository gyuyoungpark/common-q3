# Building the isolated Q3 extension

This kit builds the double-precision MuMax+ Python binding into `build-double/` beside this file. The driver imports the Python sources directly from `plus/`. No Git checkout, submodule download, existing MuMax+ installation, system install target, wheel installation of MuMax+ or persistent search-path change is needed.

## Environment

The archived strip calculations used 64-bit CPython 3.12.12 on Windows, CUDA Toolkit 12.8.61, MSVC 19.44.35221.0 from Visual Studio 2022, CMake 3.31.6-msvc6, Ninja and an NVIDIA GPU of compute capability 8.9. The extension requires a compatible NVIDIA driver, a CUDA toolkit with `nvcc`, cuFFT and cuRAND, a matching host C++ compiler, Python development headers and libraries, CMake 3.24 or newer and Ninja. The bundle contains pybind11 2.13.6. The archive supplies source only.

The native source tree and top-level CMake script match the earlier isolated build. The packaged driver was subsequently exercised for the 4 ps example and nine 72 ps trajectories on the tested Windows host. See [the program guide](README.md) for the reverse time refinement and launcher exception. Reproduction on other machines remains untested.

## Windows build

Unpack to a short writable directory outside existing installations. Open the **x64 Native Tools Command Prompt for VS 2022** and change to the directory containing `build_double.py`. The commands below assume the Windows Python launcher has CPython 3.12 available. Choose a fresh virtual environment. Keep the developer command prompt open to use its compiler and CUDA environment.

```bat
where.exe cl
where.exe nvcc
where.exe cmake
where.exe ninja
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -B -I build_double.py --arch native
.venv\Scripts\python.exe -B -I build_double.py --check-only
```

If the developer prompt lacks CMake or Ninja, enable their Visual Studio components or add their executable directories to the current session's search path. Keep `CUDA_PATH` and the `nvcc` found on PATH pointed to the same toolkit. The dependencies file pins the direct Python packages used for these examples. Pip requires access to a package index or a local wheel collection.

Use `--arch 89` in place of `--arch native` for the archived architecture. With a different card, select its compute capability without the decimal point or use `native` with the intended GPU visible. The native option lets CMake detect the architecture during configuration. The explicit number avoids this detection. Run only one build command in a given source copy.

## Build behavior and checks

The Python builder sets the MSVC /utf-8 option for its child processes. This keeps UTF-8 comments in LF source files independent of the user's Windows code page.

`build_double.py` generates a Ninja build with `FP_PRECISION=DOUBLE` and `MUMAX_MODULE_NAME=_mumaxpluscpp_double`. It selects the calling Python interpreter and builds only that native module, with one concurrent build job. The module resides under `build-double/src/bindings/`. On Windows the MuMax+ build also stages matching CUDA runtime DLLs locally when available. Never include the local build directory in a redistribution of this source archive.

A successful build writes `build-double/build-receipt.json` with the source hash, extension hash, Python ABI and requested architecture. The `--check-only` command reads this receipt, verifies the digest of the unpacked sources and binary, and checks which local modules Python would select. It prints their paths and the requested precision without importing the library or launching a simulation. It cannot validate GPU access. The physical launcher additionally confirms the imported library, actual precision and package version. Rebuild in a fresh extracted directory after a failed build, an ABI change or a source edit. Existing build directories are never overwritten by the helper.

Use the same environment's interpreter for the examples in the [program guide](README.md). In commands beginning with `python`, use `.venv\Scripts\python.exe` explicitly, or activate the private environment in the current prompt first. The bootstrap selects double precision only inside the worker. The native MuMax+ default finite-difference integrator is unchanged.

## Source provenance

| Component | Revision | Contents |
|---|---|---|
| [MuMax+](https://github.com/mumax/plus/tree/d16d8875a7b1c91df38502b6d489c223435c5838) 1.2.2 | `d16d8875a7b1c91df38502b6d489c223435c5838` | Base package and native source |
| Research branch `research/q3-midpoint` | `cc1969efa479e4a28d4843202a15092bbbfa4a9b` | Opt-in Q3 implementation, selected tests, documentation and configurable CUDA architecture |
| [pybind11](https://github.com/pybind/pybind11/tree/a2e59f0e7065404b44dfe92a28aca47ba1378dc4) | `a2e59f0e7065404b44dfe92a28aca47ba1378dc4` | Headers and build support at `plus/src/bindings/pybind11/` |

The MuMax+ tree includes all native and Python source files, the Q3 regression files and selected documentation. Unrelated examples, CI files and the general test suite are omitted. The upstream installation notes describe conventional installations. Use the isolated procedure here for the paper. The modified source originates from the research branch dated 16 December 2026. See [MuMax+ licensing](plus/LICENSE), [software citation](plus/CITATION.cff) and [pybind11 licensing](plus/src/bindings/pybind11/LICENSE). The MuMax+ metadata specifies GPL-3.0-only. pybind11 retains its BSD three-clause notice. CUDA and Python dependencies are external to the source bundle.
