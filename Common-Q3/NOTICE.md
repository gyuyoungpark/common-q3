# Software and attribution

Common-Q3 for MuMax+ is a research extension. It is maintained separately from upstream MuMax+. The upstream authors are credited in plus/CITATION.cff. Their listing does not identify the authors of this extension or imply endorsement.

- MuMax+ 1.2.2 at d16d8875a7b1c91df38502b6d489c223435c5838 is the base. Its license identifier is GPL-3.0-only.
- The research changes of 16 December 2026 at cc1969efa479e4a28d4843202a15092bbbfa4a9b add the common_q3 Python module, tests and documentation and permit explicit CUDA architecture selection. expected/patch-verification.json lists the changed paths. The native finite-difference equations are unchanged.
- The tested research distribution of 18 December 2026 added the local build and bootstrap scripts, a standalone driver, comparison code, installation documentation and inputs. The CPiP source package retains the upstream GPL-3.0-only license. See LICENSE. Third-party notices are retained, including the pybind11 BSD license in plus/src/bindings/pybind11/LICENSE.
- This submission copy revises the documentation and adds provenance and a portable optional launcher derived from q3.py. The historical package and its time-screen exception are identified in provenance/reproduction.json.
- The input, example and verification records have separate data provenance. The software license describes the program. NVIDIA libraries and Python wheels are external dependencies. No compiled executable, driver or library is distributed here.

For methods and limitations, see Sections 2 and 4 and Supplementary Section S14 of the accompanying article. Cite the MuMax+ software paper at https://doi.org/10.1038/s41524-025-01893-y when using the backend.
