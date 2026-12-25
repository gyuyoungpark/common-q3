"""Build a private MuMax+ DOUBLE library. This entry point never imports MuMax+."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap as local


def build(arch):
    """Build a single target out of tree with the designated interpreter and Ninja."""
    if not re.fullmatch(r"(native|[1-9][0-9]{1,2})", arch):
        raise ValueError("Choose native or a numeric CUDA architecture such as 89.")
    if sys.implementation.name != "cpython" or sys.version_info < (3, 11):
        raise RuntimeError("This build needs CPython 3.11 or newer. Use 3.12 for the examples.")
    if local.BUILD.exists():
        raise FileExistsError("build-double exists. Use --check-only or build in a fresh copy.")
    tools = ["cmake", "ninja", "nvcc"]
    if os.name == "nt":
        tools.append("cl")
    for name in tools:
        if not shutil.which(name):
            raise FileNotFoundError(f"{name} is not on PATH. See BUILD.md.")
    if not (local.SOURCE / "src/bindings/pybind11/CMakeLists.txt").is_file():
        raise FileNotFoundError("Missing bundled pybind11 source.")
    source_hash = local.source_digest()
    local.BUILD.mkdir(exist_ok=False)
    # Git stores LF files. A multibyte Windows code page can consume a
    # newline after a UTF-8 comment and conceal the next C++ declaration.
    if os.name == "nt":
        os.environ["CL"] = (os.environ.get("CL", "") + " /utf-8").strip()
    cmake = shutil.which("cmake")
    args = [
        cmake, "-S", str(local.SOURCE), "-B", str(local.BUILD), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
        "-DFP_PRECISION=DOUBLE", "-DMUMAX_MODULE_NAME=" + local.MODULE,
        "-DPYBIND11_FINDPYTHON=ON", "-DPYBIND11_TEST=OFF",
        "-DPython_EXECUTABLE=" + sys.executable,
    ]
    subprocess.run(args, check=True)
    subprocess.run([cmake, "--build", str(local.BUILD), "--target", local.MODULE,
                    "--parallel", "1"], check=True)
    if source_hash != local.source_digest():
        raise RuntimeError("Source files changed during build.")
    binary = local.binary_path()
    if not binary.is_file():
        raise FileNotFoundError(f"Missing native artifact {binary}. Check the ABI and toolchain.")
    receipt = {
        "module": local.MODULE,
        "precision": "DOUBLE",
        "suffix": local.SUFFIX,
        "architecture_requested": arch,
        "python": sys.version.split()[0],
        "binary_sha256": local.sha256(binary),
        "source_sha256": source_hash,
    }
    with local.RECEIPT.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true",
                       help="Verify the previous local build without loading any native code.")
    group.add_argument("--arch", default="native", help="CUDA architecture, e.g. 89 or native.")
    options = parser.parse_args()
    if not options.check_only:
        build(options.arch)
    print(json.dumps(local.inspect_build(), indent=2))


if __name__ == "__main__":
    main()
