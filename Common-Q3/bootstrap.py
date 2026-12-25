"""Find only this bundle's double-precision extension. No solver imports here."""

from __future__ import annotations

import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "plus"
BUILD = ROOT / "build-double"
BINDINGS = BUILD / "src" / "bindings"
MODULE = "_mumaxpluscpp_double"
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
RECEIPT = BUILD / "build-receipt.json"
_DLL_HANDLES = []


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_digest():
    """Hash the packaged source tree, in platform-independent path order."""
    h = hashlib.sha256()
    for p in sorted(SOURCE.rglob("*"), key=lambda p: p.as_posix()):
        if "__pycache__" in p.parts or not p.is_file():
            continue
        h.update(p.relative_to(SOURCE).as_posix().encode("utf-8") + b"\0")
        h.update(bytes.fromhex(sha256(p)))
    return h.hexdigest()


def binary_path():
    if not SUFFIX or SUFFIX not in importlib.machinery.EXTENSION_SUFFIXES:
        raise RuntimeError("Unsupported Python extension ABI")
    return BINDINGS / (MODULE + SUFFIX)


def inspect_build():
    """Inspect the ABI, Python package, source tree and local build without loading CUDA."""
    if not RECEIPT.is_file():
        raise FileNotFoundError("No local DOUBLE build receipt. Follow BUILD.md first.")
    rec = json.loads(RECEIPT.read_text(encoding="utf-8"))
    binary = binary_path()
    if (rec.get("module") != MODULE or rec.get("precision") != "DOUBLE"
            or rec.get("suffix") != SUFFIX or not binary.is_file()
            or binary.resolve() != binary or sha256(binary) != rec.get("binary_sha256")):
        raise RuntimeError("Local binary, precision or ABI mismatch. Rebuild in a fresh copy.")
    if not (SOURCE / "mumaxplus/experimental/common_q3/__init__.py").is_file():
        raise RuntimeError("The Q3 extension source is missing.")
    if rec.get("source_sha256") != source_digest():
        raise RuntimeError("The source tree changed after compilation. Use a fresh build.")
    for name, target in (("mumaxplus", SOURCE / "mumaxplus/__init__.py"), (MODULE, binary)):
        spec = importlib.machinery.PathFinder.find_spec(name, [str(SOURCE), str(BINDINGS)])
        if spec is None or not spec.origin or Path(spec.origin).resolve() != target:
            raise RuntimeError(f"Local module lookup failed for {name}")
    return {"source": str(SOURCE), "binary": str(binary), "precision": "DOUBLE"}


def activate():
    """Call once in a fresh worker before the first import of mumaxplus."""
    if any(name in sys.modules for name in ("mumaxplus", MODULE, "_mumaxpluscpp_single")):
        raise RuntimeError("MuMax+ was already imported. Use a fresh worker.")
    if any(a.split("=", 1)[0] == "--mumaxplus-fp-precision" for a in sys.argv[1:]):
        raise ValueError("Do not override the bundle's fixed precision.")
    info = inspect_build()
    os.environ["MUMAXPLUS_FP_PRECISION"] = "DOUBLE"
    sys.path[:0] = [str(SOURCE), str(BINDINGS)]
    if os.name == "nt":
        # Retain handles until worker exit. CUDA 13 can put runtime DLLs below x64.
        dirs = [BINDINGS]
        cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda:
            dirs.extend([Path(cuda) / "bin", Path(cuda) / "bin/x64"])
        dirs.append(Path(sys.prefix) / "Library/bin")
        for path in dirs:
            if path.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(path.resolve())))
    return info


def check_import(mx):
    """Confirm the actual import locations and compiled precision after activation."""
    if (Path(mx.__file__).resolve() != SOURCE / "mumaxplus/__init__.py"
            or Path(mx._cpp.__file__).resolve() != binary_path()
            or mx.FP_PRECISION != "DOUBLE" or mx.__version__ != "1.2.2"):
        raise RuntimeError("Wrong module, native library, version or precision.")
