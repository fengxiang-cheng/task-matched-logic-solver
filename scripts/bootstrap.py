#!/usr/bin/env python3
"""Download datasets and build the pinned Prover9 binary without sudo."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
BIN = TOOLS / "bin"
DATA = ROOT / "data"

LOGIC_LM_COMMIT = "d29f1e5e7203e8826cb9c41ba3003e43dc0b9d34"
LOGIC_LM_URL = f"https://codeload.github.com/teacherpeterpan/Logic-LLM/zip/{LOGIC_LM_COMMIT}"
PROVER9_RELEASE = "LADR-2009-11A"
PROVER9_URL = f"https://www.cs.unm.edu/~mccune/prover9/download/{PROVER9_RELEASE}.tar.gz"


def download(url: str) -> bytes:
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "LogicMatch bootstrap/0.1"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def extract_zip(blob: bytes, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
        roots = {name.split("/", 1)[0] for name in names if "/" in name}
        if len(roots) != 1:
            raise RuntimeError(f"Archive has unexpected roots: {roots}")
        archive.extractall(destination)
    return destination / roots.pop()


def extract_tar(blob: bytes, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        roots = {name.split("/", 1)[0] for name in archive.getnames() if "/" in name}
        if len(roots) != 1:
            raise RuntimeError(f"Archive has unexpected roots: {roots}")
        archive.extractall(destination, filter="data")
    return destination / roots.pop()


def install_datasets() -> dict[str, str]:
    source = extract_zip(download(LOGIC_LM_URL), TOOLS / "downloads" / "logic-lm")
    mapping = {
        "PrOntoQA": source / "data" / "ProntoQA" / "dev.json",
        "ProofWriter": source / "data" / "ProofWriter" / "dev.json",
        "LogicalDeduction": source / "data" / "LogicalDeduction" / "dev.json",
    }
    digests: dict[str, str] = {}
    for name, original in mapping.items():
        destination = DATA / name / "dev.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
        digests[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
        print(f"Installed {name}: {destination} ({digests[name]})")
    return digests


def record_swipl() -> str:
    binary = os.environ.get("LOGICMATCH_PROLOG_BIN") or shutil.which("swipl")
    if not binary or not os.access(binary, os.X_OK):
        raise RuntimeError(
            "SWI-Prolog not found. Install it (macOS: brew install swi-prolog; "
            "Debian/Ubuntu: apt-get install swi-prolog-nox) or set "
            "LOGICMATCH_PROLOG_BIN to the binary."
        )
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    print(f"Using SWI-Prolog: {version} ({binary})")
    return version


def build_prover9() -> str:
    source = extract_tar(download(PROVER9_URL), TOOLS / "downloads" / "prover9")
    # The upstream Makefile assumes this installation staging directory exists.
    (source / "bin").mkdir(exist_ok=True)
    # Upstream sub-Makefiles list compilation and installation as parallel
    # prerequisites, so a parallel build can race `mv` against compilation.
    subprocess.run(["make", "all"], cwd=source, check=True, env={**os.environ, "MAKEFLAGS": ""})
    candidate = source / "bin" / "prover9"
    if not candidate.exists():
        candidate = source / "provers.src" / "prover9"
    BIN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, BIN / "prover9")
    os.chmod(BIN / "prover9", 0o755)
    completed = subprocess.run([BIN / "prover9", "-h"], text=True, capture_output=True, check=False)
    version = (completed.stdout + completed.stderr).strip().splitlines()[1]
    print(f"Installed Prover9: {version}")
    return version


def write_lock(digests: dict[str, str], swipl_version: str, prover9_version: str) -> None:
    lock = {
        "schema_version": 1,
        "sources": {
            "logic_lm": {"commit": LOGIC_LM_COMMIT, "url": LOGIC_LM_URL},
            "swipl": {"version": swipl_version},
            "prover9": {"release": PROVER9_RELEASE, "url": PROVER9_URL, "version": prover9_version},
        },
        "dataset_sha256": digests,
    }
    path = ROOT / "bootstrap-lock.json"
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main() -> int:
    os.chdir(ROOT)
    for parent in (TOOLS / "downloads" / "logic-lm", TOOLS / "downloads" / "prover9"):
        if parent.exists():
            shutil.rmtree(parent)
    digests = install_datasets()
    swipl_version = record_swipl()
    prover9_version = build_prover9()
    write_lock(digests, swipl_version, prover9_version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
