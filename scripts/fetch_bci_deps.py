"""Fetch and verify runtime Bio/Core dependencies and runs/bci_duplex/ from Releases.

Keeps the franklin-nano git repository small (~5 MB) while enabling full coupled
Bio + Nano BCI simulations (coupled72, floorplan73, pprc74, circulatronics77,
packet69, bench70, and tests/unit/test_bci_*.py) directly inside a franklin-nano
checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_RELEASE_BASE = (
    "https://github.com/dms-institute/franklin-nano/releases/download/v0.1.0-wip"
)
ARCHIVE_NAME = "franklin-bci-research-release.zip"
CHECKSUM_NAME = "REVIEWED.sha256"
EXTRACT_PREFIXES = (
    "franklin-bci/modules/bio/",
    "franklin-bci/src/",
    "franklin-bci/runs/bci_duplex/",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _expected_hash(checksums_path: Path, filename: str) -> str:
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1] == filename:
            return parts[0]
    raise ValueError(f"{filename} not found in {checksums_path}")


def _download(url: str, dest: Path) -> None:
    print(f"Downloading {url} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def setup(
    repo_root: Path,
    *,
    archive_path: Path | None = None,
    checksums_path: Path | None = None,
    release_base: str = DEFAULT_RELEASE_BASE,
) -> int:
    for rel_dir in ("modules/bio", "src", "runs/bci_duplex"):
        p = repo_root / rel_dir
        if p.exists():
            shutil.rmtree(p)

    with tempfile.TemporaryDirectory(prefix="franklin_nano_bci_") as tmp:
        tmp_dir = Path(tmp)
        if archive_path is None:
            archive_path = tmp_dir / ARCHIVE_NAME
            _download(f"{release_base.rstrip('/')}/{ARCHIVE_NAME}", archive_path)
        if checksums_path is None:
            checksums_path = tmp_dir / CHECKSUM_NAME
            _download(f"{release_base.rstrip('/')}/{CHECKSUM_NAME}", checksums_path)

        expected = _expected_hash(checksums_path, ARCHIVE_NAME)
        actual = _sha256(archive_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {ARCHIVE_NAME}: {actual} != {expected}")
        print(f"Verified {ARCHIVE_NAME}: {actual[:16]}...", flush=True)

        extracted = 0
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if not name.startswith(EXTRACT_PREFIXES):
                    continue
                rel = Path(name.split("/", 1)[1])
                if any(part in ("..", "") for part in rel.parts):
                    raise ValueError(f"Unsafe archive entry: {name}")
                target = repo_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                extracted += 1

    print(
        f"Extracted {extracted} files into gitignored modules/bio/, src/, and runs/bci_duplex/",
        flush=True,
    )
    print(
        "Run coupled BCI simulations/tests with:\n"
        "  export PYTHONPATH=modules/nano:modules/bio:src:.\n"
        "  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\n"
        "  pytest -q tests/unit/test_bci_{packet69,bench70,jitter71,coupled72,floorplan73,"
        "pprc74,preflight75,frames76,circulatronics77}.py",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=None, help="Local release zip path")
    parser.add_argument("--checksums", type=Path, default=None, help="Local REVIEWED.sha256 path")
    parser.add_argument("--release-base", default=DEFAULT_RELEASE_BASE, help="Release base URL")
    args = parser.parse_args(argv)
    return setup(
        Path(__file__).resolve().parent.parent,
        archive_path=args.archive,
        checksums_path=args.checksums,
        release_base=args.release_base,
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
