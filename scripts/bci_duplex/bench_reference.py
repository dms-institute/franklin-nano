"""Freeze the full-brightness checkout alongside the reduced-light challenge."""

import json
import shutil
import zipfile
from pathlib import Path

from . import bench

ROOT = Path("runs/bci_duplex")
KIT = ROOT / "bench_reference"


def prepare():
    old = ROOT / "bench"
    cfg = bench.verify(old)
    prior = ROOT / "reuse_heldout.json"
    if bench.digest(prior) != cfg["sources"][str(prior)]:
        raise ValueError("Optical budget changed")
    cfg["response_e"] = json.loads(prior.read_bytes())["base"]["direct_e"]
    cfg["sources"]["scripts/bci_duplex/bench_reference.py"] = bench.digest(Path(__file__))
    cfg["parent_sha256"] = bench.digest(old / "manifest.json")
    KIT.mkdir(exist_ok=True)
    for name in bench.INPUTS:
        if name not in ("config.json", "README.md"):
            shutil.copyfile(old / name, KIT / name)
    same, spill = cfg["response_e"]
    readme = (
        (old / "README.md")
        .read_text()
        .replace("559.29 e", f"{same:.2f} e")
        .replace("3.62 e", f"{spill:.2f} e")
    )
    (KIT / "README.md").write_text(
        readme.replace("receiver checkout", "receiver checkout at full reference brightness")
    )
    bench.save(KIT / "config.json", cfg)
    bench.save(KIT / "manifest.json", {name: bench.digest(KIT / name) for name in bench.INPUTS})
    bench.verify(KIT)


def release():
    bench.verify(KIT)
    trials = json.loads((ROOT / "bench_margin.json").read_bytes())
    if (
        trials["manifest_sha256"] != bench.digest(ROOT / "bench" / "manifest.json")
        or trials["script_sha256"] != bench.digest(Path(__file__).with_name("bench_margin.py"))
        or trials["levels"]["1.0"]["direct_e"] != bench.verify(KIT)["response_e"]
    ):
        raise ValueError("Stale margin test")
    shutil.copyfile(ROOT / "bench_margin.json", KIT / "bench_margin.json")
    files = [*bench.INPUTS, "manifest.json", "bench_margin.json"]
    for mode in bench.MODES:
        name = mode + ".json"
        report = json.loads((KIT / name).read_bytes())
        if (
            report["source"] != "synthetic/" + mode
            or report["passed"] != (mode == "nominal")
            or report["manifest_sha256"] != bench.digest(KIT / "manifest.json")
        ):
            raise ValueError(f"Unexpected rehearsal for {mode}")
        files.append(name)
    bench.save(KIT / "checksums.json", {p: bench.digest(KIT / p) for p in files})
    archive = ROOT / "receiver-checkout.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for p in [*files, "checksums.json"]:
            z.writestr(
                zipfile.ZipInfo("bench/" + p),
                (KIT / p).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    archive.with_suffix(".sha256").write_text(bench.digest(archive) + "  " + archive.name + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["release"]:
        release()
    elif not sys.argv[1:]:
        prepare()
    else:
        raise SystemExit("Use bench_reference [release]")
