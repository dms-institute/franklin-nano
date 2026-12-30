import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.core.question import Question
from franklin_nano.core.system import Geometry, Medium, NanoSystem, Species
from franklin_nano.simulation.ladder import default_ladder
from franklin_nano.simulation.thinfilm import FilmStack
from franklin_nano.validation.measurements import compare


def test_ladder():
    pytest.importorskip("ase")
    system = NanoSystem(
        "copper", Geometry((1e-9,) * 3), Medium("vacuum"), [Species("Cu", "element")]
    )
    ladder = default_ladder()
    q = Question("fcc_static_lattice_A", context={"center_A": 3.6})
    plan = ladder.plan(system, q)
    assert plan.satisfiable
    output = ladder.execute(plan, system)
    assert output["fcc_static_lattice_A"] == pytest.approx(3.59, abs=0.01)
    assert 120 < output["fcc_static_bulk_GPa"] < 150
    system.species.clear()
    with pytest.raises(ValueError):
        ladder.execute(plan, system)


def test_trajectory(tmp_path):
    pytest.importorskip("ase")
    from ase.io import read
    from franklin_nano.simulation.atomistic.metals import dynamics, thermal_fit

    dest = tmp_path / "test.traj"
    series = dynamics("Cu", 3.59, steps=10, trajectory=dest)
    frames = read(dest, index=":")
    assert len(frames) == len(series) == 11 and len(frames[0]) == 32
    assert not np.allclose(frames[-1].positions, frames[0].positions)
    assert np.ptp(series[:, 2]) < 0.001
    np.testing.assert_allclose(series, dynamics("Cu", 3.59, steps=10))
    with pytest.raises(ValueError):
        thermal_fit("Cu", 3.6, seeds=(1, 1))


def test_selective_etch():
    film = FilmStack((1, 3), 2.0)
    film.deposit("under", 1, 10)
    film.deposit("cap", 1, 2, [[1, 0, 1]])
    film.etch({"cap": 1, "under": 0.5}, 4, [[1, 1, 0]])
    np.testing.assert_allclose(film.height_nm(), [[9, 8, 12]])
    assert film.history[-1]["removed_nm3"] == {"cap": 8, "under": 12}
    film.etch({"cap": 0, "under": 1}, 100)
    np.testing.assert_allclose(film.height_nm(), [[0, 0, 12]])


def test_invalid_process_is_atomic():
    film = FilmStack((2, 2), 1.0)
    film.deposit("film", 1, 10)
    with pytest.raises(ValueError):
        film.etch({}, 1)
    with pytest.raises(ValueError):
        film.deposit("bad", 1, 5, [[1, 1], [1, -1]])
    assert len(film.history) == 1
    np.testing.assert_allclose(film.height_nm(), 10)


def test_measurements():
    pred = {"s": {"unit": "nm", "value": 1.0}}
    ref = {"s": {"unit": "nm", "value": 0.0, "tolerance": 0.5, "source": "test"}}
    row = compare(pred, ref)["s"]
    assert not row["within_tolerance"] and row["relative_error"] is None
    for patch in [{"unit": "m"}, {"value": np.nan}, {"source": ""}, {"tolerance": -1}]:
        with pytest.raises(ValueError):
            compare(pred, {"s": dict(ref["s"], **patch)})


def test_recorded_results():
    data = json.loads((ROOT / "designs/nano-copper/copper.json").read_text())
    assert not data["new_experiment"] and not data["device_validated"]
    assert len(data["thermal"]["runs"]) == 9
    assert data["nve_energy_span_eV_atom"] < 0.001
    assert all(row["within_tolerance"] for row in data["literature"].values())
    assert (
        abs(data["literature"]["density"]["error"])
        > data["reference_density_reported_plus_minus_g_cm3"]
    )
    root = ROOT / "designs/nano-film"
    sweep = json.loads((root / "film.json").read_text())
    assert len(sweep["rows"]) == 9
    for row in sweep["rows"]:
        height = np.loadtxt(root / row["height_nm_file"], delimiter=",")
        assert height.min() >= 0
        assert height.sum() * sweep["pitch_nm"] ** 2 == pytest.approx(row["volume_nm3"])


def test_nano_without_ase():
    import subprocess

    script = """
import sys
sys.path.insert(0, 'modules/nano')
sys.modules['ase'] = None
import franklin_nano
from franklin_nano.simulation.thinfilm import FilmStack
from franklin_nano.benchmarks import copper
rows = franklin_nano.capabilities()
assert next(r for r in rows if r['backend']=='atomistic:ase-emt-fcc')['status']=='missing'
assert FilmStack((1,1),1).height_nm().sum()==0
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)
