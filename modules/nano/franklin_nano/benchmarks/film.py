"""Synthetic masked process sweep. All rates are illustrative."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..simulation.thinfilm import FilmStack


def sweep(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for shift in (-2, 0, 2):
        for blur in (0.0, 2.0, 4.0):
            film = FilmStack((64, 64), 1.0)
            y, x = np.indices(film.shape)
            film.deposit("base", 1.0, 10.0)
            film.deposit("film", 2.0, 5.0, abs(x - 31.5) < 16)
            mask = (abs(x - 31.5 - shift) < 12) & (abs(y - 31.5) < 12)
            film.etch({"base": 0.25, "film": 1.0}, 12.0, mask, blur)
            volume = float(film.height_nm().sum() * film.pitch_nm**2)
            deposited = sum(step.get("added_nm3", 0.0) for step in film.history)
            removed = sum(film.history[-1]["removed_nm3"].values())
            if not np.isclose(volume, deposited - removed, rtol=1e-12):
                raise ArithmeticError("Volume mismatch")
            name = f"height_{shift}_{int(blur)}.csv"
            np.savetxt(out / name, film.height_nm(), delimiter=",", fmt="%.10g")
            rows.append(
                {
                    "shift_nm": shift,
                    "blur_nm": blur,
                    "height_nm_file": name,
                    "volume_nm3": volume,
                    "history": film.history,
                }
            )
    (out / "film.json").write_text(
        json.dumps({"synthetic": True, "pitch_nm": 1.0, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    sweep(parser.parse_args().output)
