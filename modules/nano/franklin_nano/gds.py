"""Flat rectangle GDSII interchange. Coordinates are nm, database precision is 1 pm."""

import argparse
import re
from pathlib import Path

from . import layout


def export_gds(design, path):
    import gdstk

    layout.validate(design)
    lib = gdstk.Library(unit=1e-9, precision=1e-12)
    cell = lib.new_cell("LAYOUT")
    used = set()
    for index, layer in enumerate(design["layers"], 1):
        match = re.fullmatch(r"GDS ([0-9]+)/([0-9]+)", layer["name"])
        key = tuple(map(int, match.groups())) if match else (index, 0)
        if max(key) > 65535 or key in used:
            raise ValueError("Duplicate or out-of-range GDS layer/datatype")
        used.add(key)
        if not layer["rectangles"]:
            raise ValueError("GDSII cannot preserve empty layers")
        for r in layer["rectangles"]:
            x, y = r["x"], -r["y"]
            coords = [round(v * 1000) for v in (x, y, x + r["width"], y - r["height"])]
            if any(abs(v) > 2147483647 for v in coords):
                raise ValueError("GDS coordinate outside 32-bit grid")
            a, b, c, d = [v / 1000 for v in coords]
            if a == c or b == d:
                raise ValueError("Feature collapses on the 1 pm grid")
            cell.add(gdstk.rectangle((a, d), (c, b), layer=key[0], datatype=key[1]))
    lib.write_gds(path)


def import_gds(path, width, height):
    import gdstk

    lib = gdstk.read_gds(path, unit=1e-9)
    if len(lib.cells) != 1:
        raise ValueError("Expected one flat cell")
    cell = lib.cells[0]
    if cell.references or cell.paths or cell.labels or not cell.polygons:
        raise ValueError("Only flat, nonempty rectangle drawings are supported")
    layers = {}
    for i, poly in enumerate(cell.polygons):
        pts = [tuple(map(float, p)) for p in poly.points]
        (x, b), (right, top) = poly.bounding_box()
        if (
            poly.repetition.size
            or len(pts) != 4
            or len(set(pts)) != 4
            or any(
                u != s and v != t
                for (u, v), (s, t) in zip(pts, pts[1:] + pts[:1], strict=True)
            )
        ):
            raise ValueError("Expected axis-aligned rectangles")
        key = (poly.layer, poly.datatype)
        layers.setdefault(key, []).append(
            {
                "id": f"rect-{i + 1}",
                "x": float(x),
                "y": float(-top),
                "width": float(right - x),
                "height": float(top - b),
            }
        )
    return layout.validate(
        {
            "version": 1,
            "unit": "nm",
            "width": width,
            "height": height,
            "layers": [
                {"name": f"GDS {k[0]}/{k[1]}", "rectangles": layers[k]}
                for k in sorted(layers)
            ],
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["import", "export"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--canvas", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    try:
        if args.action == "export":
            export_gds(layout.load(args.source), args.output)
        elif args.canvas:
            layout.save(import_gds(args.source, *args.canvas), args.output)
        else:
            p.error("Import requires --canvas WIDTH HEIGHT in nm")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        p.error(str(exc))
