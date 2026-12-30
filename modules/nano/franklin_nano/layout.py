"""Editable v1 planar layouts, SVG previews and geometric screening in nm."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key}")
        result[key] = value
    return result


def _fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names.split()):
        raise ValueError(f"Expected exactly these fields: {names}")


def _number(x):
    if type(x) not in (float, int) or not -1e12 <= x <= 1e12:
        raise ValueError("Expected a finite numeric coordinate in ±10¹² nm")
    return x


def _name(s):
    if not isinstance(s, str) or not s.strip() or not s.isprintable():
        raise ValueError("Expected a nonempty printable identifier")
    return s


def validate(d):
    _fields(d, "version unit width height layers")
    if type(d["version"]) is not int or d["version"] != 1 or d["unit"] != "nm":
        raise ValueError("Only version 1 layouts in nm are supported")
    if min(_number(d["width"]), _number(d["height"])) <= 0:
        raise ValueError("Canvas dimensions must be positive")
    if not isinstance(d["layers"], list) or not d["layers"]:
        raise ValueError("Expected a list of layers")
    names = set()
    ids = set()
    for layer in d["layers"]:
        _fields(layer, "name rectangles")
        name = _name(layer["name"])
        if name in names or not isinstance(layer["rectangles"], list):
            raise ValueError("Expected unique layer names and rectangle lists")
        names.add(name)
        for rect in layer["rectangles"]:
            _fields(rect, "id x y width height")
            key = _name(rect["id"])
            if key in ids:
                raise ValueError(f"Duplicate feature ID {key}")
            ids.add(key)
            _number(rect["x"])
            _number(rect["y"])
            if min(_number(rect["width"]), _number(rect["height"])) <= 0:
                raise ValueError("Rectangle dimensions must be positive")
    return d


def load(path):
    return validate(
        json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    )


def save(d, path):
    Path(path).write_text(
        json.dumps(validate(d), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def violations(d, *, width, spacing):
    validate(d)
    if min(_number(width), _number(spacing)) < 0:
        raise ValueError("Rule limits cannot be negative")
    found = []
    for layer in d["layers"]:
        features = layer["rectangles"]

        def report(rule, ids, value, limit, name=layer["name"]):
            found.append(
                {
                    "layer": name,
                    "ids": ids,
                    "rule": rule,
                    "measured_nm": value,
                    "limit_nm": limit,
                }
            )

        for f in features:
            small = min(f["width"], f["height"])
            if small < width:
                report("width", [f["id"]], small, width)
            margin = min(
                f["x"],
                f["y"],
                d["width"] - f["x"] - f["width"],
                d["height"] - f["y"] - f["height"],
            )
            if margin < 0:
                report("boundary", [f["id"]], margin, 0)
        for a, b in combinations(features, 2):
            dx = max(0, a["x"] - b["x"] - b["width"], b["x"] - a["x"] - a["width"])
            dy = max(0, a["y"] - b["y"] - b["height"], b["y"] - a["y"] - a["height"])
            distance = math.hypot(dx, dy)
            if distance < spacing:
                report("spacing", [a["id"], b["id"]], distance, spacing)
    return found


def svg(d):
    validate(d)
    w, h = d["width"], d["height"]
    scale = w / 100
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {w} {h + 8 * scale}"
    )
    ET.SubElement(root, "rect", width=str(w), height=str(h + 8 * scale), fill="#101d30")
    canvas = ET.SubElement(root, "svg", width=str(w), height=str(h), overflow="hidden")
    for i, layer in enumerate(d["layers"]):
        group = ET.SubElement(
            canvas,
            "g",
            id=f"layer-{i}",
            fill=("#45dbbc", "#f8af49", "#b398ff", "#65afff")[i % 4],
            opacity=".85",
        )
        group.set("data-layer", layer["name"])
        ET.SubElement(group, "title").text = layer["name"]
        for f in layer["rectangles"]:
            shape = ET.SubElement(
                group, "rect", {k: str(f[k]) for k in ("x", "y", "width", "height")}
            )
            shape.set("data-feature", f["id"])
            ET.SubElement(shape, "title").text = f["id"]
    ET.SubElement(
        root,
        "rect",
        x=str(3 * scale),
        y=str(h + 4 * scale),
        width=str(w / 5),
        height=str(0.55 * scale),
        fill="white",
    )
    label = ET.SubElement(
        root, "text", x=str(26 * scale), y=str(h + 5 * scale), fill="white"
    )
    label.set("font-size", str(3 * scale))
    label.text = f"{w / 5:g} nm"
    return ET.tostring(root, encoding="unicode")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--min-width", type=float, required=True)
    parser.add_argument("--min-spacing", type=float, required=True)
    args = parser.parse_args(argv)
    try:
        d = load(args.layout)
        errors = violations(d, width=args.min_width, spacing=args.min_spacing)
        if args.svg:
            if args.svg.resolve() == args.layout.resolve() or (
                args.svg.exists() and args.svg.samefile(args.layout)
            ):
                raise ValueError("Preview would overwrite source")
            args.svg.write_text(svg(d), encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(errors, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
