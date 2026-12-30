"""Flatten version-pinned rectangular components into a v1 layout."""

import argparse
import json
from pathlib import Path

from . import layout


def expand(doc):
    layout._fields(doc, "version canvas components instances")
    if type(doc["version"]) is not int or doc["version"] != 1:
        raise ValueError("Unsupported component format")
    canvas = layout.validate(doc["canvas"])
    layers = {
        layer["name"]: [r.copy() for r in layer["rectangles"]]
        for layer in canvas["layers"]
    }
    library = doc["components"]
    if not isinstance(library, dict):
        raise TypeError("Expected component dictionary")
    for key, part in library.items():
        name, sep, version = layout._name(key).partition("@")
        if not name or not sep or not version.isdigit() or int(version) < 1:
            raise ValueError("Expected component name@revision")
        layout._fields(part, "source license shapes instances")
        layout._name(part["source"])
        layout._name(part["license"])
        if not isinstance(part["shapes"], list):
            raise TypeError("Expected shape list")
    budget = 100000

    def walk(instances, path, stack, x, y, sx, sy):
        nonlocal budget
        if not isinstance(instances, list):
            raise TypeError("Expected instance list")
        names = set()
        for inst in instances:
            layout._fields(inst, "id ref x y scale_x scale_y")
            name = layout._name(inst["id"])
            if "/" in name or name in names:
                raise ValueError("Invalid or duplicate instance ID")
            names.add(name)
            ref = layout._name(inst["ref"])
            if ref not in library or ref in stack:
                raise ValueError(f"Missing or cyclic reference {ref}")
            part = library[ref]
            budget -= 1 + len(part["shapes"])
            if budget < 0 or len(stack) >= 64:
                raise ValueError("Component expansion limit exceeded")
            ax = sx * layout._number(inst["scale_x"])
            ay = sy * layout._number(inst["scale_y"])
            if min(ax, ay) <= 0:
                raise ValueError("Positive scales required")
            ox = x + sx * layout._number(inst["x"])
            oy = y + sy * layout._number(inst["y"])
            prefix = path + name + "/"
            for shape in part["shapes"]:
                layout._fields(shape, "layer id x y width height")
                layer = layout._name(shape["layer"])
                if layer not in layers or "/" in layout._name(shape["id"]):
                    raise ValueError("Unknown layer or invalid shape ID")
                layers[layer].append(
                    {
                        "id": prefix + shape["id"],
                        "x": ox + ax * layout._number(shape["x"]),
                        "y": oy + ay * layout._number(shape["y"]),
                        "width": ax * layout._number(shape["width"]),
                        "height": ay * layout._number(shape["height"]),
                    }
                )
            walk(part["instances"], prefix, stack + (ref,), ox, oy, ax, ay)

    walk(doc["instances"], "", (), 0, 0, 1, 1)
    return layout.validate(
        {**canvas, "layers": [{"name": k, "rectangles": v} for k, v in layers.items()]}
    )


def load(path):
    return expand(
        json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=layout._unique
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    try:
        layout.save(load(args.library), args.output)
    except (ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
