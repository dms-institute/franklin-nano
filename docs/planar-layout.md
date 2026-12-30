# Editable planar designs

Use a JSON file to describe a layout in nanometres. Run the checker from the repository root to generate a preview and a list of geometry violations.

```sh
python -m pip install -e '.[test]'
franklin-nano-layout examples/layouts/array.json --min-width 16 --min-spacing 35 --svg array.svg
python -m pytest -q tests/unit/test_nano_layout.py
```

[Sample layout](../examples/layouts/array.json) · [Standalone SVG](../examples/layouts/array.svg) · [Materials and film examples](nano-materials.md)

## Version 1

The top-level fields are `version` (integer 1), `unit` (nm), positive canvas `width` and `height`, and an ordered `layers` array. Each layer has a unique `name` and a `rectangles` list. Each rectangle has a globally unique `id`, an upper-left corner (`x`, `y`) and positive `width` and `height`. Coordinates increase to the right and down. All numbers are finite with magnitude at most 10¹² nm. Unknown and duplicate fields are rejected. Saving sorts object keys while retaining layer and feature order.

The SVG uses one group per layer and a scale bar spanning one fifth of the canvas width. Features outside the canvas are clipped in the preview and reported by the checker. SVG is a preview format. Edit the JSON source to change the geometry.

## Rule checks

Width is the shorter rectangle side. Spacing is the shortest Euclidean edge distance between two features on the same layer. Touching and overlapping rectangles have zero separation and pass only when the requested spacing is zero. Boundary violations report a negative margin. Exact limits pass. The pairwise check is quadratic per layer and intended for small layouts.

Exit code 0 indicates a clean layout, 1 indicates geometric violations and 2 indicates an invalid file or invocation. Standard output contains JSON for valid layouts. These are user-defined rules with no process qualification implied.

## Repeatable displacement study

```python
from franklin_nano.layout import load, save
from franklin_nano.tolerance import study

design = load("examples/layouts/array.json")
save(design, "copy.json")
result = study(design, seed=15, samples=32, sigma_nm=9, width=10, spacing=10)
print(result["simulated_pass_fraction"])
print(result["failures"][0])
```

Each rectangle receives an independent normally distributed offset on each axis. The report records a digest of the input and settings, the random generator and seed, NumPy version, failed trials and individual violations. The pass fraction applies only to this displacement model. It does not estimate production yield without calibration to a real process.

## Desktop editor

Install the optional Qt and GDSII packages in your project environment.

```sh
python -m pip install -e '.[editor,gds,test]'
franklin-nano-editor examples/layouts/array.json
```

Click a rectangle to select it, drag to reposition it or change its coordinates and dimensions in the side panel. Apply dimensions commits the edited fields. The grid snaps changes in nanometres. Set it to zero to disable snapping. Hide a layer to select geometry behind it. Ctrl+Z undoes one edit. Ctrl+S opens Save As. Visibility is temporary and all layers are included in saved layouts and SVG exports.

This initial editor modifies existing rectangles. Create new shapes and layers in JSON. It edits a flat copy of component or GDSII input and saves ordinary layout JSON. Keep the original library for future parameter changes.

## Reusable components

Open [the stripe library](../examples/layouts/stripes.components.json) directly in the editor or expand it to a new file.

```sh
franklin-nano-editor examples/layouts/stripes.components.json
franklin-nano-expand examples/layouts/stripes.components.json flat.json
```

The version 1 component document has a layout canvas, component definitions and ordered instances. Definitions use keys such as `stripe@1` and require a source and license. Each shape names a canvas layer. Instances specify an ID, pinned reference, translation and positive scale on each axis. A child's local coordinates are scaled before translation, then transformed by its parents. Expansion joins instance and shape IDs with slashes. Reachable cycles, missing references and duplicate output IDs are errors. Expansion allows up to 64 nesting levels and 100,000 instances plus shapes. Metadata stays in the source library.

## GDSII exchange

```sh
franklin-nano-gds export flat.json stripes.gds
franklin-nano-gds import stripes.gds reopened.json --canvas 200 100
franklin-nano-editor stripes.gds --canvas 200 100
franklin-nano-layout reopened.json --min-width 20 --min-spacing 40 --svg check.svg
```

Use new output paths for the converters. The supported subset is one nonempty flat cell with axis-aligned rectangular polygons. Paths, references, labels, nonrectangular polygons and empty export layers are rejected. GDSII has no Franklin canvas bounds. Supply width and height in nm on import. The converter preserves the origin and reverses Y, so geometry above the GDS origin can fall outside the canvas.

Export uses 1 nm user units and a 1 pm database grid. Each edge rounds by at most 0.0005 nm, subject to floating-point precision. Collapsed shapes and coordinates outside the signed grid are rejected. Layer names of the form `GDS 27/5` specify a numeric layer and datatype. Other names map to one-based layer order and datatype zero. Collisions fail. Import creates numeric layer names and fresh feature IDs. Original names, IDs, properties and component hierarchy are not preserved.

Run `python -m pytest -q tests/unit/test_nano_interchange.py` with the extras installed to exercise the offscreen editor and converters.
