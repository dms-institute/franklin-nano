# Franklin Nano

**Franklin Nano gives engineers and AI agents open-source tools to design and simulate nanotechnology.** It’s part of [Franklin](https://git.dmsinstitute.org/DMSI/franklin).

An AI agent with shell access can create a nanoscale layout in JSON, run geometry checks, read the violations and revise the design. It can also use Python to simulate thin-film processes and compare material predictions with published measurements.

The Python package runs independently of Franklin Core. The desktop editor, GDSII tools and atomistic simulations are optional.

New contributors: see [START_HERE.md](START_HERE.md).

## Check your first layout

From the repository root with Python 3.12 or newer, install the package and generate a preview of the [two-layer example](examples/layouts/array.json).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
franklin-nano-layout examples/layouts/array.json --min-width 16 --min-spacing 35 --svg preview.svg
```

Open `preview.svg` to see the layout. The command prints `[]` when all checks pass. Change the minimum width to 17 nm to see the checker flag the 16 nm crossbar. These limits illustrate the checker and have no fabrication qualification.

<img src="examples/layouts/array.svg" width="440" alt="Three vertical metal stripes crossed by a horizontal bar on a second layer, with a 40 nm scale bar">

## Design with an AI agent

After setup, give your coding agent this task in the repository root.

> Copy `examples/layouts/array.json` to `candidate.json`. Run the command below before and after editing. Fix the width violation with the smallest possible change to the crossbar thickness. Keep the crossbar centered, leave the stripes untouched and keep both rule limits fixed. Show me the before and after results and the final SVG.

```sh
franklin-nano-layout candidate.json --min-width 20 --min-spacing 35 --svg candidate.svg
```

The first run exits with code 1 and reports a 16 nm crossbar against a 20 nm minimum. A correct edit changes the bar’s `height` from 16 to 20 and its `y` from 42 to 40, keeping its center at 50 nm. The second run exits with code 0 and prints `[]`. Review the preview and the JSON changes together. Passing these geometry checks alone doesn’t establish manufacturability.

## Choose a workflow

| Task | Start here |
| --- | --- |
| Move, resize and snap rectangles in the desktop editor | [Editor guide](docs/planar-layout.md#desktop-editor) |
| Build an array from reusable components | [Component library](docs/planar-layout.md#reusable-components) |
| Exchange flat rectangular layouts with other CAD tools | [GDSII import and export](docs/planar-layout.md#gdsii-exchange) |
| Test how placement variation affects geometry checks | [Tolerance study](docs/planar-layout.md#repeatable-displacement-study) |
| Model masked deposition and selective etching | [Thin-film process model](docs/nano-materials.md#thin-film-process-model) |
| Run crystal and molecular dynamics calculations with ASE | [Atomistic modelling](docs/nano-materials.md#atomistic-modelling-and-dynamics) |
| Compare predictions with published copper measurements | [Experimental comparison](docs/nano-materials.md#experimental-comparison) |

To open the example in the desktop editor and enable GDSII exchange, run

```sh
python -m pip install -e '.[editor,gds]'
franklin-nano-editor examples/layouts/array.json
```

## Research examples

The [BCI optical-link study](docs/bci-research.md) is one application of Franklin Nano. Its simulation archives and setup instructions are separate from the general design tools. The proposed hardware has no physical validation.

## Contributing

Send a fix or a design as a pull request. Propose larger ideas and tasks in [DMSI Open Research](https://github.com/dms-institute/open-research/blob/main/CONTRIBUTING.md#proposing-an-idea-or-task). Include the layout or model, its units and a reproducible example when possible.

```sh
python -m pip install -e '.[test,editor,gds,atomistic]'
python -m pytest -q tests/unit/test_nano_*.py
```

Franklin Nano is developed by the [Dynamical Motif Systems Institute](https://dmsinstitute.org) as part of the Franklin and [PhysIDE](https://physide.org) ecosystem.

## License

Copyright 2026 Dynamical Motif Systems Institute (DMSI).

- **Software** (Python/C++ source, scripts, tests, build configs):
  [Apache-2.0](LICENSE).
- **Hardware designs, drawings, and BOMs** (SVG floorplans, BOM/budget/fixture
  templates, hardware design specs): [CERN-OHL-P-2.0](LICENSE-HARDWARE).

See [NOTICE](NOTICE) for the full artifact split and third-party notices.
