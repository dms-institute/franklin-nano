# Start here: Franklin Nano

This repo is a Python toolkit for designing and simulating nanoscale devices: layouts, geometry checks, thin films and materials.

## Read in

1. [README.md](README.md): the first layout, and which guide fits which task.
2. [Planar layout guide](docs/planar-layout.md) and [materials guide](docs/nano-materials.md).
3. `modules/nano/`: the package source.

## Setup

You need Python 3.12 or newer.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,editor,gds,atomistic]'
python -m pytest -q tests/unit/test_nano_*.py
```

## Good first tasks

1. Add an example layout under `examples/layouts/` with its rule limits.
2. Add a geometry check that is missing, with a test.
3. Compare one material prediction with a published measurement and cite the source.

Keep `physical_validation` set to `false` unless you attach real lab measurements.

## How to contribute

1. Create a branch from `main` and keep the change small.
2. Open a pull request against `main` on [DMSI Git](https://git.dmsinstitute.org/DMSI/franklin-nano).

## Who to ask

David (DMSI). Ask in your pull request, or email contact@dmsinstitute.org.
