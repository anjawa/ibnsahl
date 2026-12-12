# ibnsahl

[![Tests](https://github.com/anjawa/ibnsahl/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/anjawa/ibnsahl/actions/workflows/tests.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Named after Ibn Sahl, who stated the law of refraction around 984 and used it to design lenses.

Differentiable simulation of optical systems.

## Status

This project is in early development. An example of the sequential,
differentiable ray tracer can be found in `examples/singlet.py`.

<p align="center">
  <img src="docs/singlet.png" alt="Rays and spot diagrams of optimized system" width="720">
</p>

## Installation and Example

```bash
uv sync
uv run python examples/singlet.py
```

## Development

```bash
uv sync
uv run pre-commit install
uv run pytest
```
