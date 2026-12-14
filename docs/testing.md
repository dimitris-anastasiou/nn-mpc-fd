# `learned_mpc` Standalone Testing

Check the [Python API](standalone_usage.md) and [model assumptions](architecture.md). All tests run on CPU and require no external datasets or hardware.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root after [installation](../README.md#installation), install the test extra in the same virtual environment. Reinstall after source changes.

```bash
source .venv/bin/activate
python -m pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```


---



## Software Tests

From the same shell, run the complete suite, select a focused case or list tests without executing them.

```bash
python -m pytest -v -ra --setup-show
python -m pytest -k horizon
python -m pytest -m unit
python -m pytest -m integration
python -m pytest --collect-only
```

Inspect `--setup-show` for fixture setup and `-ra` for skips. An empty selection fails collection. Use `-m unit` for isolated cases and `-m integration` for software interfaces.

| Test file | Checks |
|---|---|
| `unit/test_transition.py` | Absolute state updates and data validation |
| `unit/test_control.py` | Sequence scoring, first action and invalid rollouts |
| `integration/test_training.py` | Minibatches, checkpoint reload and CLI execution |


---



## Coverage

From the same directory, start with fresh counters. The source setting in `pyproject.toml` measures the installed `learned_mpc` package including the command entry point. It excludes tests, test support, generated build files and third-party dependencies.

```bash
coverage erase
coverage run -m pytest -v -ra --setup-show
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> A short CPU smoke run checks model and controller interfaces. Assess multi-step drift and closed-loop performance separately before changing plants.
