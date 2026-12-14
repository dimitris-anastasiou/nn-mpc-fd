# Standalone Usage

Use `learned_mpc` as an installed Python package. See [Architecture](architecture.md), [Standalone Testing](testing.md) and the [README](../README.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Checkpoints](#checkpoints)
- [Important Notes](#important-notes)


---



## Installation

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12. The Python installer fetches [planar dynamics](https://github.com/dimitris-anastasiou/dynamics-engine-2d-kinematic-chains/tree/30a72e1eb3d9890331eaa8e9885cf1a3ebca17d5) at the revision pinned in `pyproject.toml`. No sibling checkout is required. From the repository root in a fresh Bash shell, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```


---



## Python API

In the same shell, run the example below.

```bash
python - <<'PY'
import numpy as np
from planar_dynamics.chain import Chain
from learned_mpc.adaptive import adaptive_action
from learned_mpc.controller import Controller
from learned_mpc.data import collect
from learned_mpc.training import fit

arm = Chain([1., 1.], [0.1, 0.1], gravity=0, friction=0.1)
states, actions = collect(arm, runs=12, steps=40, dt=0.01, seed=42)
model, metrics = fit(states, actions, dt=0.01, epochs=2)
controller = Controller(model.step, arm.tip, dt=0.01)
print(metrics, controller.action(np.zeros(4), np.array([0., 2.])))
print(adaptive_action(model.step, arm.tip, np.zeros(4), np.array([0., 2.]), np.zeros(2), 0.01))
PY
```

For code using the earlier `MPC.compute_action`, pass flat arrays and explicit transition and endpoint functions to `adaptive_action`. The new `Controller.action` compares full sequences. Import `fit` from `learned_mpc.training` and `Dynamics` from `learned_mpc.model`. Both controllers return one torque per link. Use `arm.step` instead of `model.step` to plan with analytical dynamics. Both APIs consume radians followed by rad/s, torques in N m and an interval in seconds. `arm.tip` returns position in metres and velocity in m/s.


---



## Checkpoints

From the same environment, train a three-link model and inspect the saved interval.

```bash
python -m learned_mpc --links 3 --runs 12 --steps 40 --epochs 5 --seed 42 --save model.pt
python - <<'PY'
from pathlib import Path
from learned_mpc.model import Dynamics

model = Dynamics.load(Path('model.pt'))
print(model.size, model.dt)
PY
```

Expect three active coordinates and a 0.01 s interval. Use the same plant parameters and interval for inference. Only load trusted checkpoints. The command reports test errors and final distance and speed after ten control updates per predictor.


---



> ## IMPORTANT NOTES
>
> A short CPU smoke run checks model and controller interfaces. Assess multi-step drift and closed-loop performance separately before changing plants.
