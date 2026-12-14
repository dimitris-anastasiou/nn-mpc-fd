# Architecture

Learned Forward Dynamics and Model Predictive Control is implemented in `src/learned_mpc`. See [Standalone Usage](standalone_usage.md) and [Standalone Testing](testing.md).


---



## Table of Contents

- [Transition data](#transition-data)
- [Learning and evaluation](#learning-and-evaluation)
- [Receding horizon](#receding-horizon)
- [Important Notes](#important-notes)


---



## Transition data

`data.collect` starts each trajectory from independent random angles and zero rates. It alternates random torques, linear ramps and five-step constant segments bounded by 1 N m. States have shape `(runs, steps + 1, 2n)` and torques `(runs, steps, n)`. The state at index `k+1` is the absolute result of applying torque `k` to state `k`.


---



## Learning and evaluation

`model.Dynamics` predicts joint acceleration $a$ from angles $q$, rates $v$ and torques. It returns absolute positions $q+hv+h^2a/2$ and rates $v+ha$ at interval $h$. Prediction never adds the original state a second time.

The trainer reserves one fifth of runs, rounded down with a minimum of one, for each of validation and test. It uses complete training passes and selects weights by validation state MSE. Test RMSE is reported separately for unwrapped joint angles and rates. One-step predictions use the measured state. Open-loop predictions reuse their own outputs for the entire trajectory.


---



## Receding horizon

`adaptive.adaptive_action` retains the original single-rollout heuristic. It adjusts alternating joint torques by the x and y endpoint errors, with gain `max(0.005 / (1 + 0.5d + 0.5v), 0.001)`. The distance and speed weights are `2.07 tanh(d/2)` and `0.8 (1 + min(v, 1))`. It selects the lowest instantaneous cost along this rollout. The port copies input arrays and limits torques to ±1 N m.

`controller.Controller` compares uniformly sampled torque sequences and a zero baseline from the same initial state. Each interval incurs $d^2+0.05v^2+0.001‖u‖^2$ for endpoint distance $d$, speed $v$ and torque $u$. The terminal penalty adds $4d^2+v^2$. Only the first action of the lowest-cost sequence is applied. The next call replans from feedback.

The CLI uses the analytical plant for both closed-loop runs. Each predictor receives the same initial state, target and random stream. Random shooting is approximate and has no stability guarantee.


---



> ## IMPORTANT NOTES
>
> A short CPU smoke run checks model and controller interfaces. Assess multi-step drift and closed-loop performance separately before changing plants.
