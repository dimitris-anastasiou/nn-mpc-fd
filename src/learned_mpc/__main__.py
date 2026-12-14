"""Compare reference and learned prediction on the same reaching task."""

import argparse
from pathlib import Path

import numpy as np
from planar_dynamics.chain import Chain

from .controller import Controller
from .data import collect
from .training import fit


if __name__ == '__main__':
    # Keep the CPU example small and expose the training budget.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--links', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--runs', type=int, default=12)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()

    # Generate independent training trajectories with known dynamics.
    arm = Chain([1.] * args.links, [0.1] * args.links, gravity=0, friction=0.1)
    dt = 0.01
    states, actions = collect(arm, args.runs, args.steps, dt, args.seed)
    model, metrics = fit(states, actions, dt, args.epochs, args.seed)
    print(metrics)
    if args.save:
        model.save(args.save)

    # Apply only the first selected action to the same reference plant each step.
    goal = np.array([0., float(args.links)])

    # Use the same random sequence and initial state for both predictors.
    for label, transition in [('reference', arm.step), ('learned', model.step)]:
        controller = Controller(transition, arm.tip, dt, candidates=12, seed=args.seed)
        state = np.zeros(2 * args.links)

        # Replan after every reference plant transition.
        for _ in range(10):
            state = arm.step(state, controller.action(state, goal), dt)

        # Report distance and speed at the final observation.
        position, velocity = arm.tip(state)
        print(label, 'distance (m)', np.linalg.norm(position - goal), 'speed (m/s)', np.linalg.norm(velocity))
