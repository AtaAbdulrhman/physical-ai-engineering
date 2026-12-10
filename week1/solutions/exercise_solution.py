"""One possible solution to the Week 1 exercise.

Run it inside EXERCISE.ipynb, after the setup cells, with:
    %run -i solutions/exercise_solution.py

Idea: grasp, lift a little, then check the finger opening. If the fingers
closed all the way, the cube is not in the hand (we missed, or it slipped
out while lifting): open, and try the next point of a small spiral around
the (noisy) position we were given. Checking AFTER the lift matters: a
finger can pinch the edge of the cube, which looks like a grasp until you
lift.
"""
import numpy as np

EMPTY_HAND = -0.024          # finger position below this = closed on nothing
SPIRAL = [(0, 0)] + [(r * np.cos(a), r * np.sin(a))
                     for r in (0.012, 0.024)
                     for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]


def robust_policy(cube_xy):
    cx, cy = cube_xy
    for dx, dy in SPIRAL:
        x, y = cx + dx, cy + dy
        go((x, y, 0.10), OPEN, 0.6)
        go((x, y, 0.02), OPEN, 0.6)
        go((x, y, 0.02), CLOSED, 0.5)
        go((x, y, 0.08), CLOSED, 0.5)             # lift a little
        if finger_opening() > EMPTY_HAND:          # still something between the fingers
            break
        go((x, y, 0.08), OPEN, 0.3)                # missed: open and try the next spot
    go((x, y, 0.15), CLOSED, 0.5)
    go((*BOWL, 0.15), CLOSED, 1.2)
    go((*BOWL, 0.06), CLOSED, 0.6)
    go((*BOWL, 0.06), OPEN, 0.5)


print(f"robust success rate: {evaluate(robust_policy):.0%}")
