"""Coverage model package. Lets project-root scripts do `from coverage import CubeTarget, ...`.

Note: this local package shadows the third-party `coverage` (code-coverage tool) when
scripts are run from the project root.
"""
from .coverage import A_T, I_T, R_E, FACES, CubeTarget, Sun, trajectory, observe, score, orbit_samples
