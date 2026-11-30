"""
Candidate relative orbits in ROE space (Phase 2).

Builds the menu of loops the planner can choose from. Every candidate is passively safe:
seen end-on (radial / cross-track plane), the loop goes around the target with at least
d_min to spare, so the satellites stay apart even if the loop drifts along-track.

Two steps:
  1. Safe shapes. Sweep the knobs that decide safety:
       A   = a*|de|   up/down size of the loop (m)
       B   = a*|di|   side-to-side size of the loop (m)
       gap = theta - phi, timing offset between the two motions (deg)
     and keep a shape only if its minimum radial/cross-track separation >= d_min.
  2. Free knobs. For each safe shape, sweep the knobs that do NOT change safety:
       phi  where the chaser is on the loop at a given time (sun timing)
       dlam slides the whole loop forward/back along-track
     theta = phi + gap keeps the shape fixed, so every result is safe.

All candidates have da = 0 (no along-track drift).
"""
import itertools
import numpy as np

from coverage_model import A_T


def make_roe(A, B, phi_deg, theta_deg, dlam_m=0.0, a=A_T):
    """Same convention as leo_nmc.make_roe (with da = 0): returns [da, dlam, dex, dey, dix, diy]."""
    phi, th = np.deg2rad(phi_deg), np.deg2rad(theta_deg)
    return np.array([0.0, dlam_m / a,
                     A / a * np.cos(phi), A / a * np.sin(phi),
                     B / a * np.cos(th),  B / a * np.sin(th)])


def min_separation(A, B, gap_deg):
    """
    Closest approach in the radial/cross-track plane [m] (D'Amico e/i-vector separation):
        dr_min = sqrt(2) |de.di| / sqrt(de^2 + di^2 + |de+di| |de-di|)
    written in terms of the loop sizes A = a|de|, B = a|di| and the angle between them.
    gap = 0 or 180 deg -> min(A, B) (loop goes around the target); 90 deg -> 0 (through it).
    """
    g = np.deg2rad(gap_deg)
    dot = A * B * np.cos(g)
    plus = np.sqrt(A**2 + B**2 + 2 * dot)      # |de + di|
    minus = np.sqrt(A**2 + B**2 - 2 * dot)     # |de - di|
    return np.sqrt(2) * np.abs(dot) / np.sqrt(A**2 + B**2 + plus * minus)


def safe_shapes(A_list, B_list, gap_list, d_min=1e3):
    """Step 1: every (A, B, gap) whose end-on loop clears the target by at least d_min."""
    shapes = []
    for A, B, gap in itertools.product(A_list, B_list, gap_list):
        sep = min_separation(A, B, gap)
        if sep >= d_min:
            shapes.append((A, B, gap, sep))
    return shapes


def generate(A_list=np.arange(2e3, 6.01e3, 1e3),
             B_list=np.arange(1e3, 6.01e3, 1e3),
             gap_list=np.arange(0, 360, 15),
             phi_list=np.arange(0, 360, 15),
             dlam_list=(0.0,),
             d_min=1e3):
    """
    Step 1 + step 2. Returns a dict of arrays, one entry per candidate:
      roe (K, 6), A, B, gap, phi, theta, dlam, sep  (lengths in m, angles in deg)
    """
    rows = []
    for A, B, gap, sep in safe_shapes(A_list, B_list, gap_list, d_min):
        for phi, dlam in itertools.product(phi_list, dlam_list):
            theta = (phi + gap) % 360
            rows.append((make_roe(A, B, phi, theta, dlam), A, B, gap, phi, theta, dlam, sep))

    cols = list(zip(*rows))
    out = {"roe": np.array(cols[0])}
    for k, name in enumerate(["A", "B", "gap", "phi", "theta", "dlam", "sep"], start=1):
        out[name] = np.array(cols[k])
    return out


if __name__ == "__main__":
    from coverage_model import trajectory, orbit_samples

    # Check the closed-form separation against brute force on the actual trajectory.
    u = orbit_samples(1, per_orbit=3600)
    worst = 0.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        A, B = rng.uniform(1e3, 6e3, 2)
        phi, gap = rng.uniform(0, 360, 2)
        p = trajectory(make_roe(A, B, phi, phi + gap), u)
        brute = np.hypot(p[:, 0], p[:, 2]).min()
        worst = max(worst, abs(brute - min_separation(A, B, gap)))
    print(f"closed-form vs brute-force separation, worst error: {worst:.2f} m")

    A_list = np.arange(2e3, 6.01e3, 1e3)
    B_list = np.arange(1e3, 6.01e3, 1e3)
    gap_list = np.arange(0, 360, 15)
    shapes = safe_shapes(A_list, B_list, gap_list)
    n_total = len(A_list) * len(B_list) * len(gap_list)
    print(f"step 1: {len(shapes)} of {n_total} shapes are safe (d_min = 1 km)")
    kept = sorted({g for _, _, g, _ in shapes})
    print(f"        gaps that survive for at least one (A, B): {kept}")

    c = generate()
    print(f"step 2: {len(c['roe'])} candidates (each safe shape x 24 values of phi)")
    print(f"        smallest separation among candidates: {c['sep'].min():.0f} m")
