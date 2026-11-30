"""
Orbit selection (Phase 4): pick the single best relative orbit.

Given the target orbit and where the chaser starts, choose the one candidate loop that
gives the best trade between coverage and delta-v over the mission (default one day):

  for every candidate C (plus "stay on the starting orbit"):
      gain(C) = drop in H/H0 from flying C for the mission
      dv(C)   = transfer_dv(start -> C) + maintenance_dv(C, rest of mission)
      J(C)    = gain(C) - lam * dv(C)
  return the C with the largest J.

Simplifications (fine for a first pass):
  - Coverage of a loop repeats every orbit (the sun repeats once per orbit in a
    sun-synchronous orbit, and J2 is ignored when scoring), so each candidate's
    information is computed for one orbit and multiplied by the number of orbits flown.
  - Nothing is scored during the transfer window (default 2 orbits). Staying on the
    starting orbit scores the whole mission.
  - One fixed lam trades coverage for fuel. Sweep it to get the coverage-vs-dv curve.

Output: the chosen ROE (pass it to RelOrbitMaintenance as roe_des) with its shape and costs.
"""
import numpy as np

import candidates
from coverage_model import A_T, I_T, CubeTarget, Sun, trajectory, observe, orbit_samples
from cost import transfer_dv, maintenance_dv

SHAPE = ["A", "B", "gap", "phi", "theta", "dlam", "sep"]


def info_per_orbit(roe, target, sun, r_max=10e3, a=A_T, gsd_max=None, per_orbit=96, chunk=64):
    """(K, N) information each candidate collects on each POI in one orbit (sum of 1/d^2)."""
    u = orbit_samples(1, per_orbit)
    K, N = len(roe), len(target.phi)
    out = np.empty((K, N))
    for k0 in range(0, K, chunk):
        R = roe[k0:k0 + chunk]
        p = np.concatenate([trajectory(r, u, a) for r in R])
        _, info = observe(p, target, r_max, sun, np.tile(u, len(R)), gsd_max=gsd_max)
        out[k0:k0 + len(R)] = info.reshape(len(R), per_orbit, N).sum(axis=1)
    return out


def plan(roe0, a=A_T, i=I_T, ltan=10.5, sun_decl_deg=0.0, mission_orbits=15,
         window_orbits=2, lam=0.05, r_max=10e3, gsd_max=0.03, target=None, cands=None,
         info1=None):
    """
    Pick the best single relative orbit.

    roe0         : (6,) chaser's starting mean ROE
    a, i         : target orbit semi-major axis [m] and inclination [rad]
    ltan         : local time of ascending node [h]; sun_decl_deg sets the season (0 = equinox)
    mission_orbits : how long the chaser will fly the chosen loop (15 ~ one day)
    lam          : weight on delta-v, in (H/H0) per (m/s). 0 = ignore fuel.
    gsd_max      : resolution requirement [m/pixel]; 0.03 m = within 3 km for a 10 urad camera.
                   None = any picture within r_max counts.
    cands        : output of candidates.generate() (built if None)
    info1        : precomputed info_per_orbit for cands + roe0 (reuse it across lam values;
                   it depends on the target orbit, sun and roe0, not on lam)

    Returns dict: roe, shape (A, B, gap, phi, theta, dlam, sep; None if it stays put),
                  stayed, dv_transfer, dv_maint, dv_total, gain, H_norm, pct, face_pct,
                  plus info1 and cands for reuse.
    """
    target = CubeTarget(size=2.0) if target is None else target
    sun = Sun.from_ltan(ltan, i=i, sun_decl_deg=sun_decl_deg, a=a)
    if cands is None:
        cands = candidates.generate()

    # candidate ROE for this target orbit, plus the starting orbit as a "stay" option
    roe = np.array([candidates.make_roe(A, B, ph, th, dl, a=a) for A, B, ph, th, dl in
                    zip(cands["A"], cands["B"], cands["phi"], cands["theta"], cands["dlam"])])
    roe = np.vstack([roe, roe0])
    start = len(roe) - 1
    if info1 is None:
        info1 = info_per_orbit(roe, target, sun, r_max, a, gsd_max)

    # coverage over the mission (no pictures during the transfer, unless staying put)
    n_obs = np.full(len(roe), mission_orbits - window_orbits, float)
    n_obs[start] = mission_orbits
    I = n_obs[:, None] * info1
    w = r_max**2 if gsd_max is None else (gsd_max / 10e-6)**2   # one picture at the limit halves uncertainty
    H_norm = np.sum(target.phi / (1.0 / w + I), axis=1) / (np.sum(target.phi) * w)
    gain = 1.0 - H_norm

    # fuel: one transfer window (includes J2 drift over it) + hold for the rest
    n_hold = mission_orbits / window_orbits - 1
    dv_tr = transfer_dv(roe0, roe, a, i, window_orbits)
    dv_hold = maintenance_dv(roe, a, i, n_hold, window_orbits)
    J = gain - lam * (dv_tr + dv_hold)

    k = int(np.argmax(J))
    seen = I[k] > 0
    return dict(
        roe=roe[k], stayed=(k == start),
        shape=None if k == start else {f: float(cands[f][k]) for f in SHAPE},
        dv_transfer=float(dv_tr[k]), dv_maint=float(dv_hold[k]),
        dv_total=float(dv_tr[k] + dv_hold[k]), gain=float(gain[k]),
        H_norm=float(H_norm[k]), pct=float(seen.mean()),
        face_pct={name: float(seen[target.face == f].mean())
                  for f, name in enumerate(target.face_names)},
        info1=info1, cands=cands)


def describe(res):
    s = res["shape"]
    if s is None:
        loop = "stay on the starting orbit"
    else:
        loop = (f"A = {s['A']/1e3:.0f} km, B = {s['B']/1e3:.0f} km, gap = {s['gap']:.0f} deg, "
                f"phi = {s['phi']:.0f} deg, theta = {s['theta']:.0f} deg")
    return (f"{loop}\n  dv = {res['dv_total']:.2f} m/s (move {res['dv_transfer']:.2f} + "
            f"hold {res['dv_maint']:.2f}), H/H0 = {res['H_norm']:.3f}, seen = {res['pct']:.0%}")


if __name__ == "__main__":
    import time

    # chaser starts on a safe 4 km x 3 km loop with the default (bad-sun) timing phi = 0
    roe0 = candidates.make_roe(4e3, 3e3, 0, 0)

    t0 = time.time()
    res = plan(roe0, lam=0.05)
    print(f"(scored {len(res['info1'])} candidates in {time.time() - t0:.1f} s)\n")
    print("Best orbit for lam = 0.05 per m/s, one day, 10:30 orbit:")
    print(" ", describe(res))
    print("  per-face seen:", {k: f"{v:.0%}" for k, v in res["face_pct"].items()})

    print("\nCoverage vs delta-v (sweep lam):")
    print(f"{'lam':>6} {'dv m/s':>7} {'H/H0':>6} {'seen':>5}  moves?")
    for lam in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]:
        r = plan(roe0, lam=lam, cands=res["cands"], info1=res["info1"])
        print(f"{lam:6.2f} {r['dv_total']:7.2f} {r['H_norm']:6.3f} {r['pct']:5.0%}  "
              f"{'no' if r['stayed'] else 'yes'}")
