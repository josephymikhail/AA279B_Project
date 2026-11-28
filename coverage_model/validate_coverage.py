"""
Sanity checks and first look at the Phase 1 coverage model.

    python coverage/validate_coverage.py      (from the project root, or run it from this folder)
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(HERE))      # project root, for leo_nmc

from coverage import CubeTarget, Sun, trajectory, score, orbit_samples
from leo_nmc import make_roe

R_MAX = 10e3
PER_ORBIT = 96
target = CubeTarget(size=2.0, pts_per_side=8)
sun = Sun.from_ltan(10.5)           # 10:30 LTAN, equinox


def visible_faces(p, **kw):
    res = score(np.atleast_2d(p), target, R_MAX, **kw)
    return sorted(f for f, v in res["face_pct"].items() if v > 0)


# ---------------- 1. point checks ----------------
assert visible_faces([5e3, 0, 0]) == ["+R"], visible_faces([5e3, 0, 0])
assert visible_faces([0, -5e3, 0]) == ["-T"]
assert visible_faces([3e3, 0, 3e3]) == ["+N", "+R"]
assert visible_faces([15e3, 0, 0]) == [], "beyond r_max must see nothing"

noon_sun = Sun(beta=0.0, u_s=0.0)
# local noon (sun along +R), chaser above: +R face lit and in view
assert visible_faces([5e3, 0, 0], sun=noon_sun, u=[0.0]) == ["+R"]
# midnight: target in Earth's shadow
assert noon_sun.eclipsed([np.pi])[0] and not noon_sun.eclipsed([0.0])[0]
assert visible_faces([5e3, 0, 0], sun=noon_sun, u=[np.pi]) == []
# sun along +T: chaser below the target sees only the unlit -R face -> nothing
assert visible_faces([-5e3, 0, 0], sun=noon_sun, u=[-np.pi / 2]) == []
# sun nearly along +T, 10 deg above horizontal; chaser behind, looking toward the sun
# at ~21 deg off the sun line: +R is lit and facing, but rejected by 30 deg exclusion
p_glare, u_glare = [1e3, -5e3, 0], [np.deg2rad(-80)]
assert visible_faces(p_glare, sun=noon_sun, u=u_glare, sun_excl_deg=0.0) == ["+R"]
assert visible_faces(p_glare, sun=noon_sun, u=u_glare) == []
print("[1] point visibility checks passed (geometry + sun)")
print(f"    10:30 LTAN equinox: beta = {np.rad2deg(sun.beta):.1f} deg, "
      f"u_s = {np.rad2deg(sun.u_s):.1f} deg, eclipse fraction = "
      f"{sun.eclipsed(orbit_samples(1, 3600)).mean():.0%}")

# ---------------- 2. candidate orbits over one day ----------------
u = orbit_samples(n_orbits=15, per_orbit=PER_ORBIT)
phi_best = np.rad2deg(sun.u_s) + 180           # chaser kept on the sunlit side
orbits = {
    "Case 2 (A=10, B=5 km)":           make_roe(A=10e3, B=5e3),
    "in-plane (A=4, B=0 km)":          make_roe(A=4e3, B=0.0),
    "parallel (A=4, B=3), phi=0":      make_roe(A=4e3, B=3e3),
    "antiparallel (A=4, B=3), phi=0":  make_roe(A=4e3, B=3e3, theta_deg=180),
    f"parallel (A=4, B=3), phi={phi_best:.0f}":
        make_roe(A=4e3, B=3e3, phi_deg=phi_best, theta_deg=phi_best),
}

results = {}
for label, kw in [("no sun", {}), ("sun 10:30", dict(sun=sun, u=u))]:
    print(f"\n[2] one day (15 orbits), r_max = {R_MAX/1e3:.0f} km, {len(target.phi)} POIs, {label}")
    print(f"  {'orbit':34s} {'% seen':>7s} {'H/H0':>8s}   faces seen")
    for name, roe in orbits.items():
        res = score(trajectory(roe, u), target, R_MAX, **kw)
        results[(label, name)] = res
        faces = " ".join(f"{f}:{v:.0%}" for f, v in res["face_pct"].items())
        print(f"  {name:34s} {res['pct'][-1]:7.0%} {res['H_norm'][-1]:8.4f}   {faces}")

assert results[("no sun", "in-plane (A=4, B=0 km)")]["face_pct"]["+N"] == 0

# ---------------- 3. history carry-over ----------------
roe = orbits["parallel (A=4, B=3), phi=0"]
full = score(trajectory(roe, u), target, R_MAX, sun=sun, u=u)
h = len(u) // 2
first = score(trajectory(roe, u[:h]), target, R_MAX, sun=sun, u=u[:h])
second = score(trajectory(roe, u[h:]), target, R_MAX, prior_info=first["info"], sun=sun, u=u[h:])
assert np.isclose(second["H"][-1], full["H"][-1])
print("\n[3] prior_info carry-over matches a single run")

# ---------------- 4. phase sweep: does the sun make phi matter? ----------------
phis = np.arange(0, 360, 10)
sweep = {"H": [], "pct": []}
for ph in phis:
    res = score(trajectory(make_roe(A=4e3, B=3e3, phi_deg=ph, theta_deg=ph), u),
                target, R_MAX, sun=sun, u=u)
    sweep["H"].append(res["H_norm"][-1]); sweep["pct"].append(res["pct"][-1])
k = int(np.argmin(sweep["H"]))
print(f"\n[4] phi sweep (parallel A=4, B=3 km): best H at phi = {phis[k]} deg "
      f"(sun-side prediction {phi_best % 360:.0f} deg), "
      f"H/H0 range {min(sweep['H']):.4f}-{max(sweep['H']):.4f}")

# ---------------- plot ----------------
t_orb = np.arange(len(u)) / PER_ORBIT
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for name in orbits:
    res = results[("sun 10:30", name)]
    ax[0].plot(t_orb, res["H_norm"], label=name)
    ax[1].plot(t_orb, 100 * res["pct"], label=name)
ax[0].set_ylabel("H / H0  (1 = nothing seen)"); ax[0].set_yscale("log")
ax[1].set_ylabel("% POIs seen"); ax[1].legend(fontsize=7)
for a in ax[:2]:
    a.set_xlabel("orbits"); a.grid(True); a.set_title("with sun (10:30 LTAN)")
ax[2].plot(phis, sweep["H"], "o-")
ax[2].axvline(phi_best % 360, color="k", ls="--", label="chaser on sun side")
ax[2].set_yscale("log"); ax[2].set_xlabel("phi = theta (deg)"); ax[2].set_ylabel("H/H0 after 1 day")
ax[2].set_title("parallel A=4, B=3 km: phase vs sun"); ax[2].grid(True); ax[2].legend(fontsize=8)
fig.suptitle(f"Coverage of a 2 m cube, r_max = {R_MAX/1e3:.0f} km")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "coverage_validation.png"), dpi=150)
print("saved coverage_validation.png")
