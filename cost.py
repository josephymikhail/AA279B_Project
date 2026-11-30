"""
Fuel cost of candidate relative orbits (Phase 3).

Quick closed-form estimates the planner uses to put a delta-v on every candidate
without running Basilisk. Uses the same J2 model (Eq. 8 STM) and the same Eq. 22
lower bound as RelOrbitMaintenance, so the planner's estimate can be compared directly
with what the controller actually spends (its 'dv_lb_inplane' / 'ip_cost_over_lb').

Two numbers per candidate:
  transfer_dv     delta-v to go from the current ROE to the candidate in one control window
                  (pre-compensated for J2 drift over the window, as in Eq. 15)
  maintenance_dv  delta-v to hold the candidate against J2 drift for n_windows windows
                  (the same formula, with "from" = "to" = the candidate)

Both are lower bounds. The controller reaches them when the change is eccentricity-dominant
and costs somewhat more otherwise.

Standalone (no Basilisk import), so it can be used from plain Python.
"""
import numpy as np

MU = 3.986004415e14        # same constants as RelOrbitMaintenance (Basilisk Earth)
R_E = 6378.1366e3
J2 = 1.082626683e-3


def j2_params(a, i, e=0.0):
    """Secular J2 coefficients for the near-circular STM. Copy of RelOrbitMaintenance.j2_params."""
    n = np.sqrt(MU / a**3)
    eta = np.sqrt(1.0 - e**2)
    kappa = 0.75 * J2 * R_E**2 * np.sqrt(MU) / (a**3.5 * eta**4)
    P = 3 * np.cos(i)**2 - 1
    Q = 5 * np.cos(i)**2 - 1
    S = np.sin(2 * i)
    T = np.sin(i)**2
    u_dot = n + kappa * (eta * P + Q)
    return dict(a=a, n=n, kappa=kappa, Q=Q, u_dot=u_dot,
                dlam_da=-(1.5 * n + 3.5 * kappa * (1 + eta) * P),
                dlam_dix=-kappa * (4 + 3 * eta) * S,
                diy_da=3.5 * kappa * S,
                diy_dix=2 * kappa * T)


def stm(tau, p):
    """J2 STM for mean ROE, near-circular chief (Eq. 8). Copy of RelOrbitMaintenance.stm."""
    w = p["kappa"] * p["Q"] * tau
    Phi = np.eye(6)
    Phi[1, 0] = p["dlam_da"] * tau
    Phi[1, 4] = p["dlam_dix"] * tau
    Phi[2:4, 2:4] = [[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]
    Phi[5, 0] = p["diy_da"] * tau
    Phi[5, 4] = p["diy_dix"] * tau
    return Phi


def window_dv(droe, p, du):
    """
    Eq. 22 lower bound for a (pre-compensated) ROE change droe over a window of du [rad].
    droe: (6,) or (K, 6). Returns (in_plane, cross_track) delta-v [m/s], each (K,).
    In-plane bound written exactly as in RelOrbitMaintenance.optimal_control.
    """
    d = np.atleast_2d(droe)
    na = p["n"] * p["a"]
    D = abs(p["dlam_da"] / p["u_dot"])
    ip = na * np.maximum.reduce([np.abs(d[:, 0]) / 2,
                                 np.abs(d[:, 1]) / max(2.0, 2 * D * du),
                                 np.hypot(d[:, 2], d[:, 3]) / 2])
    oop = na * np.hypot(d[:, 4], d[:, 5])
    return ip, oop


def transfer_dv(roe_now, roe_cand, a, i, window_orbits=2):
    """
    Delta-v [m/s] to move from roe_now (6,) to each candidate roe_cand (K, 6) in one window.
    Includes the J2 drift over that window (so transfer_dv(x, x) = one window of maintenance).
    """
    p = j2_params(a, i)
    du = 2 * np.pi * window_orbits
    Phi = stm(du / p["u_dot"], p)
    droe = np.atleast_2d(roe_cand) - Phi @ np.asarray(roe_now, float)
    ip, oop = window_dv(droe, p, du)
    return ip + oop


def maintenance_dv(roe_cand, a, i, n_windows, window_orbits=2):
    """Delta-v [m/s] to hold each candidate (K, 6) for n_windows control windows against J2."""
    p = j2_params(a, i)
    du = 2 * np.pi * window_orbits
    Phi = stm(du / p["u_dot"], p)
    R = np.atleast_2d(roe_cand)
    ip, oop = window_dv(R - R @ Phi.T, p, du)
    return n_windows * (ip + oop)


if __name__ == "__main__":
    from candidates import make_roe
    from coverage_model import A_T, I_T

    orbits_per_day = 86400 / (2 * np.pi / j2_params(A_T, I_T)["u_dot"])
    windows_per_day = orbits_per_day / 2

    print("Holding cost per day (lower bound):")
    for A, B, th in [(4e3, 3e3, 0), (10e3, 5e3, 0), (4e3, 3e3, 90)]:
        x = make_roe(A, B, 0, th)
        dv = maintenance_dv(x, A_T, I_T, windows_per_day)[0]
        print(f"  A={A/1e3:4.0f} km  B={B/1e3:3.0f} km  theta={th:3d} deg  ->  {dv:.3f} m/s/day")
    print("  (theta = 0 puts the cross-track motion in di_x, which J2 drifts; theta = 90 puts it in di_y, which it doesn't)")

    x0 = make_roe(4e3, 3e3, 0, 0)
    print("\nTransfer from A=4 km, B=3 km, phi=theta=0:")
    for name, x1 in [("rotate phase 90 deg", make_roe(4e3, 3e3, 90, 90)),
                     ("grow to A=6 km", make_roe(6e3, 3e3, 0, 0)),
                     ("shift 2 km along-track", make_roe(4e3, 3e3, 0, 0, dlam_m=2e3))]:
        print(f"  {name:24s} {transfer_dv(x0, x1, A_T, I_T)[0]:.3f} m/s")
