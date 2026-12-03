"""
Full closed-loop surveillance mission in Basilisk.

    Basilisk truth (two spacecraft, J2)
        │ chief / chaser SCStatesMsg
        ▼
    CoverageGuidance  (Basilisk module, this file)
        - takes an image every frame (96/orbit) and accumulates per-POI information from the
          TRUE relative geometry (coverage_model.observe, with the sun model)
        - every `replan_orbits` it re-runs orbit selection from the CURRENT state:
            options = all safe candidates (candidates.py) + "keep current target" + "stay here"
            J = [H/H0 now − H/H0 after the remaining horizon] − lam · Δv(transfer + hold)
          using the information already collected as the prior (so it values what is still
          missing), cost.py for Δv, and an optional Δv budget and switching threshold
        - publishes the chosen ROE on desROEOutMsg (THRArrayCmdForceMsg, thrForce[:6], the
          convention RelOrbitMaintenance's guidance mode reads)
        │
        ▼
    LoggedRelOrbitMaintenance  (RelOrbitMaintenance in guidance mode, plus logging)
        - reads the desired ROE at each control window; if guidance changes the target
          mid-window it replans immediately instead of finishing the old window
        - thruster failures exactly as in RelOrbitMaintenance (failure_prob)
        │ CmdForceInertialMsg
        ▼
    ExtForceTorque on the chaser

Entry points
------------
    prepare_planning(...)   candidate set + per-orbit information of every candidate (~40 s).
                            Deterministic, cached in-process; build once, reuse for every run.
    plan_step(...)          one selection decision (what the guidance module calls in the loop)
    run_mission(...)        one full mission; every random draw controlled by `seed`
    monte_carlo(...)        many seeds, optionally in parallel (planning data sent once per worker)
    plot_run(res)           quick-look figure

Randomness (independent streams spawned from `seed`):
    failure_prob     each commanded burn component is dropped with this probability
    roe0_sigma_m     1-sigma dispersion of the true initial ROE [m]
    nav_sigma_m      1-sigma noise on the ROE estimates used by guidance and control [m]
"""
import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.utilities import SimulationBaseClass, macros, simIncludeGravBody, orbitalMotion
from Basilisk.simulation import spacecraft, extForceTorque
from Basilisk.utilities.supportDataTools.dataFetcher import get_path, DataFile

import candidates
import planner
from cost import j2_params, transfer_dv, maintenance_dv, MU, R_E as R_E_COST, J2
from coverage_model import A_T, I_T, CubeTarget, Sun, observe
from RelOrbitMaintenance import RelOrbitMaintenance
from mc_analysis import analyze_mc

PLAN_KEYS = ("a", "inc_deg", "ltan", "sun_decl_deg", "gsd_max", "r_max", "cand_kwargs",
             "target", "frames_per_orbit")
_PLAN_CACHE = {}
_MAX_EFF = getattr(messaging, "MAX_EFF_CNT", 36)


# =====================================================================================
# Helpers
# =====================================================================================
def sso_inclination_deg(alt_m, R_E=6378.137e3):
    """Sun-synchronous inclination for a circular orbit at altitude alt_m (J2 only)."""
    a = R_E + alt_m
    n = np.sqrt(MU / a**3)
    raan_dot = 2 * np.pi / (365.2422 * 86400)
    return float(np.rad2deg(np.arccos(-raan_dot / (1.5 * n * J2 * (R_E_COST / a) ** 2))))


def roe_to_chaser_elements(roe, a, inc, raan0=0.0, u0=0.0):
    """leo_nmc.roe_to_chaser_elements with the target orbit as arguments instead of globals."""
    da, dlam, dex, dey, dix, diy = roe
    oe = orbitalMotion.ClassicElements()
    oe.a = a * (1.0 + da)
    oe.e = float(np.hypot(dex, dey))
    oe.omega = float(np.arctan2(dey, dex)) if oe.e > 0 else 0.0
    oe.i = inc + dix
    dOmega = diy / np.sin(inc)
    oe.Omega = raan0 + dOmega
    u = u0 + dlam - dOmega * np.cos(inc)
    M = np.mod(u - oe.omega, 2 * np.pi)
    oe.f = orbitalMotion.E2f(orbitalMotion.M2E(M, oe.e), oe.e)
    return oe


def _rtn_basis(r, v):
    R = r / np.linalg.norm(r, axis=-1, keepdims=True)
    N = np.cross(r, v)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    return R, np.cross(N, R), N


def _arg_lat(r, v):
    """Chief true argument of latitude from the ascending node [rad, (-pi, pi]]."""
    h = np.cross(r, v)
    w = h / np.linalg.norm(h, axis=-1, keepdims=True)
    node = np.cross(np.array([0.0, 0.0, 1.0]), h)
    n_hat = node / np.linalg.norm(node, axis=-1, keepdims=True)
    q_hat = np.cross(w, n_hat)
    return np.arctan2(np.sum(r * q_hat, -1), np.sum(r * n_hat, -1))


def _roe(rt, vt, rc, vc):
    """Osculating ROE with the controller's own rv -> ROE conversion."""
    oe_c = RelOrbitMaintenance.rv_to_oe(rt, vt, MU)
    oe_d = RelOrbitMaintenance.rv_to_oe(rc, vc, MU)
    return RelOrbitMaintenance.elements_to_roe(oe_c, oe_d)


def _rel_rtn(rt, vt, rc):
    R, T, N = _rtn_basis(rt, vt)
    d = rc - rt
    return np.stack([np.sum(d * R, -1), np.sum(d * T, -1), np.sum(d * N, -1)], -1)


def roe_shape(roe, a):
    """ROE -> loop parameters used across the repo (A, B, dlam, da in m; angles in deg)."""
    da, dlam, dex, dey, dix, diy = roe
    phi = np.rad2deg(np.arctan2(dey, dex)) % 360
    theta = np.rad2deg(np.arctan2(diy, dix)) % 360
    return dict(A=a * np.hypot(dex, dey), B=a * np.hypot(dix, diy), phi=phi, theta=theta,
                gap=(theta - phi) % 360, dlam=a * dlam, da=a * da)


def _wrap_err(d):
    """ROE difference with the dlambda component wrapped to (-pi, pi]."""
    d = np.array(d, float)
    d[..., 1] = np.angle(np.exp(1j * d[..., 1]))
    return d


# =====================================================================================
# Planning data (static part of the selection problem) and one selection step
# =====================================================================================
def prepare_planning(a=A_T, inc_deg=np.rad2deg(I_T), ltan=10.5, sun_decl_deg=0.0,
                     gsd_max=0.03, r_max=10e3, cand_kwargs=None, target=None,
                     frames_per_orbit=96):
    """
    Everything about selection that does not change during a mission: the safe candidate
    loops and the information each collects on each POI in one orbit. Expensive (~40 s for
    the default ~10k candidates), deterministic, cached in-process.
    """
    ck = cand_kwargs or {}
    key = (a, inc_deg, ltan, sun_decl_deg, gsd_max, r_max, frames_per_orbit,
           repr(sorted((k, np.asarray(v).tobytes()) for k, v in ck.items())),
           None if target is None else id(target))
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key]
    inc = np.deg2rad(inc_deg)
    target = CubeTarget(size=2.0) if target is None else target
    sun = Sun.from_ltan(ltan, i=inc, sun_decl_deg=sun_decl_deg, a=a)
    cands = candidates.generate(**ck)
    cand_roe = np.array([candidates.make_roe(A, B, ph, th, dl, a=a) for A, B, ph, th, dl in
                         zip(cands["A"], cands["B"], cands["phi"], cands["theta"], cands["dlam"])])
    info1 = planner.info_per_orbit(cand_roe, target, sun, r_max, a, gsd_max, frames_per_orbit)
    pd = dict(a=a, inc=inc, inc_deg=inc_deg, ltan=ltan, sun_decl_deg=sun_decl_deg,
              gsd_max=gsd_max, r_max=r_max, frames_per_orbit=frames_per_orbit, target=target,
              sun=sun, cands=cands, cand_roe=cand_roe, info1=info1,
              w=r_max**2 if gsd_max is None else (gsd_max / 10e-6) ** 2)   # as planner.plan
    _PLAN_CACHE[key] = pd
    return pd


def plan_step(pd, roe_meas, prior_info, horizon_orbits, window_orbits=2, lam=0.05,
              roe_keep=None, dv_remaining=np.inf, switch_threshold=0.0):
    """
    One orbit-selection decision from the current state (planner.plan generalised to a
    non-zero prior and a remaining horizon).

    roe_meas     current (estimated) ROE of the chaser
    prior_info   (N,) information already collected on each POI
    roe_keep     the target currently being flown (None at the start)
    Options: every candidate (no pictures during the transfer window) plus a reference option
    that images the whole horizon: "keep" the current target, or before any target exists,
    "stay" on the current loop (da zeroed), like planner.plan's stay-on-roe0 option.
    Options whose predicted Δv exceeds dv_remaining are excluded (keep/stay always allowed).
    A switch away from keep/stay needs J to improve by more than switch_threshold.
    """
    a, inc, target, w = pd["a"], pd["inc"], pd["target"], pd["w"]
    if roe_keep is not None:                  # flying a target: staying = keeping it
        ref, ref_kind = np.array(roe_keep, float), "keep"
    else:                                     # first decision: stay on the current loop
        ref, ref_kind = np.array(roe_meas, float), "stay"
        ref[0] = 0.0                          # ... without its along-track drift
    info_x = planner.info_per_orbit(ref[None, :], target, pd["sun"], pd["r_max"], a,
                                    pd["gsd_max"], pd["frames_per_orbit"])
    K = len(pd["cand_roe"])
    roe = np.vstack([pd["cand_roe"], ref])
    info = np.vstack([pd["info1"], info_x])
    i_ref = K

    n_obs = np.full(len(roe), max(horizon_orbits - window_orbits, 0.0))
    n_obs[K:] = horizon_orbits
    H0 = np.sum(target.phi) * w
    H_now = np.sum(target.phi / (1.0 / w + prior_info)) / H0
    I = prior_info[None, :] + n_obs[:, None] * info
    H_new = np.sum(target.phi / (1.0 / w + I), axis=1) / H0
    gain = H_now - H_new

    n_hold = max(horizon_orbits / window_orbits - 1.0, 0.0)
    dv_tr = transfer_dv(roe_meas, roe, a, inc, window_orbits)
    dv_hold = maintenance_dv(roe, a, inc, n_hold, window_orbits)
    dv = dv_tr + dv_hold
    J = gain - lam * dv
    over = dv > dv_remaining
    over[K:] = False
    J[over] = -np.inf

    k = int(np.argmax(J))
    if k != i_ref and J[k] - J[i_ref] < switch_threshold:
        k = i_ref
    kind = ref_kind if k == i_ref else "candidate"
    seen = I[k] > 0
    return dict(kind=kind, roe=roe[k].copy(), shape=roe_shape(roe[k], a), J=float(J[k]),
                J_ref=float(J[i_ref]), gain=float(gain[k]), H_now=float(H_now),
                H_pred=float(H_new[k]), pct_pred=float(seen.mean()),
                dv_transfer=float(dv_tr[k]), dv_hold=float(dv_hold[k]), dv_pred=float(dv[k]),
                n_excluded_budget=int(over.sum()),
                cand_index=k if kind == "candidate" else None)


# =====================================================================================
# Guidance module: in-loop coverage bookkeeping + periodic re-selection
# =====================================================================================
class CoverageGuidance(sysModel.SysModel):
    """
    Inputs : chiefTransInMsg, chaserTransInMsg (SCStatesMsg), forceInMsg (CmdForceInertialMsg,
             the controller's output, used to count Δv spent for the budget)
    Output : desROEOutMsg (THRArrayCmdForceMsg, desired ROE in thrForce[:6])
    """

    def __init__(self, pd, mission_orbits, window_orbits=2, replan_orbits=4, lam=0.05,
                 horizon_orbits=None, dv_budget=None, switch_threshold=0.0, roe_fixed=None,
                 mass=1000.0, dt=1.0, nav_sigma=0.0, nav_rng=None):
        super().__init__()
        self.chiefTransInMsg = messaging.SCStatesMsgReader()
        self.chaserTransInMsg = messaging.SCStatesMsgReader()
        self.forceInMsg = messaging.CmdForceInertialMsgReader()
        self.desROEOutMsg = messaging.THRArrayCmdForceMsg()

        self.pd, self.lam, self.window_orbits = pd, lam, window_orbits
        self.mission_orbits, self.horizon_orbits = mission_orbits, horizon_orbits
        self.dv_budget = np.inf if dv_budget is None else dv_budget
        self.switch_threshold, self.roe_fixed = switch_threshold, roe_fixed
        self.mass, self.dt = mass, dt
        self.nav_sigma = np.broadcast_to(np.asarray(nav_sigma, float), (6,))
        self.nav_rng = nav_rng if nav_rng is not None else np.random.default_rng()

        self.period = 2 * np.pi / j2_params(pd["a"], pd["inc"])["u_dot"]
        self.t_frame = self.period / pd["frames_per_orbit"]
        T_end = mission_orbits * self.period
        step = mission_orbits if replan_orbits is None else replan_orbits
        self.replan_times = np.arange(0.0, T_end - 1e-6, step * self.period)

        N = len(pd["target"].phi)
        self.info = np.zeros(N)
        self.dv_used = 0.0
        self.roe_des = None
        self.next_frame, self.i_plan = 0.0, 0
        self.frames = dict(t=[], u=[], inst_visible=[], pct=[], H_norm=[])
        self.replans = []

    def _publish(self, t_ns):
        pl = messaging.THRArrayCmdForceMsgPayload()
        f = np.zeros(_MAX_EFF)
        f[:6] = self.roe_des
        pl.thrForce = f.tolist()
        self.desROEOutMsg.write(pl, t_ns, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        t = CurrentSimNanos * 1e-9
        if self.forceInMsg.isWritten():                       # Δv executed last step
            F = np.array(self.forceInMsg().forceRequestInertial)
            self.dv_used += np.linalg.norm(F) * self.dt / self.mass

        do_frame = t >= self.next_frame - 1e-9
        do_plan = self.i_plan < len(self.replan_times) and t >= self.replan_times[self.i_plan] - 1e-9
        if do_frame or do_plan:
            c, d = self.chiefTransInMsg(), self.chaserTransInMsg()
            rt, vt = np.array(c.r_BN_N), np.array(c.v_BN_N)
            rc, vc = np.array(d.r_BN_N), np.array(d.v_BN_N)

        if do_frame:                                          # take a picture
            pd = self.pd
            u = float(_arg_lat(rt, vt))
            V, info = observe(_rel_rtn(rt, vt, rc)[None, :], pd["target"], pd["r_max"],
                              pd["sun"], np.array([u]), gsd_max=pd["gsd_max"])
            self.info += info[0]
            phi, w = pd["target"].phi, pd["w"]
            self.frames["t"].append(t)
            self.frames["u"].append(u)
            self.frames["inst_visible"].append(V[0].mean())
            self.frames["pct"].append((self.info > 0).mean())
            self.frames["H_norm"].append(np.sum(phi / (1 / w + self.info)) / (np.sum(phi) * w))
            self.next_frame += self.t_frame

        if do_plan:
            roe_true = _roe(rt, vt, rc, vc)
            roe_est = roe_true + self.nav_rng.normal(0.0, 1.0, 6) * self.nav_sigma
            elapsed = t / self.period
            remaining = self.mission_orbits - elapsed
            horizon = remaining if self.horizon_orbits is None else min(self.horizon_orbits, remaining)
            if self.roe_fixed is not None:
                dec = dict(kind="fixed", roe=np.array(self.roe_fixed, float),
                           shape=roe_shape(self.roe_fixed, self.pd["a"]))
            else:
                dec = plan_step(self.pd, roe_est, self.info, horizon, self.window_orbits,
                                self.lam, roe_keep=self.roe_des,
                                dv_remaining=self.dv_budget - self.dv_used,
                                switch_threshold=self.switch_threshold)
            switched = self.roe_des is None or not np.array_equal(dec["roe"], self.roe_des)
            self.roe_des = dec["roe"]
            self.replans.append(dict(dec, t=t, elapsed_orbits=elapsed, horizon_orbits=horizon,
                                     roe_true=roe_true, roe_est=roe_est, switched=switched,
                                     dv_used=self.dv_used, pct_now=float((self.info > 0).mean())))
            self.i_plan += 1

        self._publish(CurrentSimNanos)


# =====================================================================================
# Controller: RelOrbitMaintenance in guidance mode, with logging and nav noise
# =====================================================================================
class LoggedRelOrbitMaintenance(RelOrbitMaintenance):
    """
    RelOrbitMaintenance (guidance=True) plus:
      - immediate replan when the desired ROE on desROEInMsg changes
      - per-window log (true/estimated ROE, target, commanded Δv, optimality diagnostics)
      - per-burn log (scheduled vs executed time, chief arg. of latitude, commanded/executed
        RTN Δv, chaser RTN position, status fired / failed / partial / dropped / not_reached)
      - optional Gaussian noise on the ROE estimate used for planning (nav_sigma, dimensionless)
    The control law and the failure draw are the parent's, untouched.
    """

    def __init__(self, *args, nav_sigma=0.0, nav_rng=None, **kw):
        super().__init__(*args, guidance=True, **kw)
        self.nav_sigma = np.broadcast_to(np.asarray(nav_sigma, float), (6,))
        self.nav_rng = nav_rng if nav_rng is not None else np.random.default_rng()
        self.windows, self.burn_log, self._pending = [], [], []
        self._last_out = self._roe_true = self._roe_est = self._des_used = None

    def rv_to_roe(self):
        roe, oe, u = super().rv_to_roe()
        self._roe_true = roe.copy()
        roe = roe + self.nav_rng.normal(0.0, 1.0, 6) * self.nav_sigma
        self._roe_est = roe.copy()
        return roe, oe, u

    def optimal_control(self, *args, **kw):
        self._des_used = np.array(self.desROEInMsg().thrForce)[:6]
        self._last_out = super().optimal_control(*args, **kw)
        return self._last_out

    def UpdateState(self, CurrentSimNanos):
        new_des = np.array(self.desROEInMsg().thrForce)[:6]
        forced = self._des_used is not None and not np.array_equal(new_des, self._des_used) \
            and CurrentSimNanos < self.next_plan
        if forced:
            self.next_plan = CurrentSimNanos
        replan = CurrentSimNanos >= self.next_plan
        n_before = len(self.burn_times)
        if replan:
            for e in self._pending:
                e["status"] = "dropped"
            self._pending = []

        super().UpdateState(CurrentSimNanos)
        t = CurrentSimNanos * 1e-9

        if replan:
            out, w = self._last_out, len(self.windows)
            self.windows.append(dict(
                window=w, t_start=t, forced=forced, u_start_deg=float(np.rad2deg(self.u0) % 360),
                roe_true=self._roe_true, roe_est=self._roe_est, roe_des=self._des_used.copy(),
                dv_commanded=out["dv_total"], dv_lb_inplane=out["dv_lb_inplane"],
                dv_oop_ideal=out["dv_oop_ideal"], ecc_dominant=out["ecc_dominant"],
                ip_cost_over_lb=out["ip_cost_over_lb"], n_burns=len(out["maneuvers"])))
            for j, m in enumerate(out["maneuvers"]):
                e = dict(window=w, idx=j, t_sched=t + m["dt"],
                         u_sched_deg=float(np.rad2deg(m["u"]) % 360),
                         dv_cmd_rtn=np.array(m["dv_rtn"]), status="pending")
                self._pending.append(e)
                self.burn_log.append(e)
            n_before = len(out["maneuvers"])

        if len(self.burn_times) < n_before:                  # parent popped one burn this step
            e = self._pending.pop(0)
            c, d = self.chiefTransInMsg(), self.chaserTransInMsg()
            rt, vt, rc = np.array(c.r_BN_N), np.array(c.v_BN_N), np.array(d.r_BN_N)
            R, T, N = _rtn_basis(rt, vt)
            dv_in = np.array(self.cmdForceOutMsg.read().forceRequestInertial) * self.dt / self.m
            dv_exe = np.array([dv_in @ R, dv_in @ T, dv_in @ N])
            cmd_on, exe_on = np.abs(e["dv_cmd_rtn"]) > 0, np.abs(dv_exe) > 1e-12
            e.update(t_exec=t, dv_exe_rtn=dv_exe, u_exec_deg=float(np.rad2deg(_arg_lat(rt, vt)) % 360),
                     chaser_rtn=_rel_rtn(rt, vt, rc), chaser_r_N=rc,
                     status=("fired" if np.array_equal(cmd_on, exe_on) else
                             "failed" if not exe_on.any() else "partial"))


# =====================================================================================
# The mission
# =====================================================================================
def run_mission(
        # --- mission & selection ----------------------------------------------------
        roe0=None,               # starting ROE (6,), default 4 km x 3 km, phi = theta = 0
        mission_orbits=15,       # mission (and sim) length in orbits; 15 ~ one day
        replan_orbits=4,         # guidance re-selection interval (orbits); None = select once
        horizon_orbits=None,     # selection horizon; None = rest of the mission
        lam=0.05,                # weight on Δv, (H/H0) per (m/s)
        dv_budget=None,          # total Δv budget [m/s]; options predicted to exceed it are cut
        switch_threshold=0.0,    # J improvement needed to leave the current target
        roe_des=None,            # fixed target ROE: skip selection entirely (baseline runs)
        planning=None,           # prepare_planning(...) output (reuse it across runs)
        gsd_max=0.03, r_max=10e3, cand_kwargs=None, target=None, frames_per_orbit=96,
        # --- control ----------------------------------------------------------------
        window_orbits=2,         # control window (orbits), also used by selection's Δv model
        failure_prob=0.0,        # probability each commanded burn component does not fire
        # --- random dispersions -----------------------------------------------------
        seed=None,
        roe0_sigma_m=0.0,        # 1-sigma true initial ROE dispersion [m], scalar or (6,)
        nav_sigma_m=0.0,         # 1-sigma ROE estimate noise at each plan [m], scalar or (6,)
        # --- target orbit / environment ---------------------------------------------
        a=A_T, inc_deg=np.rad2deg(I_T), ltan=10.5, sun_decl_deg=0.0, use_j2=True,
        # --- simulation -------------------------------------------------------------
        dt=1.0, mass=1000.0, rec_dt=10.0, keep_trajectory=True, progress=False):
    """
    One full closed-loop mission. Returns a dict:

      summary    flat dict of scalars (inputs + outcomes): one row of a Monte Carlo table
      replans    guidance decisions: t, kind (candidate/keep/stay/fixed), roe (selected ROE),
                 shape, predicted gain / H / pct / Δv, coverage and Δv used at that time,
                 switched flag
      windows    control windows: t_start, forced, roe_true/est, roe_des, commanded Δv, ...
                 and arrival_err_m (error vs the previous window's target, if it completed)
      burns      every burn: t_sched, t_exec, u_sched/exec_deg, dv_cmd_rtn, dv_exe_rtn,
                 chaser_rtn (location in target RTN), status
      coverage   per frame: t, u_deg, inst_visible, pct (cumulative), H_norm; face_pct at end
      t, rel_rtn, roe, roe_des_t, roe_err_m       (if keep_trajectory)
    Units: m, m/s, s from epoch (target at u = 0), deg.
    """
    if window_orbits < 1:
        raise ValueError("window_orbits must be >= 1 (the in-plane triplet needs ~1 orbit).")
    if replan_orbits is not None and replan_orbits < window_orbits:
        replan_orbits = window_orbits
        #raise ValueError("replan_orbits should be >= window_orbits, or transfers never finish.")
    inc = np.deg2rad(inc_deg)

    plan_kw = dict(a=a, inc_deg=inc_deg, ltan=ltan, sun_decl_deg=sun_decl_deg, gsd_max=gsd_max,
                   r_max=r_max, cand_kwargs=cand_kwargs, target=target,
                   frames_per_orbit=frames_per_orbit)
    if planning is None:
        planning = prepare_planning(**plan_kw)
    else:
        for k in ("a", "inc_deg", "ltan", "sun_decl_deg", "gsd_max", "r_max", "frames_per_orbit"):
            if planning[k] != plan_kw[k]:
                raise ValueError(f"planning was built with {k}={planning[k]}, run asks {plan_kw[k]}")
    pd = planning

    ss = np.random.SeedSequence(seed)
    s_fail, s_init, s_nav_g, s_nav_c = ss.spawn(4)
    np.random.seed(s_fail.generate_state(1)[0])          # controller draws failures from here
    init_rng = np.random.default_rng(s_init)

    roe0 = candidates.make_roe(4e3, 3e3, 0, 0, a=a) if roe0 is None else np.asarray(roe0, float)
    roe0_true = roe0 + init_rng.normal(0.0, 1.0, 6) * np.broadcast_to(roe0_sigma_m, 6) / a
    nav_sigma = np.broadcast_to(nav_sigma_m, 6) / a

    # ---- Basilisk ------------------------------------------------------------------------
    period = 2 * np.pi / j2_params(a, inc)["u_dot"]
    sim = SimulationBaseClass.SimBaseClass()
    proc = sim.CreateNewProcess("proc")
    proc.addTask(sim.CreateNewTask("task", macros.sec2nano(dt)))

    grav = simIncludeGravBody.gravBodyFactory()
    earth = grav.createEarth()
    earth.isCentralBody = True
    if use_j2:
        try:
            earth.useSphericalHarmParams = True
            simIncludeGravBody.loadGravFromFile(
                get_path(DataFile.LocalGravData.GGM03S_J2_only), earth.spherHarm, 2)
        except Exception:
            earth.useSphericalHarmonicsGravityModel(
                str(get_path(DataFile.LocalGravData.GGM03S_J2_only)), 2)

    oe_t = orbitalMotion.ClassicElements()
    oe_t.a, oe_t.e, oe_t.i, oe_t.Omega, oe_t.omega, oe_t.f = a, 0.0, inc, 0.0, 0.0, 0.0

    def make_sc(name, oe):
        sc = spacecraft.Spacecraft()
        sc.ModelTag = name
        sc.gravField.gravBodies = spacecraft.GravBodyVector(list(grav.gravBodies.values()))
        sc.hub.r_CN_NInit, sc.hub.v_CN_NInit = orbitalMotion.elem2rv(earth.mu, oe)
        sc.hub.mHub = mass
        sim.AddModelToTask("task", sc, 1)
        rec = sc.scStateOutMsg.recorder(macros.sec2nano(rec_dt))
        sim.AddModelToTask("task", rec)
        return sc, rec

    tgt, rec_t = make_sc("target", oe_t)
    chs, rec_c = make_sc("chaser", roe_to_chaser_elements(roe0_true, a, inc))

    guid = CoverageGuidance(pd, mission_orbits, window_orbits, replan_orbits, lam,
                            horizon_orbits, dv_budget, switch_threshold, roe_des, mass, dt,
                            nav_sigma, np.random.default_rng(s_nav_g))
    guid.ModelTag = "guidance"
    sim.AddModelToTask("task", guid, 0)                   # after dynamics, before control
    ctrl = LoggedRelOrbitMaintenance([a, 0.0, inc, 0.0], mass, dt, window_length=window_orbits,
                                     failure_prob=failure_prob, nav_sigma=nav_sigma,
                                     nav_rng=np.random.default_rng(s_nav_c))
    ctrl.ModelTag = "control"
    sim.AddModelToTask("task", ctrl, -1)
    ext = extForceTorque.ExtForceTorque()
    chs.addDynamicEffector(ext)
    sim.AddModelToTask("task", ext, -1)

    guid.chiefTransInMsg.subscribeTo(tgt.scStateOutMsg)
    guid.chaserTransInMsg.subscribeTo(chs.scStateOutMsg)
    guid.forceInMsg.subscribeTo(ctrl.cmdForceOutMsg)
    ctrl.chiefTransInMsg.subscribeTo(tgt.scStateOutMsg)
    ctrl.chaserTransInMsg.subscribeTo(chs.scStateOutMsg)
    ctrl.desROEInMsg.subscribeTo(guid.desROEOutMsg)
    ext.cmdForceInertialInMsg.subscribeTo(ctrl.cmdForceOutMsg)

    sim.SetProgressBar(progress)
    sim.InitializeSimulation()
    sim.ConfigureStopTime(macros.sec2nano(mission_orbits * period))
    sim.ExecuteSimulation()
    for e in ctrl._pending:
        e["status"] = "not_reached"

    # ---- post-process --------------------------------------------------------------------
    t = np.array(rec_t.times()) * macros.NANO2SEC
    rt, vt = np.array(rec_t.r_BN_N), np.array(rec_t.v_BN_N)
    rc, vc = np.array(rec_c.r_BN_N), np.array(rec_c.v_BN_N)
    rel = _rel_rtn(rt, vt, rc)

    W = ctrl.windows
    for k, w in enumerate(W):
        w["err_vs_own_target_m"] = _wrap_err(w["roe_true"] - w["roe_des"]) * a
        done = k > 0 and not w["forced"]      # previous window ran to completion
        w["arrival_err_m"] = _wrap_err(w["roe_true"] - W[k - 1]["roe_des"]) * a if done else None
    arr = np.array([np.linalg.norm(w["arrival_err_m"]) for w in W if w["arrival_err_m"] is not None])

    fr = {k: np.array(v) for k, v in guid.frames.items()}
    tgt_model = pd["target"]
    seen = guid.info > 0
    face_pct = {n: float(seen[tgt_model.face == f].mean()) for f, n in enumerate(tgt_model.face_names)}
    coverage = dict(t=fr["t"], u_deg=np.rad2deg(fr["u"]) % 360, inst_visible=fr["inst_visible"],
                    pct=fr["pct"], H_norm=fr["H_norm"], face_pct=face_pct, info=guid.info)

    burns = ctrl.burn_log
    st = np.array([b["status"] for b in burns])
    dv_cmd = np.array([np.linalg.norm(b["dv_cmd_rtn"]) for b in burns])
    dv_exe = np.array([np.linalg.norm(b.get("dv_exe_rtn", np.zeros(3))) for b in burns])
    reached = np.isin(st, ["fired", "failed", "partial"])
    rng3d, rn = np.linalg.norm(rel, axis=1), np.hypot(rel[:, 0], rel[:, 2])
    post = t >= window_orbits * period
    R0, Rf = guid.replans[0], guid.replans[-1]
    pct_final = float(fr["pct"][-1])
    i_full = np.argmax(fr["pct"] >= pct_final - 1e-12)
    any_vis = fr["inst_visible"] > 0

    summary = dict(
        seed=seed, mission_orbits=mission_orbits, replan_orbits=replan_orbits,
        horizon_orbits=horizon_orbits, lam=lam, dv_budget=dv_budget,
        switch_threshold=switch_threshold, window_orbits=window_orbits,
        failure_prob=failure_prob, roe0_sigma_m=float(np.max(roe0_sigma_m)),
        nav_sigma_m=float(np.max(nav_sigma_m)), gsd_max=gsd_max, r_max=r_max,
        a=a, inc_deg=inc_deg, ltan=ltan, sun_decl_deg=sun_decl_deg,
        # selection
        n_replans=len(guid.replans),
        n_target_changes=int(sum(r["switched"] for r in guid.replans[1:])),
        **{f"first_{k}": float(v) for k, v in R0["shape"].items()},
        **{f"final_{k}": float(v) for k, v in Rf["shape"].items()},
        first_kind=R0["kind"], first_pred_dv=R0.get("dv_pred", np.nan),
        first_pred_pct=R0.get("pct_pred", np.nan), first_pred_H=R0.get("H_pred", np.nan),
        # fuel
        dv_executed=float(dv_exe.sum()), dv_commanded=float(dv_cmd[reached].sum()),
        dv_lost_to_failures=float(dv_cmd[np.isin(st, ["failed", "partial"])].sum()
                                  - dv_exe[st == "partial"].sum()),
        n_burns_commanded=int(reached.sum()), n_burns_fired=int((st == "fired").sum()),
        n_burns_failed=int((st == "failed").sum()), n_burns_partial=int((st == "partial").sum()),
        n_burns_dropped=int((st == "dropped").sum()), n_windows=len(W),
        n_forced_replans=int(sum(w["forced"] for w in W)),
        # tracking
        arrival_err_rms_m=float(np.sqrt(np.mean(arr**2))) if arr.size else np.nan,
        arrival_err_max_m=float(arr.max()) if arr.size else np.nan,
        roe_err_final_m=float(np.linalg.norm(_wrap_err(_roe(rt[-1], vt[-1], rc[-1], vc[-1])
                                                       - guid.roe_des) * a)),
        # coverage
        cov_pct=pct_final, cov_H_norm=float(fr["H_norm"][-1]),
        **{f"cov_face_{n}": v for n, v in face_pct.items()},
        t_first_image_orb=float(fr["t"][any_vis][0] / period) if any_vis.any() else np.nan,
        t_full_coverage_orb=float(fr["t"][i_full] / period) if pct_final > 0 else np.nan,
        frac_frames_any_visible=float(any_vis.mean()),
        mean_inst_visible=float(fr["inst_visible"].mean()),
        # safety
        min_range_m=float(rng3d.min()), min_rn_sep_m=float(rn.min()),
        min_range_post_m=float(rng3d[post].min()), min_rn_sep_post_m=float(rn[post].min()),
    )

    out = dict(summary=summary, replans=guid.replans, windows=W, burns=burns, coverage=coverage,
               roe0_true=roe0_true, period=period)
    if keep_trajectory:
        roe = np.array([_roe(rt[k], vt[k], rc[k], vc[k]) for k in range(len(t))])
        ts = np.array([w["t_start"] for w in W])
        des = np.array([w["roe_des"] for w in W])
        roe_des_t = des[np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(W) - 1)]
        out.update(t=t, rel_rtn=rel, roe=roe, roe_des_t=roe_des_t,
                   roe_err_m=_wrap_err(roe - roe_des_t) * a, r_target_N=rt, r_chaser_N=rc)
    else:
        for b in burns:
            b.pop("chaser_r_N", None)
        out["coverage"] = dict(face_pct=face_pct)
    return out


# =====================================================================================
# Monte Carlo
# =====================================================================================
_WORKER_PD = None


def _init_worker(pd):
    global _WORKER_PD
    _WORKER_PD = pd


def _mc_worker(args):
    seed, kw = args
    return run_mission(seed=seed, failure_prob=0.25, window_orbits=6, progress=True, mission_orbits=25, planning=_WORKER_PD, **kw)


def monte_carlo(n_runs, base_seed=0, n_workers=1, keep_full=False, planning=None, keep_all=None,
                **kwargs):
    """
    run_mission(seed=base_seed + k, **kwargs) for k in range(n_runs).
    Planning data is built once and sent once per worker. Use processes, not threads
    (Basilisk + numpy's global RNG for failures); call under `if __name__ == "__main__":`.
    keep_all (= keep_full) keeps every full run (trajectories, burns, coverage), which
    mc_analysis.analyze_mc needs. Returns dict(summaries=[...], runs=[...] if keep_all).
    """
    if keep_all is not None:                  # alias
        keep_full = keep_all
    pd = planning or prepare_planning(**{k: kwargs[k] for k in PLAN_KEYS if k in kwargs})
    kw = dict(kwargs, keep_trajectory=keep_full)
    jobs = [(base_seed + k, kw) for k in range(n_runs)]
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_workers, initializer=_init_worker, initargs=(pd,)) as ex:
            runs = list(ex.map(_mc_worker, jobs))
    else:
        _init_worker(pd)
        runs = [_mc_worker(j) for j in jobs]
    out = dict(summaries=[r["summary"] for r in runs])
    if keep_full:
        out["runs"] = runs
    return out


# =====================================================================================
# Quick-look plot
# =====================================================================================
def plot_run(res, path=None):
    import matplotlib.pyplot as plt
    P = res["period"]
    t_orb, km = res["t"] / P, res["rel_rtn"] / 1e3
    colors = {"fired": "g", "failed": "r", "partial": "orange", "dropped": "0.5"}
    switches = [r["t"] / P for r in res["replans"][1:] if r["switched"]]
    replans = [r["t"] / P for r in res["replans"]]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))

    for (j, xi, yi, xl, yl) in [(0, 1, 0, "Along-track T (km)", "Radial R (km)"),
                                (1, 2, 0, "Cross-track N (km)", "Radial R (km)")]:
        ax[0, j].plot(km[:, xi], km[:, yi], lw=0.5)
        for s, c in colors.items():
            b = [x for x in res["burns"] if x["status"] == s and "chaser_rtn" in x]
            if b:
                pos = np.array([x["chaser_rtn"] for x in b]) / 1e3
                ax[0, j].scatter(pos[:, xi], pos[:, yi], c=c, s=22, zorder=3, label=f"burn {s}")
        ax[0, j].plot(0, 0, "k*", ms=12)
        ax[0, j].set(xlabel=xl, ylabel=yl); ax[0, j].axis("equal"); ax[0, j].grid(True)
    ax[0, 1].legend(fontsize=8)

    names = ["a δa", "a δλ", "a δe_x", "a δe_y", "a δi_x", "a δi_y"]
    for k in range(6):
        ax[0, 2].plot(t_orb, res["roe_des_t"][:, k] * res["summary"]["a"] / 1e3, lw=1.2, label=names[k])
    ax[0, 2].set(xlabel="Orbits", ylabel="km", title="Selected (desired) ROE")
    ax[0, 2].legend(fontsize=8, ncol=2); ax[0, 2].grid(True)

    for s, c in colors.items():
        b = [x for x in res["burns"] if x["status"] == s and "t_exec" in x]
        if b:
            ax[1, 0].stem([x["t_exec"] / P for x in b],
                          [np.linalg.norm(x["dv_cmd_rtn"]) * 1e3 for x in b],
                          linefmt=c, markerfmt="o", basefmt=" ", label=s)
    ax[1, 0].set_yscale("symlog", linthresh=10)
    ax[1, 0].set(xlabel="Orbits", ylabel="|Δv| commanded (mm/s)", title="Burns")
    ax[1, 0].legend(fontsize=8); ax[1, 0].grid(True)

    cv = res["coverage"]
    ax[1, 1].plot(cv["t"] / P, cv["pct"] * 100, label="cumulative seen")
    ax[1, 1].plot(cv["t"] / P, cv["inst_visible"] * 100, lw=0.6, label="visible now")
    ax[1, 1].plot(cv["t"] / P, cv["H_norm"] * 100, label="H/H0")
    ax[1, 1].set(xlabel="Orbits", ylabel="%", title="Coverage")
    ax[1, 1].legend(fontsize=8); ax[1, 1].grid(True)

    ax[1, 2].plot(t_orb, np.linalg.norm(km, axis=1), label="3D range")
    ax[1, 2].plot(t_orb, np.hypot(km[:, 0], km[:, 2]), label="R-N separation")
    ax[1, 2].axhline(1.0, color="k", ls=":", lw=0.8)
    ax[1, 2].set(xlabel="Orbits", ylabel="km", title="Safety"); ax[1, 2].legend(fontsize=8)
    ax[1, 2].grid(True)

    for a_ in (ax[0, 2], ax[1, 0], ax[1, 1], ax[1, 2]):
        for x in replans:
            a_.axvline(x, color="0.8", lw=0.6, zorder=0)
        for x in switches:
            a_.axvline(x, color="m", ls="--", lw=1.0, zorder=1)

    s = res["summary"]
    fig.suptitle(f"replan every {s['replan_orbits']} orb, λ={s['lam']}, p_fail={s['failure_prob']}, "
                 f"window {s['window_orbits']} orb | {s['n_target_changes']} target changes | "
                 f"Δv {s['dv_executed']:.2f} m/s | seen {s['cov_pct']:.0%}, H/H0 {s['cov_H_norm']:.3f}"
                 "   (grey: replans, magenta: target changed)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig

'''
if __name__ == "__main__":
    import time
    t0 = time.time()
    pd = prepare_planning()
    print(f"planning data: {len(pd['cand_roe'])} candidates in {time.time() - t0:.1f} s")
    t0 = time.time()
    res = run_mission(planning=pd, failure_prob=0.1, replan_orbits=4, seed=1)
    print(f"mission: {time.time() - t0:.1f} s")
    for r in res["replans"]:
        sh = r["shape"]
        print(f"  t={r['elapsed_orbits']:5.2f} orb  {r['kind']:9s} A={sh['A']:5.0f} B={sh['B']:5.0f} "
              f"phi={sh['phi']:5.1f} theta={sh['theta']:5.1f}  seen so far {r['pct_now']:.0%}  "
              f"dv used {r['dv_used']:.2f}")
    for k, v in res["summary"].items():
        print(f"  {k:26s} {v}")
    plot_run(res, "mission_example.png")
'''
if __name__ == "__main__":
    import time
    import matplotlib.pyplot as plt
    t0 = time.time()
    #res = run_mission(failure_prob=0.1, seed=1)
    res = monte_carlo(1024, n_workers=16, keep_full=True)
    print(f"run time {time.time() - t0:.1f} s (includes planner)")
    #idx = 0
    #for i in res["runs"]:
    #    plot_run(i, f"mc_results/mission_example_{idx}.png")
    #    plt.close('all')
    #    idx += 1
    out = analyze_mc(res, keep_out_m=1000, out_dir="mc_plots")
    plt.close('all')
    print("probs")
    print(out["probs"])
    print("stats")
    print(out["stats"])
    print("per run")
    print(out["per_run"])
