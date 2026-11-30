"""
Coverage model for surveillance of a target spacecraft (Phase 1).

Follows Nakka et al. (AIAA 2021), Sec. III.A, Eqs. 31-34, in its simplest form:
  - target = cube with points of interest (POIs) on each face
  - POI s is visible from chaser position p if its face points at the chaser
    (n . (p - s) > 0) and the chaser is within sensor range (|p - s| <= r_max)
  - sensor quality f(p, s) = |p - s|^2
  - information cost H = sum_s phi(s) * (1/w + sum_p 1/f(p, s))^-1

Frames: everything is in the target's RTN (Hill) frame, x = radial, y = along-track,
z = cross-track, in meters. The target is assumed nadir-pointing, so its body frame
coincides with RTN and the POIs are fixed in RTN.

Optional sun model (pass a Sun to observe/score). Adds three conditions that Nakka omits:
  - the POI's face is sunlit:            n . s_sun > 0
  - the target is not in Earth's shadow  (cylindrical shadow)
  - the camera is not looking near the sun: angle between (s - p) and s_sun > sun_excl

Not modelled: J2 drift of the ROE over the scoring horizon, the sun's ~1 deg/day motion
(in a sun-synchronous orbit the RAAN follows it, so beta and u_s stay ~fixed).
"""
import numpy as np

R_E = 6378.137e3
A_T = R_E + 500e3          # target semi-major axis [m], same as leo_nmc.py
I_T = np.deg2rad(97.4)     # target inclination, same as leo_nmc.py


class Sun:
    """
    Sun direction in the target's RTN frame for a circular target orbit.

    beta : sun elevation above the orbit plane [rad] (beta angle)
    u_s  : argument of latitude of the sun's projection onto the orbit plane [rad]

    With the sun fixed inertially, in RTN it rotates once per orbit:
        s_sun(u) = [cos(beta) cos(u - u_s), -cos(beta) sin(u - u_s), sin(beta)]
    so the target is at local noon when u = u_s and at midnight when u = u_s + pi.
    """

    def __init__(self, beta, u_s=0.0, a=A_T):
        self.beta, self.u_s, self.a = beta, u_s, a

    @classmethod
    def from_ltan(cls, ltan_hours=10.5, i=I_T, sun_decl_deg=0.0, a=A_T):
        """
        Sun geometry from the local time of the ascending node.

        u is measured from the ascending node (as in leo_nmc.py, where U_T = 0 at t=0).
        sun_decl_deg sets the season: 0 = equinox, +23.44 = June solstice.
        """
        dec = np.deg2rad(sun_decl_deg)
        raan = np.deg2rad(15.0 * (ltan_hours - 12.0))       # RAAN relative to sun RA
        s = np.array([np.cos(dec), 0.0, np.sin(dec)])       # sun at RA 0
        P = np.array([np.cos(raan), np.sin(raan), 0.0])     # toward ascending node
        W = np.array([np.sin(raan) * np.sin(i), -np.cos(raan) * np.sin(i), np.cos(i)])
        Q = np.cross(W, P)
        beta = np.arcsin(s @ W)
        u_s = np.arctan2(s @ Q, s @ P)
        return cls(beta, u_s, a)

    def direction(self, u):
        """(T, 3) unit sun vector in RTN at target arg. of latitude u."""
        d = np.asarray(u, float) - self.u_s
        cb = np.cos(self.beta)
        return np.column_stack([cb * np.cos(d), -cb * np.sin(d),
                                np.full(d.shape, np.sin(self.beta))])

    def eclipsed(self, u):
        """(T,) True when the target is in Earth's cylindrical shadow."""
        c = np.cos(self.beta) * np.cos(np.asarray(u, float) - self.u_s)  # r_hat . s_sun
        return (c < 0) & (1.0 - c**2 < (R_E / self.a) ** 2)

FACES = {                  # name -> outward normal in RTN
    "+R": np.array([1.0, 0.0, 0.0]),   # zenith
    "-R": np.array([-1.0, 0.0, 0.0]),  # nadir
    "+T": np.array([0.0, 1.0, 0.0]),   # ram
    "-T": np.array([0.0, -1.0, 0.0]),  # wake
    "+N": np.array([0.0, 0.0, 1.0]),
    "-N": np.array([0.0, 0.0, -1.0]),
}


class CubeTarget:
    """
    Cube of side `size` [m] centered on the target, POIs on a regular grid on each face.

    Attributes (N = number of POIs):
      s       (N, 3) POI positions in RTN [m]
      n       (N, 3) outward unit normals
      phi     (N,)   importance weights
      face    (N,)   face index into self.face_names
    """

    def __init__(self, size=2.0, pts_per_side=8, face_weights=None):
        weights = {"-R": 2.0}                 # default: nadir face counts double
        if face_weights is not None:
            weights = face_weights
        self.size = size
        self.face_names = list(FACES)

        g = (np.arange(pts_per_side) + 0.5) / pts_per_side * size - size / 2  # cell centers
        g1, g2 = np.meshgrid(g, g)
        g1, g2 = g1.ravel(), g2.ravel()

        s, n, phi, face = [], [], [], []
        for k, (name, nhat) in enumerate(FACES.items()):
            ax = int(np.argmax(np.abs(nhat)))          # axis the face is normal to
            others = [j for j in range(3) if j != ax]
            pts = np.zeros((g1.size, 3))
            pts[:, ax] = nhat[ax] * size / 2
            pts[:, others[0]], pts[:, others[1]] = g1, g2
            s.append(pts)
            n.append(np.tile(nhat, (g1.size, 1)))
            phi.append(np.full(g1.size, weights.get(name, 1.0)))
            face.append(np.full(g1.size, k))
        self.s, self.n = np.vstack(s), np.vstack(n)
        self.phi, self.face = np.concatenate(phi), np.concatenate(face)


def trajectory(roe, u, a=A_T):
    """
    Chaser position in target RTN [m] from (constant) quasi-nonsingular ROE.

    roe : [da, dlam, dex, dey, dix, diy], dimensionless (same convention as make_roe)
    u   : (T,) target mean argument of latitude [rad], measured from the epoch of roe
    Returns (T, 3) array [x radial, y along-track, z cross-track].
    """
    da, dlam, dex, dey, dix, diy = roe
    u = np.asarray(u, float)
    su, cu = np.sin(u), np.cos(u)
    x = a * (da - dex * cu - dey * su)
    y = a * (dlam - 1.5 * da * u + 2 * dex * su - 2 * dey * cu)
    z = a * (dix * su - diy * cu)
    return np.column_stack([x, y, z])


def observe(p, target, r_max=10e3, sun=None, u=None, sun_excl_deg=30.0, gsd_max=None, ifov=10e-6):
    """
    Visibility mask and per-observation information.

    p   : (T, 3) chaser positions in RTN [m]
    sun : optional Sun; if given, u (T,) target arg. of latitude is required
    gsd_max : optional resolution requirement [m/pixel]. A picture only counts if it is
              sharp enough: GSD = distance * ifov <= gsd_max (ifov in rad per pixel).
              With the default ifov = 10 urad, gsd_max = 0.03 m means within 3 km.
    Returns
      V    (T, N) bool, POI visible at sample k
      info (T, N) 1/f where visible, else 0   [1/m^2]
    """
    d = p[:, None, :] - target.s[None, :, :]          # (T, N, 3) POI -> chaser
    dist2 = np.sum(d * d, axis=2)
    facing = np.sum(d * target.n[None, :, :], axis=2) > 0
    V = facing & (dist2 <= r_max**2)
    if gsd_max is not None:
        V &= dist2 * ifov**2 <= gsd_max**2

    if sun is not None:
        if u is None:
            raise ValueError("observe: u is required when a sun model is given")
        s_hat = sun.direction(u)                                    # (T, 3)
        lit = (target.n @ s_hat.T).T > 0                            # (T, N)
        # look direction chaser -> POI is -d; sun is in view if it is within sun_excl of it
        cos_look_sun = -np.sum(d * s_hat[:, None, :], axis=2) / np.sqrt(np.maximum(dist2, 1e-12))
        no_glare = cos_look_sun < np.cos(np.deg2rad(sun_excl_deg))
        V &= lit & no_glare & ~sun.eclipsed(u)[:, None]

    info = np.where(V, 1.0 / np.maximum(dist2, 1e-12), 0.0)
    return V, info


def score(p, target, r_max=10e3, w=None, prior_info=None, sun=None, u=None, sun_excl_deg=30.0,
          gsd_max=None, ifov=10e-6):
    """
    Score a sampled relative trajectory.

    Each sample is treated as one image, so p should be sampled at a fixed frame
    cadence (e.g. a fixed number of samples per orbit) when comparing trajectories.

    p          : (T, 3) chaser positions in RTN [m]
    w          : prior uncertainty per POI [m^2]. Default r_max^2, so a single
                 image taken at max range halves that POI's remaining uncertainty.
    prior_info : (N,) information already collected (from an earlier score call),
                 so coverage can be accumulated across orbit segments.
    sun, u, sun_excl_deg : optional sun model, see observe().
    gsd_max, ifov : optional resolution requirement, see observe().

    Returns dict with
      H       (T,) Nakka information cost after each sample
      H_norm  (T,) H / H(no observations), 1 -> nothing seen, 0 -> perfect
      pct     (T,) fraction of POIs seen at least once (incl. prior), 0..1
      info    (N,) total information per POI at the end (pass as prior_info)
      seen    (N,) bool, POI seen at least once by the end
      face_pct dict face name -> fraction of that face's POIs seen
    """
    w = r_max**2 if w is None else w
    prior = np.zeros(len(target.phi)) if prior_info is None else np.asarray(prior_info, float)

    V, info = observe(p, target, r_max, sun, u, sun_excl_deg, gsd_max, ifov)
    cum = prior[None, :] + np.cumsum(info, axis=0)            # (T, N)
    H = np.sum(target.phi[None, :] / (1.0 / w + cum), axis=1)
    H0 = np.sum(target.phi) * w
    seen_t = cum > 0
    seen = seen_t[-1]
    face_pct = {name: float(seen[target.face == k].mean())
                for k, name in enumerate(target.face_names)}
    return dict(H=H, H_norm=H / H0, pct=seen_t.mean(axis=1), info=cum[-1],
                seen=seen, face_pct=face_pct, V=V)


def orbit_samples(n_orbits, per_orbit=96, u0=0.0):
    """Argument-of-latitude samples, one per frame (96/orbit ~ one per minute at 500 km)."""
    return u0 + np.arange(int(n_orbits * per_orbit)) * (2 * np.pi / per_orbit)
