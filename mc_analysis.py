"""
Analysis of mission.monte_carlo(..., keep_all=True) output.

    from mc_analysis import analyze_mc, compare_mc
    out = analyze_mc(mc, keep_out_m=1000, out_dir="mc_plots")
    out["probs"]     event probabilities with 95% Wilson intervals (keep-out, failures, ...)
    out["stats"]     mean / std / percentiles of every numeric outcome
    out["per_run"]   one row per run: mission summary + metrics derived here
    out["figs"]      dict of matplotlib figures (also saved to out_dir if given)

    compare_mc({"p=0.05": mc_a, "p=0.10": mc_b, ...})   # sweeps; summaries only

Two different "within keep-out" notions are reported throughout:
    3D range < keep_out        the chaser actually came that close
    R-N separation < keep_out  passive safety lost (an along-track error would bring it in)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STATUS_COLORS = {"fired": "tab:green", "failed": "tab:red", "partial": "tab:orange",
                 "dropped": "0.55", "not_reached": "0.8"}
C_OK, C_BAD = "tab:blue", "tab:red"


# =====================================================================================
# small helpers
# =====================================================================================
def _wilson(k, n, z=1.96):
    """Proportion k/n with a Wilson score interval (sane for k = 0 or k = n)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def _ecdf(ax, x, **kw):
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x)]
    if len(x):
        ax.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", **kw)


def _hist(ax, x, color=C_OK, bins="auto", **kw):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
        return
    if np.ptp(x) == 0:                                # all runs identical
        bins = np.array([x[0] - 0.5, x[0] + 0.5]) if x[0] == 0 else x[0] * np.array([0.95, 1.05])
    ax.hist(x, bins=bins, color=color, alpha=0.75, edgecolor="white", **kw)


def _envelope(ax, t, Y, pct, color, label):
    lo, med, hi = np.nanpercentile(Y, [pct[0], 50, pct[1]], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.25, lw=0, label=f"{label} {pct[0]}–{pct[1]}th pct")
    ax.plot(t, med, color=color, lw=1.4, label=f"{label} median")


def _n_events(mask):
    """Number of separate intervals where mask is True."""
    m = np.asarray(mask, int)
    return int(m[0] + np.sum(np.diff(m) == 1)) if len(m) else 0


def _first_time(t, mask):
    return float(t[np.argmax(mask)]) if np.any(mask) else np.nan


def _vline(ax, x, label=None, color="k", ls="--"):
    ax.axvline(x, color=color, ls=ls, lw=1, label=label)


# =====================================================================================
# per-run metrics and common time series
# =====================================================================================
def _derive(runs, keep_out_m, levels):
    P = runs[0]["period"]
    t_grid = runs[0]["t"]
    t_cov = runs[0]["coverage"]["t"]
    window_orbits = runs[0]["summary"]["window_orbits"]
    pct_ceiling = max(float(r["coverage"]["pct"][-1]) for r in runs)

    rows = []
    S = {k: [] for k in ("range", "rn", "pct", "H", "dv_cum", "err")}
    for r in runs:
        t, rel = r["t"], r["rel_rtn"]
        rng = np.linalg.norm(rel, axis=1)
        rn = np.hypot(rel[:, 0], rel[:, 2])
        post = t >= window_orbits * P
        cv = r["coverage"]
        pct = np.interp(t_cov, cv["t"], cv["pct"])
        H = np.interp(t_cov, cv["t"], cv["H_norm"])

        ex = sorted((b["t_exec"], float(np.linalg.norm(b["dv_exe_rtn"])))
                    for b in r["burns"] if "t_exec" in b)
        tb = np.array([e[0] for e in ex])
        dv_cum = np.r_[0.0, np.cumsum([e[1] for e in ex])][np.searchsorted(tb, t_grid, side="right")]

        w0_bad = [b for b in r["burns"] if b["window"] == 0 and b["status"] in ("failed", "partial")]
        dv_fail_w0 = sum(float(np.linalg.norm(b["dv_cmd_rtn"]) - np.linalg.norm(b["dv_exe_rtn"]))
                         for b in w0_bad)

        row = dict(
            seed=r["summary"]["seed"],
            frac_time_range_lt_keepout=float(np.mean(rng < keep_out_m)),
            frac_time_rn_lt_keepout=float(np.mean(rn < keep_out_m)),
            frac_time_rn_lt_keepout_post=float(np.mean(rn[post] < keep_out_m)),
            n_keepout_entries=_n_events(rng < keep_out_m),
            n_rn_violation_events=_n_events(rn < keep_out_m),
            n_rn_violation_events_post=_n_events(rn[post] < keep_out_m),
            t_first_keepout_orb=_first_time(t, rng < keep_out_m) / P,
            t_first_rn_violation_orb=_first_time(t, rn < keep_out_m) / P,
            n_failed_transfer_window=len(w0_bad),
            dv_failed_transfer_window=dv_fail_w0,
            reached_ceiling=bool(pct[-1] >= pct_ceiling - 1e-9),
            t_to_ceiling_orb=_first_time(t_cov, pct >= pct_ceiling - 1e-9) / P,
            **{f"t_to_{int(round(100 * l))}pct_of_ceiling_orb":
               _first_time(t_cov, pct >= l * pct_ceiling - 1e-9) / P for l in levels},
        )
        rows.append(row)
        S["range"].append(np.interp(t_grid, t, rng))
        S["rn"].append(np.interp(t_grid, t, rn))
        S["pct"].append(pct)
        S["H"].append(H)
        S["dv_cum"].append(dv_cum)
        S["err"].append(np.interp(t_grid, t, np.linalg.norm(r["roe_err_m"], axis=1)))
    S = {k: np.array(v) for k, v in S.items()}
    S.update(t_orb=t_grid / P, t_cov_orb=t_cov / P, pct_ceiling=pct_ceiling, period=P,
             window_orbits=window_orbits)
    return pd.DataFrame(rows), S


def _probabilities(df, keep_out_m):
    n = len(df)
    pred = df["first_pred_dv"].to_numpy(float)
    events = {
        f"min 3D range < {keep_out_m:.0f} m": df["min_range_m"] < keep_out_m,
        f"min 3D range < {keep_out_m:.0f} m after transfer": df["min_range_post_m"] < keep_out_m,
        f"R-N separation < {keep_out_m:.0f} m": df["min_rn_sep_m"] < keep_out_m,
        f"R-N separation < {keep_out_m:.0f} m after transfer": df["min_rn_sep_post_m"] < keep_out_m,
        "any burn failed": df["n_burns_failed"] + df["n_burns_partial"] > 0,
        "burn failed in transfer window": df["n_failed_transfer_window"] > 0,
        "target changed after first selection": df["n_target_changes"] > 0,
        "reached coverage ceiling": df["reached_ceiling"],
        "Δv > 1.25 × initial prediction": df["dv_executed"] > 1.25 * pred,
    }
    rows = []
    for name, m in events.items():
        k = int(np.sum(m))
        p, lo, hi = _wilson(k, n)
        rows.append(dict(event=name, count=k, n=n, p=p, ci95_lo=lo, ci95_hi=hi))
    return pd.DataFrame(rows).set_index("event")


def _stats(df):
    num = df.select_dtypes(include=[np.number, bool]).astype(float)
    num = num.drop(columns=[c for c in ("seed",) if c in num])
    q = num.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
    q.columns = ["p5", "p25", "p50", "p75", "p95"]
    out = pd.concat([num.mean().rename("mean"), num.std().rename("std"),
                     num.min().rename("min"), q, num.max().rename("max"),
                     num.isna().sum().rename("n_nan")], axis=1)
    return out


# =====================================================================================
# figures
# =====================================================================================
def _fig_safety(df, S, ko, pct):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    t = S["t_orb"]
    a = ax[0, 0]
    _ecdf(a, df["min_range_m"], label="whole mission", color=C_OK)
    _ecdf(a, df["min_range_post_m"], label="after transfer window", color="tab:purple")
    _vline(a, ko, f"keep-out {ko:.0f} m", C_BAD)
    a.set(xlabel="Minimum 3D range (m)", ylabel="Fraction of runs", title="Closest approach")
    a.legend(fontsize=8); a.grid(True)

    a = ax[0, 1]
    _ecdf(a, df["min_rn_sep_m"], label="whole mission", color=C_OK)
    _ecdf(a, df["min_rn_sep_post_m"], label="after transfer window", color="tab:purple")
    _vline(a, ko, f"{ko:.0f} m", C_BAD)
    a.set(xlabel="Minimum R-N separation (m)", ylabel="Fraction of runs", title="Passive safety margin")
    a.legend(fontsize=8); a.grid(True)

    a = ax[0, 2]
    labels = ["3D range", "3D range\n(post)", "R-N sep.", "R-N sep.\n(post)"]
    ks = [(df["min_range_m"] < ko).sum(), (df["min_range_post_m"] < ko).sum(),
          (df["min_rn_sep_m"] < ko).sum(), (df["min_rn_sep_post_m"] < ko).sum()]
    n = len(df)
    ps = [_wilson(k, n) for k in ks]
    bars = a.bar(labels, [p[0] for p in ps], color=[C_BAD, C_BAD, "tab:orange", "tab:orange"],
                 yerr=np.array([[p[0] - p[1] for p in ps], [p[2] - p[0] for p in ps]]), capsize=5)
    for b_, k in zip(bars, ks):
        a.text(b_.get_x() + b_.get_width() / 2, 0.02, f"{k}/{n}", ha="center", fontsize=9)
    a.set(ylabel=f"P(< {ko:.0f} m)", ylim=(0, 1), title="Keep-out violations (95% Wilson CI)")
    a.grid(True, axis="y")

    a = ax[1, 0]
    _envelope(a, t, S["range"] / 1e3, pct, C_OK, "3D range")
    a.plot(t, S["range"].min(0) / 1e3, color="k", lw=0.7, label="minimum over runs")
    a.axhline(ko / 1e3, color=C_BAD, ls="--", lw=1)
    a.set(xlabel="Orbits", ylabel="km", title="3D range across runs"); a.legend(fontsize=8); a.grid(True)

    a = ax[1, 1]
    _envelope(a, t, S["rn"] / 1e3, pct, "tab:orange", "R-N sep.")
    a.plot(t, S["rn"].min(0) / 1e3, color="k", lw=0.7, label="minimum over runs")
    a.axhline(ko / 1e3, color=C_BAD, ls="--", lw=1)
    a.set(xlabel="Orbits", ylabel="km", title="R-N separation across runs"); a.legend(fontsize=8, loc="upper left")
    a.grid(True)
    a2 = a.twinx()
    a2.plot(t, (S["rn"] < ko).mean(0), color=C_BAD, lw=0.8, alpha=0.7)
    a2.set_ylim(0, 1)
    a2.set_ylabel(f"fraction of runs with R-N sep. < {ko:.0f} m", color=C_BAD)

    a = ax[1, 2]
    _hist(a, df["frac_time_rn_lt_keepout"] * 100, color="tab:orange", label="R-N sep.")
    _hist(a, df["frac_time_range_lt_keepout"] * 100, color=C_BAD, label="3D range")
    a.set(xlabel=f"% of mission inside {ko:.0f} m", ylabel="Runs", title="Time spent inside keep-out")
    a.legend(fontsize=8); a.grid(True)
    fig.suptitle("Safety"); fig.tight_layout()
    return fig


def _fig_dv(df, S, runs, pct):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    _hist(a, df["dv_executed"])
    pred = df["first_pred_dv"].median()
    if np.isfinite(pred):
        _vline(a, pred, f"initial prediction {pred:.2f}")
    _vline(a, df["dv_executed"].median(), f"median {df['dv_executed'].median():.2f}", C_BAD, ":")
    a.set(xlabel="Δv executed (m/s)", ylabel="Runs", title="Total Δv"); a.legend(fontsize=8); a.grid(True)

    a = ax[0, 1]
    nf = df["n_burns_failed"] + df["n_burns_partial"]
    a.scatter(nf + np.random.default_rng(0).uniform(-0.15, 0.15, len(df)), df["dv_executed"],
              c=df["n_failed_transfer_window"] > 0, cmap="coolwarm", s=25)
    a.set(xlabel="Failed burns (jittered)", ylabel="Δv executed (m/s)",
          title="Δv vs failures (red: failure in transfer window)"); a.grid(True)

    a = ax[0, 2]
    a.scatter(df["dv_failed_transfer_window"], df["dv_executed"], s=25, color=C_OK)
    a.set(xlabel="Δv lost in transfer window (m/s)", ylabel="Δv executed (m/s)",
          title="Cost of a failed transfer burn"); a.grid(True)

    a = ax[1, 0]
    _envelope(a, S["t_orb"], S["dv_cum"], pct, C_OK, "cumulative Δv")
    a.plot(S["t_orb"], S["dv_cum"].max(0), color="k", lw=0.7, label="max over runs")
    a.set(xlabel="Orbits", ylabel="m/s", title="Cumulative Δv"); a.legend(fontsize=8); a.grid(True)

    a = ax[1, 1]
    for st, c in STATUS_COLORS.items():
        tt = [b["t_exec"] / S["period"] for r in runs for b in r["burns"] if b["status"] == st and "t_exec" in b]
        mm = [np.linalg.norm(b["dv_cmd_rtn"]) * 1e3 for r in runs for b in r["burns"]
              if b["status"] == st and "t_exec" in b]
        if tt:
            a.scatter(tt, mm, s=8, color=c, alpha=0.6, label=f"{st} ({len(tt)})")
    a.set_yscale("log")
    a.set(xlabel="Orbits", ylabel="|Δv| commanded (mm/s)", title="Every burn, all runs")
    a.legend(fontsize=8); a.grid(True)

    a = ax[1, 2]
    _hist(a, df["dv_lost_to_failures"], color=C_BAD)
    a.set(xlabel="Commanded Δv that did not fire (m/s)", ylabel="Runs", title="Δv lost to failures")
    a.grid(True)
    fig.suptitle("Δv"); fig.tight_layout()
    return fig


def _fig_coverage(df, S, levels, pct):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    tc = S["t_cov_orb"]
    a = ax[0, 0]
    _envelope(a, tc, S["pct"] * 100, pct, C_OK, "seen")
    a.axhline(S["pct_ceiling"] * 100, color="k", ls=":", lw=1, label=f"ceiling {S['pct_ceiling']:.1%}")
    a.set(xlabel="Orbits", ylabel="% of POIs seen", title="Cumulative coverage")
    a.legend(fontsize=8); a.grid(True)

    a = ax[0, 1]
    _envelope(a, tc, S["H"], pct, "tab:green", "H/H0")
    a.set(xlabel="Orbits", ylabel="H/H0", title="Remaining uncertainty"); a.legend(fontsize=8)
    a.grid(True)

    a = ax[0, 2]
    cols = [f"t_to_{int(round(100 * l))}pct_of_ceiling_orb" for l in levels] + ["t_to_ceiling_orb"]
    names = [f"{int(round(100 * l))}% of ceiling" for l in levels] + ["ceiling"]
    for c, nme in zip(cols, names):
        never = int(df[c].isna().sum())
        _ecdf(a, df[c], label=nme + (f" (never: {never})" if never else ""))
    a.set(xlabel="Orbits", ylabel="Fraction of runs", title="Time to coverage level")
    a.legend(fontsize=8); a.grid(True)

    a = ax[1, 0]
    _hist(a, df["cov_pct"] * 100)
    a.set(xlabel="Final % seen", ylabel="Runs", title="Final coverage"); a.grid(True)

    a = ax[1, 1]
    _hist(a, df["cov_H_norm"], color="tab:green")
    a.set(xlabel="Final H/H0", ylabel="Runs", title="Final remaining uncertainty"); a.grid(True)

    a = ax[1, 2]
    sc = a.scatter(df["dv_executed"], df["t_to_ceiling_orb"], c=df["cov_H_norm"], cmap="viridis", s=30)
    fig.colorbar(sc, ax=a, label="final H/H0")
    a.set(xlabel="Δv executed (m/s)", ylabel="Orbits to ceiling", title="Fuel vs time to coverage")
    a.grid(True)
    fig.suptitle("Coverage"); fig.tight_layout()
    return fig


def _fig_control(df, S, runs, pct):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    a = ax[0, 0]
    nf = (df["n_burns_failed"] + df["n_burns_partial"]).astype(int)
    vc = nf.value_counts().sort_index()
    a.bar(vc.index, vc.values, color=C_BAD, alpha=0.8)
    a.set(xlabel="Failed burns per run", ylabel="Runs", title="Failures per run"); a.grid(True, axis="y")

    a = ax[0, 1]
    bins = np.linspace(0, 360, 37)
    for st in ("fired", "failed"):
        u = [b["u_exec_deg"] for r in runs for b in r["burns"] if b["status"] == st and "u_exec_deg" in b]
        if u:
            a.hist(u, bins=bins, color=STATUS_COLORS[st], alpha=0.6, label=f"{st} ({len(u)})")
    a.set(xlabel="Target argument of latitude at burn (deg)", ylabel="Burns",
          title="Burn locations along the orbit"); a.legend(fontsize=8); a.grid(True)

    a = ax[0, 2]
    arr = [np.linalg.norm(w["arrival_err_m"]) for r in runs for w in r["windows"]
           if w["arrival_err_m"] is not None]
    _ecdf(a, arr, color=C_OK)
    a.set_xscale("log")
    a.set(xlabel="‖ROE error‖ at window end (m)", ylabel="Fraction of windows",
          title=f"Arrival accuracy ({len(arr)} completed windows)"); a.grid(True, which="both")

    a = ax[1, 0]
    _envelope(a, S["t_orb"], S["err"], pct, C_OK, "‖ROE − ROE_des‖")
    a.set_yscale("log")
    a.set(xlabel="Orbits", ylabel="m", title="Tracking error across runs"); a.legend(fontsize=8)
    a.grid(True, which="both")

    a = ax[1, 1]
    vc = df["n_target_changes"].astype(int).value_counts().sort_index()
    a.bar(vc.index, vc.values, color="tab:purple", alpha=0.8)
    a.set(xlabel="Target changes after first selection", ylabel="Runs", title="In-loop re-selection")
    a.grid(True, axis="y")

    a = ax[1, 2]
    a.scatter(df["first_A"] / 1e3, df["first_phi"], s=60, marker="o", facecolors="none",
              edgecolors="k", label="first selection")
    a.scatter(df["final_A"] / 1e3, df["final_phi"], s=20, color="tab:purple", label="final target")
    shapes = df.groupby(["final_A", "final_B", "final_phi", "final_theta"]).size()
    txt = "\n".join(f"A={k[0]/1e3:.1f} B={k[1]/1e3:.1f} φ={k[2]:.0f} θ={k[3]:.0f}: {v} runs"
                    for k, v in shapes.sort_values(ascending=False).head(6).items())
    a.text(0.02, 0.02, txt, transform=a.transAxes, fontsize=8, va="bottom", family="monospace")
    a.set(xlabel="A (km)", ylabel="φ (deg)", title="Selected orbits"); a.legend(fontsize=8)
    a.grid(True)
    fig.suptitle("Control & selection"); fig.tight_layout()
    return fig


def _fig_trajectories(df, runs, ko, max_runs, stride):
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    bad = (df["min_rn_sep_post_m"] < ko).to_numpy()
    order = np.r_[np.flatnonzero(~bad), np.flatnonzero(bad)][-max_runs:]   # draw violators last
    for k in order:
        rel = runs[k]["rel_rtn"][::stride] / 1e3
        c, lw, al = (C_BAD, 0.6, 0.6) if bad[k] else (C_OK, 0.3, 0.25)
        ax[0].plot(rel[:, 1], rel[:, 0], color=c, lw=lw, alpha=al)
        ax[1].plot(rel[:, 2], rel[:, 0], color=c, lw=lw, alpha=al)
    th = np.linspace(0, 2 * np.pi, 200)
    for a, (xl, yl) in zip(ax, [("Along-track T (km)", "Radial R (km)"),
                                ("Cross-track N (km)", "Radial R (km)")]):
        a.plot(ko / 1e3 * np.cos(th), ko / 1e3 * np.sin(th), "k--", lw=1)
        a.plot(0, 0, "k*", ms=12)
        a.set(xlabel=xl, ylabel=yl); a.axis("equal"); a.grid(True)
    ax[0].plot([], [], color=C_BAD, label=f"R-N sep. < {ko:.0f} m after transfer ({bad.sum()})")
    ax[0].plot([], [], color=C_OK, label=f"others ({(~bad).sum()})")
    ax[0].legend(fontsize=9)
    fig.suptitle(f"Relative trajectories ({len(order)} of {len(runs)} runs)"); fig.tight_layout()
    return fig


def _fig_correlations(df):
    cols = ["n_burns_failed", "n_failed_transfer_window", "dv_failed_transfer_window",
            "n_target_changes", "dv_executed", "dv_lost_to_failures", "arrival_err_max_m",
            "min_range_m", "min_rn_sep_m", "min_rn_sep_post_m", "frac_time_rn_lt_keepout",
            "t_to_ceiling_orb", "cov_pct", "cov_H_norm", "mean_inst_visible"]
    d = df[[c for c in cols if c in df]].astype(float)
    d = d.loc[:, d.std() > 0]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    if d.shape[1] < 2:
        ax.text(0.5, 0.5, "too few varying outcomes to correlate", ha="center")
        return fig
    C = d.corr(method="spearman")
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)), C.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(C)), C.columns, fontsize=8)
    for i in range(len(C)):
        for j in range(len(C)):
            if np.isfinite(C.iat[i, j]):
                ax.text(j, i, f"{C.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="w" if abs(C.iat[i, j]) > 0.6 else "k")
    fig.colorbar(im, ax=ax, label="Spearman rank correlation")
    ax.set_title("What drives what (constant outcomes omitted)")
    fig.tight_layout()
    return fig


def _fig_convergence(df, ko):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    n = np.arange(1, len(df) + 1)
    for a, col, lab in [(ax[0], "dv_executed", "Δv executed (m/s)"),
                        (ax[1], "cov_H_norm", "final H/H0")]:
        x = df[col].to_numpy(float)
        m = np.cumsum(x) / n
        s = np.array([x[:k].std(ddof=1) if k > 1 else np.nan for k in n])
        a.plot(n, m, color=C_OK)
        a.fill_between(n, m - 1.96 * s / np.sqrt(n), m + 1.96 * s / np.sqrt(n), color=C_OK, alpha=0.25)
        a.set(xlabel="Runs", ylabel=lab, title=f"Running mean of {lab} (95% CI)"); a.grid(True)
    a = ax[2]
    for col, c, lab in [("min_rn_sep_post_m", "tab:orange", "R-N sep. (post)"),
                        ("min_range_m", C_BAD, "3D range")]:
        k = np.cumsum(df[col].to_numpy(float) < ko)
        w = np.array([_wilson(kk, nn) for kk, nn in zip(k, n)])
        a.plot(n, w[:, 0], color=c, label=lab)
        a.fill_between(n, w[:, 1], w[:, 2], color=c, alpha=0.2)
    a.set(xlabel="Runs", ylabel=f"P(< {ko:.0f} m)", ylim=(0, 1),
          title="Running violation probability (95% Wilson CI)"); a.legend(fontsize=8); a.grid(True)
    fig.suptitle("Monte Carlo convergence"); fig.tight_layout()
    return fig


# =====================================================================================
# main entry points
# =====================================================================================
def analyze_mc(mc, keep_out_m=1000.0, coverage_levels=(0.5, 0.9), band=(5, 95),
               out_dir=None, max_traj=60, traj_stride=3, worst_cases=True, dpi=130,
               verbose=True):
    """
    mc              output of mission.monte_carlo(..., keep_all=True)
    keep_out_m      safety radius used for every keep-out / passive-safety statistic
    coverage_levels fractions of the achieved ceiling for the time-to-coverage ECDFs
                    (the ceiling is the best final coverage over all runs: 83.3% here)
    band            percentile band for the across-run time-history envelopes
    out_dir         if given, every figure is saved there as PNG, tables as CSV
    worst_cases     also plot mission.plot_run for the lowest-R-N-separation and
                    highest-Δv runs
    """
    runs = mc.get("runs")
    if not runs:
        raise ValueError("analyze_mc needs the full runs: call monte_carlo(..., keep_all=True).")
    if "t" not in runs[0]:
        raise ValueError("runs have no trajectories (keep_trajectory=False).")

    derived, S = _derive(runs, keep_out_m, coverage_levels)
    df = pd.concat([pd.DataFrame(mc["summaries"]).reset_index(drop=True),
                    derived.drop(columns="seed")], axis=1)
    probs = _probabilities(df, keep_out_m)
    stats = _stats(df)

    figs = dict(
        safety=_fig_safety(df, S, keep_out_m, band),
        dv=_fig_dv(df, S, runs, band),
        coverage=_fig_coverage(df, S, coverage_levels, band),
        control=_fig_control(df, S, runs, band),
        trajectories=_fig_trajectories(df, runs, keep_out_m, max_traj, traj_stride),
        correlations=_fig_correlations(df),
        convergence=_fig_convergence(df, keep_out_m),
    )
    if worst_cases:
        from mission import plot_run
        k_rn = int(df["min_rn_sep_m"].idxmin())
        k_dv = int(df["dv_executed"].idxmax())
        figs["worst_rn_separation"] = plot_run(runs[k_rn])
        figs["worst_rn_separation"].text(0.5, 0.005, f"WORST R-N SEPARATION: seed {df.seed[k_rn]}",
                                         ha="center", color=C_BAD, fontsize=11)
        if k_dv != k_rn:
            figs["worst_dv"] = plot_run(runs[k_dv])
            figs["worst_dv"].text(0.5, 0.005, f"HIGHEST Δv: seed {df.seed[k_dv]}", ha="center",
                                  color=C_BAD, fontsize=11)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, f in figs.items():
            f.savefig(out / f"{name}.png", dpi=dpi)
            plt.close(f)
        df.to_csv(out / "per_run.csv", index=False)
        stats.to_csv(out / "stats.csv")
        probs.to_csv(out / "probabilities.csv")

    if verbose:
        s0 = df.iloc[0]
        print(f"{len(df)} runs | p_fail={s0.failure_prob} window={s0.window_orbits} orb "
              f"replan={s0.replan_orbits} orb lam={s0.lam} | keep-out {keep_out_m:.0f} m")
        for ev, r in probs.iterrows():
            print(f"  P({ev}) = {r.p:.2f}  [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]  "
                  f"({int(r['count'])}/{int(r.n)})")
        for c in ("dv_executed", "min_range_m", "min_rn_sep_post_m", "t_to_ceiling_orb", "cov_H_norm"):
            r = stats.loc[c]
            print(f"  {c:20s} median {r.p50:9.3f}   5–95%: {r.p5:9.3f} – {r.p95:9.3f}")
    return dict(per_run=df, stats=stats, probs=probs, series=S, figs=figs)


def compare_mc(mcs, keep_out_m=1000.0, out_path=None, dpi=130):
    """
    Side-by-side comparison of several Monte Carlo sets, e.g. a failure_prob or
    replan_orbits sweep: mcs = {"p=0.05": mc1, "p=0.10": mc2}. Uses summaries only, so
    keep_all is not required. Returns (figure, table of medians and violation rates).
    """
    labels = list(mcs)
    dfs = [pd.DataFrame(mcs[k]["summaries"]) for k in labels]
    metrics = [("dv_executed", "Δv executed (m/s)"), ("min_range_m", "min 3D range (m)"),
               ("min_rn_sep_post_m", "min R-N sep. after transfer (m)"),
               ("t_full_coverage_orb", "orbits to final coverage"), ("cov_H_norm", "final H/H0"),
               ("arrival_err_max_m", "max arrival error (m)")]
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    ax = ax.ravel()
    for a, (col, lab) in zip(ax, metrics):
        a.boxplot([d[col].dropna().to_numpy() for d in dfs], showmeans=True)
        a.set_xticks(range(1, len(labels) + 1), labels)
        if col.startswith("min_"):
            a.axhline(keep_out_m, color=C_BAD, ls="--", lw=1)
        a.set(title=lab); a.grid(True, axis="y")
    for a, (col, lab) in zip(ax[6:], [("min_range_m", "P(3D range < keep-out)"),
                                      ("min_rn_sep_post_m", "P(R-N sep. < keep-out, post)")]):
        w = np.array([_wilson(int((d[col] < keep_out_m).sum()), len(d)) for d in dfs])
        x = np.arange(len(labels))
        a.errorbar(x, w[:, 0], yerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt="o-", capsize=5,
                   color=C_BAD)
        a.set_xticks(x, labels); a.set(title=lab, ylim=(0, 1)); a.grid(True)
    fig.suptitle(f"Comparison (keep-out {keep_out_m:.0f} m)"); fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=dpi)
    table = pd.DataFrame({k: {**{f"median {c}": d[c].median() for c, _ in metrics},
                              "P(3D < keep-out)": (d["min_range_m"] < keep_out_m).mean(),
                              "P(R-N < keep-out, post)": (d["min_rn_sep_post_m"] < keep_out_m).mean(),
                              "n": len(d)} for k, d in zip(labels, dfs)})
    return fig, table
