"""Analysis of a capture session.

1. Lamp drift: each level's monitor readings, interpolated in time, divide that level's runs.
2. Joint fit: ln(net) = A_level + B_setting (weighted least squares). Settings seen at several levels tie
   the levels together, so ND filters, apertures and distances need not be known for the RELATIVE map.
3. Absolute scale: on the absolute levels (no ND, centre of the field) A_level = kappa + ln(L_band * pi a^2 /
   (a^2 + (d + delta)^2)). kappa is the scale; delta (the entrance pupil's distance behind the datum you
   measured to) is fitted when two or more distances were used.
4. C(g, t) = exp(kappa + B) / t for each setting, plus a separable model ln C = alpha(g) + beta(t) for
   settings in between, and the flight settings evaluated explicitly.
5. Checks: fitted transmission of every level against its geometry (ND OD at 940 nm, vignetting,
   consistency of the absolute levels), blocked-port background, residuals against signal level.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .product import RadCal
from .source import disk_factor


def _f(x, default=np.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _load(folder: Path):
    meta = json.loads((folder / "session.json").read_text())
    levels = {lv["level_id"]: lv for lv in
              (json.loads(x) for x in (folder / "levels.jsonl").read_text().splitlines() if x.strip())}
    with open(folder / "runs.csv", newline="") as f:
        runs = parse_runs(list(csv.DictReader(f)))
    return meta, levels, runs


def parse_runs(raw: list[dict]) -> list[dict]:
    """runs.csv rows (strings) -> numbers; incomplete rows (a write in progress) are skipped."""
    runs = []
    for r in raw:
        try:
            r = dict(r)
            r["level_id"] = int(r["level_id"])
            for k in ("gain_set", "exposure_set_ms", "gain_rb", "exposure_rb_ms", "t_start", "t_end", "net_mean",
                      "net_sem", "peak_pct", "temperature_c"):
                r[k] = _f(r.get(k))
            r["t_mid"] = 0.5 * (r["t_start"] + r["t_end"])
            runs.append(r)
        except (TypeError, ValueError, KeyError):
            continue
    return runs


def _drift(runs, levels):
    """Per level: correction factor for each run from the monitor trace (normalised to its mean)."""
    report = {}
    by_level = defaultdict(list)
    for r in runs:
        by_level[r["level_id"]].append(r)
    for lid, rs in by_level.items():
        mon = sorted((r for r in rs if r["kind"] == "MONITOR" and r["status"] == "ok" and r["net_mean"] > 0),
                     key=lambda r: r["t_mid"])
        if len(mon) < 2:
            for r in rs:
                r["drift"] = 1.0
            report[lid] = dict(n_monitor=len(mon), drift_pct=np.nan, scatter_pct=np.nan)
            continue
        # weighted straight line in time; applied only if the slope is significant, so a noisy monitor
        # (a dim level read at high gain) does not inject its noise into every run of the level
        tm = np.array([r["t_mid"] for r in mon])
        v = np.array([r["net_mean"] for r in mon])
        e = np.array([max(r["net_sem"], 1e-9) for r in mon]) / v.mean()
        v = v / v.mean()
        x = tm - tm.mean()
        w = 1 / e**2
        X = np.column_stack([np.ones_like(x), x])
        cov = np.linalg.inv(X.T @ (X * w[:, None]))
        p = cov @ (X.T @ (w * v))
        chi2r = float(np.sum(w * (v - X @ p) ** 2) / max(1, len(v) - 2))
        slope_unc = float(np.sqrt(cov[1, 1] * max(1.0, chi2r)))
        applied = len(mon) >= 3 and abs(p[1]) > 2 * slope_unc
        for r in rs:
            r["drift"] = float((p[0] + p[1] * (r["t_mid"] - tm.mean())) / p[0]) if applied else 1.0
        span = tm[-1] - tm[0]
        report[lid] = dict(n_monitor=len(mon), drift_pct=100 * p[1] * span / p[0], applied=bool(applied),
                           scatter_pct=100 * float(np.std(v - X @ p)), minutes=span / 60)
    return report


def _connected(rows, ref_level):
    lv_set = defaultdict(set)
    st_lv = defaultdict(set)
    for r in rows:
        lv_set[r["level_id"]].add(r["setting"])
        st_lv[r["setting"]].add(r["level_id"])
    seen_l, seen_s = {ref_level}, set()
    q = deque([ref_level])
    while q:
        lid = q.popleft()
        for s in lv_set[lid]:
            if s not in seen_s:
                seen_s.add(s)
                for l2 in st_lv[s]:
                    if l2 not in seen_l:
                        seen_l.add(l2)
                        q.append(l2)
    return seen_l, seen_s


def _joint_fit(rows, ref_level, floor):
    lids = sorted({r["level_id"] for r in rows} - {ref_level})
    sts = sorted({r["setting"] for r in rows})
    li = {l: i for i, l in enumerate(lids)}
    si = {s: len(lids) + i for i, s in enumerate(sts)}
    n = len(lids) + len(sts)
    J = np.zeros((len(rows), n))
    y = np.zeros(len(rows))
    sig = np.zeros(len(rows))
    for k, r in enumerate(rows):
        if r["level_id"] != ref_level:
            J[k, li[r["level_id"]]] = 1
        J[k, si[r["setting"]]] = 1
        y[k] = np.log(r["net_mean"] / r["drift"])
        sig[k] = np.hypot(r["net_sem"] / r["net_mean"], floor)
    Jw, yw = J / sig[:, None], y / sig
    p, *_ = np.linalg.lstsq(Jw, yw, rcond=None)
    res = y - J @ p
    dof = max(1, len(rows) - n)
    chi2r = float(np.sum((res / sig) ** 2) / dof)
    cov = np.linalg.pinv(Jw.T @ Jw) * max(1.0, chi2r)
    A = {ref_level: (0.0, 0.0)}
    A.update({l: (p[i], np.sqrt(cov[i, i])) for l, i in li.items()})
    B = {s: (p[i], np.sqrt(cov[i, i])) for s, i in si.items()}
    return A, B, res, sig, chi2r


def _abs_fit(abs_levels, A, L_band, delta_fixed, delta_guess, distance_unc_mm):
    d = np.array([lv["distance_mm"] for lv in abs_levels])
    a = np.array([lv["aperture_mm"] for lv in abs_levels])
    y = np.array([A[lv["level_id"]][0] for lv in abs_levels])
    s_fit = np.array([A[lv["level_id"]][1] for lv in abs_levels])

    def chi(delta):
        x = d + delta
        s = np.hypot(s_fit, 2 * distance_unc_mm * x / (a**2 / 4 + x**2))
        r = y - np.log(L_band * disk_factor(a, x))
        w = 1 / s**2
        kappa = float(np.sum(w * r) / np.sum(w))
        return float(np.sum(w * (r - kappa) ** 2)), kappa, float(1 / np.sqrt(np.sum(w))), r - kappa, s

    fit_delta = delta_fixed is None and len(np.unique(np.round(d))) >= 2
    if not fit_delta:
        delta = delta_guess if delta_fixed is None else delta_fixed
        c2, kappa, sk, res, s = chi(delta)
        return dict(delta_mm=delta, delta_unc_mm=np.nan, delta_fitted=False, kappa=kappa, kappa_unc=sk,
                    chi2r=c2 / max(1, len(d) - 1), residuals=res, sigma=s)
    grid = np.arange(-min(d) + 50, 400.0, 0.5)
    c2 = np.array([chi(g)[0] for g in grid])
    i = int(np.argmin(c2))
    delta = float(grid[i])
    dof = max(1, len(d) - 2)
    chi2r = float(c2[i] / dof)
    ok = c2 <= c2[i] + max(1.0, chi2r)
    lo, hi = grid[ok].min(), grid[ok].max()
    c2m, kappa, sk, res, s = chi(delta)
    # kappa and delta are correlated: kappa's uncertainty includes delta's
    kappa_lo, kappa_hi = chi(lo)[1], chi(hi)[1]
    sk_total = float(np.hypot(sk * np.sqrt(max(1.0, chi2r)), 0.5 * abs(kappa_hi - kappa_lo)))
    return dict(delta_mm=delta, delta_unc_mm=0.5 * (hi - lo), delta_fitted=True, kappa=kappa, kappa_unc=sk_total,
                chi2r=chi2r, residuals=res, sigma=s)


def _separable(table, ref_exposure):
    gains = sorted({r["gain_set"] for r in table})
    exps = sorted({r["exposure_set_ms"] for r in table})
    gi = {g: i for i, g in enumerate(gains)}
    others = [e for e in exps if e != ref_exposure]
    ei = {e: len(gains) + i for i, e in enumerate(others)}
    J = np.zeros((len(table), len(gains) + len(others)))
    y = np.zeros(len(table))
    w = np.zeros(len(table))
    for k, r in enumerate(table):
        J[k, gi[r["gain_set"]]] = 1
        if r["exposure_set_ms"] != ref_exposure:
            J[k, ei[r["exposure_set_ms"]]] = 1
        y[k] = r["lnC_rel"]
        w[k] = 1 / max(r["rel_unc_stat"], 0.002)
    p, *_ = np.linalg.lstsq(J * w[:, None], y * w, rcond=None)
    res = y - J @ p
    alpha = [float(p[gi[g]]) for g in gains]
    beta = [0.0 if e == ref_exposure else float(p[ei[e]]) for e in exps]
    # interpolation axes in read-back units (what flight frames record)
    g_rb = [float(np.mean([r["gain_rb_db"] for r in table if r["gain_set"] == g])) for g in gains]
    e_rb = [float(np.mean([r["exposure_rb_ms"] for r in table if r["exposure_set_ms"] == e])) for e in exps]
    return g_rb, alpha, e_rb, beta, res


def analyse(folder, out: str | Path | None = None, *, floor: float = 0.002, delta_fixed_mm: float | None = None,
            cert_unc_pct: float = 2.0, aperture_diam_unc_mm: float | dict = 0.02, distance_unc_mm: float = 2.0,
            aperture_measured_mm: dict | None = None, absolute_apertures_mm=None,
            outlier_sigma: float = 5.0, plots: bool = True) -> dict:
    """aperture_measured_mm: {diameter entered at capture: measured diameter}, e.g. {0.7: 0.7031} from a
    microscope; applied to those levels without recapturing.
    absolute_apertures_mm: None = the absolute flags recorded at capture; or the (entered) diameters whose no-ND,
    on-axis levels set the absolute scale, e.g. [50.8, 0.7] to add a measured pinhole to the port.
    aperture_diam_unc_mm: one value, or {entered diameter: uncertainty}."""
    folder = Path(folder)
    out = Path(out) if out else folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    meta, levels, runs = _load(folder)

    def match(a, table):
        return next((k for k in table if abs(float(k) - a) < 1e-6), None) if table else None

    for lv in levels.values():
        lv["aperture_entered_mm"] = a0 = lv["aperture_mm"]
        k = match(a0, aperture_measured_mm)
        if k is not None:
            lv["aperture_mm"] = float(aperture_measured_mm[k])
        if absolute_apertures_mm is not None:
            lv["absolute"] = (not lv["nd"]) and lv["pos"] == "centre" and match(a0, absolute_apertures_mm) is not None

    def diam_unc(lv):
        if isinstance(aperture_diam_unc_mm, dict):
            k = match(lv["aperture_entered_mm"], aperture_diam_unc_mm)
            return float(aperture_diam_unc_mm[k]) if k is not None else 0.02
        return float(aperture_diam_unc_mm)
    s = meta["settings"]
    band = meta["band"]
    L_band = band["L_band"]
    lines = []

    def say(msg=""):
        print(msg)
        lines.append(msg)

    drift = _drift(runs, levels)
    rows = [r for r in runs if r["kind"] in ("LIGHT", "MONITOR") and r["status"] == "ok" and r["net_mean"] > 0]
    if not rows:
        raise RuntimeError("no usable runs")
    abs_ids = [l for l, lv in levels.items() if lv.get("absolute") and any(r["level_id"] == l for r in rows)]
    ref_level = abs_ids[0] if abs_ids else min(r["level_id"] for r in rows)
    keep_l, keep_s = _connected(rows, ref_level)
    dropped = [r for r in rows if r["level_id"] not in keep_l]
    rows = [r for r in rows if r["level_id"] in keep_l]
    if dropped:
        say(f"WARNING: levels {sorted({r['level_id'] for r in dropped})} share no setting with the others: left out")

    def tie(rows):
        """Keep only what is tied to the reference level by settings measured at two or more levels: a
        setting seen at one level only says nothing about that level's scale."""
        while True:
            n_lv = defaultdict(set)
            for r in rows:
                n_lv[r["setting"]].add(r["level_id"])
            bridged_levels = {r["level_id"] for r in rows if len(n_lv[r["setting"]]) >= 2} | {ref_level}
            keep_l, _ = _connected(rows, ref_level)
            new = [r for r in rows if r["level_id"] in keep_l and r["level_id"] in bridged_levels]
            if len(new) == len(rows):
                return rows
            lost = sorted({r["level_id"] for r in rows} - {r["level_id"] for r in new})
            say(f"WARNING: level(s) {lost} not tied to the others by any shared setting: left out")
            rows = new

    outliers = []
    for _ in range(4):
        rows = tie(rows)
        A, B, res, sig, chi2r = _joint_fit(rows, ref_level, floor)
        bad = (np.abs(res / sig) > outlier_sigma) & (np.abs(res) > 0.01)
        if not bad.any():
            break
        outliers += [rows[k] for k in np.flatnonzero(bad)]
        rows = [r for k, r in enumerate(rows) if not bad[k]]
    else:
        rows = tie(rows)
        A, B, res, sig, chi2r = _joint_fit(rows, ref_level, floor)
    n_lv = defaultdict(set)
    for r in rows:
        n_lv[r["setting"]].add(r["level_id"])
    bridges = {l: len({r["setting"] for r in rows if r["level_id"] == l and len(n_lv[r["setting"]]) >= 2}) for l in A}
    weak = sorted(l for l, n in bridges.items() if n < 3 and l != ref_level)
    if weak:
        say(f"WARNING: level(s) {weak} share fewer than 3 settings with other levels: their scale is weakly tied")
    say(f"joint fit: {len(rows)} runs, {len(A)} levels, {len(B)} settings; reduced chi2 {chi2r:.2f}; "
        f"rms residual {100 * np.std(res):.2f} %; {len(outliers)} outlier runs dropped")

    abs_levels = [levels[l] for l in abs_ids if l in A]
    if not abs_levels:
        raise RuntimeError("no absolute level (no ND, pos=centre) in the data: the absolute scale cannot be set")
    af = _abs_fit(abs_levels, A, L_band, delta_fixed_mm, s.get("pupil_offset_guess_mm", 40.0), distance_unc_mm)
    kappa = af["kappa"]
    say(f"absolute scale from {len(abs_levels)} levels at "
        f"{sorted({lv['distance_mm'] for lv in abs_levels})} mm; reduced chi2 {af['chi2r']:.2f}")
    if af["delta_fitted"]:
        say(f"entrance pupil {af['delta_mm']:.1f} +- {af['delta_unc_mm']:.1f} mm behind the distance datum (fitted)")
    else:
        say(f"entrance pupil offset held at {af['delta_mm']:.1f} mm (one distance only: measure two or more to fit it)")
    for lv, r in zip(abs_levels, af["residuals"]):
        say(f"   level {lv['level_id']:3d}  d={lv['distance_mm']:7.1f}  a={lv['aperture_mm']:6.2f}  "
            f"inverse-square residual {100 * r:+.2f} %")

    # ------------------------------------------------------------------ per-setting responsivity
    by_set = defaultdict(list)
    for r in rows:
        by_set[r["setting"]].append(r)
    table = []
    for st, rs in by_set.items():
        b, sb = B[st]
        t_rb = float(np.mean([r["exposure_rb_ms"] for r in rs]))
        g_rb = float(np.mean([r["gain_rb"] for r in rs]))
        C = float(np.exp(kappa + b) / (t_rb / 1000))
        table.append(dict(setting=st, gain_set=rs[0]["gain_set"], exposure_set_ms=rs[0]["exposure_set_ms"],
                          gain_rb_db=g_rb, exposure_rb_ms=t_rb, C=C, lnC_rel=float(b - np.log(t_rb / 1000)),
                          rel_unc_stat=float(np.hypot(sb, af["kappa_unc"])), rel_unc_map=float(sb),
                          n_levels=len({r["level_id"] for r in rs}), n_runs=len(rs),
                          peak_pct_range=[float(min(r["peak_pct"] for r in rs)), float(max(r["peak_pct"] for r in rs))]))
    table.sort(key=lambda r: (r["exposure_set_ms"], r["gain_set"]))

    flight_exps = [e for _, e in s["flight_settings"]]
    exps_all = [r["exposure_set_ms"] for r in table]
    ref_exp = min(set(exps_all), key=lambda e: (min(abs(e - fe) for fe in flight_exps), -exps_all.count(e)))
    gains, alpha, exps, beta, sres = _separable(table, ref_exp)
    sep_rms = float(np.std(sres))
    say(f"separable model ln C = alpha(gain) + beta(exposure): rms {100 * sep_rms:.2f} % over {len(table)} settings")

    # ------------------------------------------------------------------ uncertainty
    lamp_model_pct = 100 * abs(band["L_band"] / band["L_centre_interp"] - 1)
    # aperture area: each absolute aperture's 2 x diameter uncertainty, combined like independent estimates
    area = {lv["aperture_entered_mm"]: 2 * diam_unc(lv) / lv["aperture_mm"] for lv in abs_levels}
    syst = {
        "lamp certificate (input, k=1; 2011 certificate, age not included)": cert_unc_pct / 100,
        "lamp model vs certificate interpolation at the band": lamp_model_pct / 100,
        "aperture area (2 x diameter uncertainty)": float(1 / np.sqrt(sum(1 / u**2 for u in area.values()))),
        "port radiance uniformity (the certificate is the port's radiance; assumed)": 0.01,
    }
    sys_rel = float(np.sqrt(sum(v**2 for v in syst.values())))
    say("systematic uncertainty (k=1): " + "; ".join(f"{k} {100 * v:.2f} %" for k, v in syst.items())
        + f" -> {100 * sys_rel:.2f} %   (statistical incl. distance and pupil fit: {100 * af['kappa_unc']:.2f} %)")

    product = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        session=str(folder),
        camera=meta.get("camera", {}),
        full_scale_dn=meta.get("full_scale"),
        definition=("C [DN s^-1 / (W m^-2 nm^-1)] = net DN of the whole source image (aperture minus annulus) per "
                    "second of read-back exposure per unit band-averaged spectral irradiance at the entrance pupil. "
                    "E = net / (C t). Aircraft window NOT included."),
        source=dict(certificate=meta["lamp"]["certificate"], lamp_T_k=meta["lamp"]["T"], filter=meta["filter"],
                    L_band=L_band, L_phi=band["L_phi"], equivalent_width_nm=band["equivalent_width_nm"],
                    centroid_nm=band["centroid_nm"]),
        absolute=dict(kappa=kappa, kappa_unc=af["kappa_unc"], pupil_offset_mm=af["delta_mm"],
                      pupil_offset_unc_mm=af["delta_unc_mm"], pupil_offset_fitted=af["delta_fitted"],
                      levels=[lv["level_id"] for lv in abs_levels], chi2r=af["chi2r"]),
        settings=table,
        # ln C = kappa_offset + alpha(gain) + beta(exposure); kappa is folded into alpha
        separable_model=dict(kappa_offset=0.0, gains_db=gains, alpha=[float(a + kappa) for a in alpha],
                             exposures_ms=exps, beta=beta, rms_rel=sep_rms, ref_exposure_ms=ref_exp),
        uncertainty=dict(systematic_rel=sys_rel, components=syst, note="window transmission not included"),
    )
    rc = RadCal(product)

    say("\nflight settings (read-back gain, exposure):")
    flight = []
    for g, t in s["flight_settings"]:
        try:
            r = rc.responsivity(g, t)
            flight.append(dict(gain_db=g, exposure_ms=t, **r))
            say(f"   G {g:7.3f} dB  {t:8.3f} ms   C = {r['C']:.5g} DN s-1 / (W m-2 nm-1)  "
                f"+- {100 * r['rel_unc']:.2f} % (stat {100 * r['rel_unc_stat']:.2f} %)  [{r['source']}]")
        except ValueError as exc:
            flight.append(dict(gain_db=g, exposure_ms=t, C=None, note=str(exc)))
            say(f"   G {g:7.3f} dB  {t:8.3f} ms   NOT CALIBRATED: {exc}")
    product["flight_settings"] = flight

    # ------------------------------------------------------------------ level checks
    say("\nlevels: fitted transmission relative to the geometry (1 = matches inverse square and the aperture)")
    lv_rows = []
    for lid in sorted(A):
        lv = levels[lid]
        lnE = np.log(L_band * disk_factor(lv["aperture_mm"], lv["distance_mm"] + af["delta_mm"]))
        T = float(np.exp(A[lid][0] - kappa - lnE))
        od = -np.log10(T) if T > 0 else np.nan
        d = drift.get(lid, {})
        lv_rows.append(dict(level_id=lid, distance_mm=lv["distance_mm"], aperture_mm=lv["aperture_mm"], nd=lv["nd"],
                            nd_od_nominal=lv["nd_od_nominal"], pos=lv["pos"], absolute=lv.get("absolute"),
                            transmission=T, od_fitted=od, A=A[lid][0], A_unc=A[lid][1],
                            drift_pct=d.get("drift_pct"), monitor_scatter_pct=d.get("scatter_pct"),
                            n_runs=sum(1 for r in rows if r["level_id"] == lid), n_bridges=bridges[lid]))
        extra = f"OD fitted {od:.3f} vs nominal {lv['nd_od_nominal']:.2f}" if lv["nd"] else ""
        if not lv["nd"] and lv["pos"] == "centre" and not lv.get("absolute"):  # a pinhole: its area is measured
            extra = f"effective aperture {lv['aperture_mm'] * np.sqrt(T) * 1000:.1f} um (used {lv['aperture_mm'] * 1000:.1f} um)"
            lv_rows[-1]["aperture_eff_mm"] = float(lv["aperture_mm"] * np.sqrt(T))
        say(f"   L{lid:03d} {lv['distance_mm']:7.0f} mm a={lv['aperture_mm']:6.2f} nd={lv['nd'] or '-':8s} "
            f"{lv['pos']:8s} T={T:.4f} {extra}  drift {d.get('drift_pct', np.nan):+.2f} % "
            f"{'(corrected)' if d.get('applied') else '(not significant)'}  "
            f"({lv_rows[-1]['n_runs']} runs, {bridges[lid]} shared settings)")
    product["levels"] = lv_rows

    blocked = [r for r in runs if r["kind"] == "BLOCKED"]
    if blocked:
        say("\nblocked port (stray light / background left in the aperture):")
        for r in blocked:
            lit = [x for x in runs if x["level_id"] == r["level_id"] and x["setting"] == r["setting"]
                   and x["kind"] != "BLOCKED" and x["status"] == "ok"]
            ref = np.mean([x["net_mean"] for x in lit]) if lit else np.nan
            say(f"   L{r['level_id']:03d} {r['setting']}: {r['net_mean']:+.1f} DN = {100 * r['net_mean'] / ref:+.3f} % of lit")

    pk = np.array([r["peak_pct"] for r in rows])
    edges = [0, 5, 10, 20, 40, 60, 100]
    say("\nresidual of the joint fit against signal level (linearity at the pixel level):")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pk >= lo) & (pk < hi)
        if m.sum() >= 3:
            say(f"   peak {lo:3d}-{hi:3d} % FS: mean {100 * res[m].mean():+.2f} %  rms {100 * res[m].std():.2f} %  (n={m.sum()})")

    # ------------------------------------------------------------------ write
    (out / "radcal_product.json").write_text(json.dumps(product, indent=1, default=float))
    with open(out / "settings_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in table[0] if k != "peak_pct_range"])
        w.writeheader()
        w.writerows({k: v for k, v in r.items() if k != "peak_pct_range"} for r in table)
    with open(out / "levels_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in lv_rows for k in r)))
        w.writeheader()
        w.writerows(lv_rows)
    if outliers:
        with open(out / "outlier_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(outliers[0]))
            w.writeheader()
            w.writerows(outliers)
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if plots:
        try:
            _plots(out, table, rc, abs_levels, af, A, L_band, runs, rows, res, drift)
        except ImportError:
            say("(matplotlib not installed: no plots)")
    say(f"\nwritten to {out}")
    return product


def _plots(out, table, rc, abs_levels, af, A, L_band, runs, rows, res, drift):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    exps = sorted({r["exposure_set_ms"] for r in table})
    cmap = plt.get_cmap("viridis")
    for i, e in enumerate(exps):
        tr = [r for r in table if r["exposure_set_ms"] == e]
        if len(tr) < 2:
            continue
        g = np.array([r["gain_rb_db"] for r in tr])
        c = np.array([r["C"] for r in tr])
        col = cmap(i / max(1, len(exps) - 1))
        a.plot(g, c * 10 ** (-g / 20), "o", ms=3, color=col, label=f"{e:g} ms")
        gg = np.linspace(g.min(), g.max(), 100)
        mm = [np.exp(rc.model_ln_c(x, e)[0]) * 10 ** (-x / 20) for x in gg]
        a.plot(gg, mm, "-", lw=0.8, color=col)
    a.set_yscale("log")
    a.set_xlabel("gain (dB, read back)")
    a.set_ylabel("C / 10^(g/20)   [DN s-1 / (W m-2 nm-1)]")
    a.set_title("responsivity with the nominal gain divided out (flat = nominal gain law)")
    a.legend(fontsize=6, ncol=3)

    a = ax[0, 1]
    d = np.array([lv["distance_mm"] for lv in abs_levels])
    ap = np.array([lv["aperture_mm"] for lv in abs_levels])
    y = np.array([A[lv["level_id"]][0] for lv in abs_levels]) - af["kappa"]
    E = L_band * disk_factor(ap, d + af["delta_mm"])
    a.errorbar(d, 100 * (np.exp(y) / E - 1), yerr=100 * af["sigma"], fmt="o")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("distance to datum (mm)")
    a.set_ylabel("measured / inverse-square model - 1 (%)")
    a.set_title(f"absolute levels: pupil {af['delta_mm']:.1f} mm behind datum")

    a = ax[1, 0]
    for lid, rep in drift.items():
        mon = sorted((r for r in runs if r["level_id"] == lid and r["kind"] == "MONITOR" and r["status"] == "ok"),
                     key=lambda r: r["t_mid"])
        if len(mon) >= 2:
            v = np.array([r["net_mean"] for r in mon])
            tm = np.array([r["t_mid"] for r in mon])
            a.plot((tm - tm[0]) / 60, 100 * (v / v[0] - 1), "o-", ms=3, label=f"L{lid}")
    a.set_xlabel("minutes into the level")
    a.set_ylabel("monitor change (%)")
    a.set_title("lamp drift (monitor setting)")
    a.legend(fontsize=6, ncol=4)

    a = ax[1, 1]
    pk = np.array([r["peak_pct"] for r in rows])
    a.plot(pk, 100 * res, ".", ms=3)
    a.axhline(0, color="k", lw=0.8)
    a.set_xscale("log")
    a.set_xlabel("source peak (% full scale)")
    a.set_ylabel("joint-fit residual (%)")
    a.set_title("residuals vs signal level")
    fig.tight_layout()
    fig.savefig(out / "analysis.png", dpi=130)
    plt.close(fig)
