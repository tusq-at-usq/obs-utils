"""Live progress page: one self-refreshing HTML file (calibration_data/<name>/progress.html), no server and no
plotting library (images are encoded with numpy + zlib, charts are inline SVG).

Tabs: Live (the source image with the aperture and annulus, per-frame numbers), Map (exposure x gain grid),
Response (running gain law and exposure law from a quick joint fit), Levels (set-ups, drift, blocked check,
inverse-square / pupil fit), Result (the analysis summary once written), Log.

The map, fits and level table are rebuilt from runs.csv / levels.jsonl on every update, so a resumed session
shows everything captured before.
"""

from __future__ import annotations

import base64
import html
import os
import struct
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .source import disk_factor

# ------------------------------------------------------------------------------------------------ images


def _png(rgb: np.ndarray) -> str:
    """uint8 (h, w, 3) -> data URI."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _shrink(img: np.ndarray, max_px: int = 320) -> tuple[np.ndarray, int]:
    k = max(1, int(np.ceil(max(img.shape) / max_px)))
    if k == 1:
        return img.astype(np.float64), 1
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    return img[:h, :w].astype(np.float64).reshape(h // k, k, w // k, k).max(axis=(1, 3)), k


def image_uri(img: np.ndarray, lo: float, hi: float, full_scale: float | None = None) -> str:
    g = np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1)
    g = (255 * np.sqrt(g)).astype(np.uint8)  # sqrt stretch: the faint wings stay visible
    rgb = np.repeat(g[:, :, None], 3, axis=2)
    if full_scale is not None:
        rgb[img >= full_scale] = (230, 40, 40)
    return _png(rgb)


# ------------------------------------------------------------------------------------------------ charts

PALETTE = ["#2a7ab9", "#e07b00", "#3a9a4a", "#c0392b", "#8e44ad", "#16a085", "#b7950b", "#d35400", "#566573",
           "#1f618d", "#a04000", "#117a65"]


def _ticks(lo, hi, log):
    if log:
        a, b = int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi)))
        t = [10.0**k for k in range(a, b + 1)]
        if len(t) <= 3:
            t = sorted({m * 10.0**k for k in range(a - 1, b + 1) for m in (1, 2, 5)})
        return [x for x in t if lo * 0.999 <= x <= hi * 1.001]
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / 5)) if span > 0 else 1
    for m in (1, 2, 5, 10):
        if span / (m * step) <= 6:
            step *= m
            break
    return list(np.arange(np.ceil(lo / step) * step, hi + step * 0.001, step))


def _fmt(v):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-2:
        return f"{v:.3g}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")
    return f"{v:g}" if a >= 1 else f"{v:.2g}"


def svg_chart(series, *, xlog=False, ylog=False, w=560, h=300, xlabel="", ylabel="", title="", hlines=(),
              xlim=None, ylim=None) -> str:
    """series: dicts with x, y, (err), color, label, mode 'o' | '-' | 'o-', tips (hover text per point)."""
    xs = np.concatenate([np.asarray(s["x"], float) for s in series if len(s["x"])] or [np.array([1.0])])
    ys = np.concatenate([np.asarray(s["y"], float) for s in series if len(s["y"])] or [np.array([1.0])])
    ok = np.isfinite(xs) & np.isfinite(ys) & ((xs > 0) if xlog else True) & ((ys > 0) if ylog else True)
    if not ok.any():
        return f'<p class="muted">{html.escape(title)}: nothing yet</p>'
    x0, x1 = xlim or (xs[ok].min(), xs[ok].max())
    ext = [ys[ok], np.asarray(hlines, float)]
    for s in series:
        if s.get("err") is not None and len(s["y"]):
            y_, e_ = np.asarray(s["y"], float), np.asarray(s["err"], float)
            m_ = np.isfinite(y_) & np.isfinite(e_)
            lo_ = y_[m_] - e_[m_]
            ext += [y_[m_] + e_[m_], lo_[lo_ > 0] if ylog else lo_]
    yv = np.concatenate(ext)
    y0, y1 = ylim or (yv.min(), yv.max())
    if xlog:
        x0, x1 = x0 / 1.3, x1 * 1.3
    else:
        pad = 0.05 * (x1 - x0 or 1)
        x0, x1 = x0 - pad, x1 + pad
    if ylog:
        y0, y1 = y0 / 1.15, y1 * 1.15
    else:
        pad = 0.08 * (y1 - y0 or abs(y1) or 1)
        y0, y1 = y0 - pad, y1 + pad
    n_leg = sum(1 for s in series if s.get("label"))
    L, R, T, B = 62, (104 if n_leg else 12), 24, 40
    fx = (lambda v: np.log10(v)) if xlog else (lambda v: v)
    fy = (lambda v: np.log10(v)) if ylog else (lambda v: v)

    def px(v):
        return L + (fx(v) - fx(x0)) / (fx(x1) - fx(x0)) * (w - L - R)

    def py(v):
        return h - B - (fy(v) - fy(y0)) / (fy(y1) - fy(y0)) * (h - T - B)

    cid = f"c{abs(hash((title, w, h, len(series)))) % 10**8}"
    out = [f'<svg class="chart" width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
           f'<defs><clipPath id="{cid}"><rect x="{L}" y="{T}" width="{w - L - R}" height="{h - T - B}"/></clipPath></defs>',
           f'<text x="{L}" y="15" font-size="12" font-weight="600">{html.escape(title)}</text>',
           f'<rect x="{L}" y="{T}" width="{w - L - R}" height="{h - T - B}" fill="none" stroke="#8886"/>']
    for t in _ticks(x0, x1, xlog):
        X = px(t)
        out.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{T}" y2="{h - B}" stroke="#8882"/>'
                   f'<text x="{X:.1f}" y="{h - B + 14}" font-size="10" text-anchor="middle">{_fmt(t)}</text>')
    for t in _ticks(y0, y1, ylog):
        Y = py(t)
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{Y:.1f}" y2="{Y:.1f}" stroke="#8882"/>'
                   f'<text x="{L - 4}" y="{Y + 3:.1f}" font-size="10" text-anchor="end">{_fmt(t)}</text>')
    for hv in hlines:
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{py(hv):.1f}" y2="{py(hv):.1f}" stroke="currentColor" '
                   'stroke-dasharray="4 3" opacity="0.6"/>')
    out.append(f'<text x="{(L + w - R) / 2}" y="{h - 6}" font-size="11" text-anchor="middle">{html.escape(xlabel)}</text>'
               f'<text transform="translate(13 {(T + h - B) / 2}) rotate(-90)" font-size="11" text-anchor="middle">'
               f'{html.escape(ylabel)}</text>')
    leg = []
    out.append(f'<g clip-path="url(#{cid})">')
    for s in series:
        x, y = np.asarray(s["x"], float), np.asarray(s["y"], float)
        m = np.isfinite(x) & np.isfinite(y) & ((x > 0) if xlog else True) & ((y > 0) if ylog else True)
        x, y = x[m], y[m]
        tips = [t for t, k in zip(s.get("tips") or [""] * len(m), m) if k]
        err = np.asarray(s["err"], float)[m] if s.get("err") is not None else None
        c = s.get("color", PALETTE[0])
        mode = s.get("mode", "o")
        if "-" in mode and len(x) > 1:
            o = np.argsort(x)
            pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x[o], y[o]))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.3"/>')
        if "o" in mode:
            for k, (a, b) in enumerate(zip(x, y)):
                if err is not None and np.isfinite(err[k]) and err[k] > 0:
                    lo_, hi_ = (b - err[k], b + err[k])
                    if not ylog or lo_ > 0:
                        out.append(f'<line x1="{px(a):.1f}" x2="{px(a):.1f}" y1="{py(lo_):.1f}" y2="{py(hi_):.1f}" '
                                   f'stroke="{c}" opacity="0.6"/>')
                r = s.get("r", 3)
                tip = f"<title>{html.escape(tips[k])}</title>" if k < len(tips) and tips[k] else ""
                fill = "none" if s.get("hollow") else c
                out.append(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="{r}" fill="{fill}" stroke="{c}">{tip}</circle>')
        if s.get("label"):
            leg.append((s["label"], c))
    out.append("</g>")
    per_col = max(1, (h - T - B) // 13)
    for i, (lab, c) in enumerate(leg[:per_col]):
        X, Y = w - R + 10, T + 8 + i * 13
        out.append(f'<circle cx="{X}" cy="{Y - 3}" r="3.5" fill="{c}"/><text x="{X + 7}" y="{Y}" font-size="10">'
                   f'{html.escape(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


# ------------------------------------------------------------------------------------------------ page


class Progress:
    TABS = [("live", "Live"), ("map", "Map"), ("response", "Response"), ("levels", "Levels & checks"),
            ("result", "Result"), ("log", "Log")]

    def __init__(self, folder: Path, store, grid, flight_keys, full_scale: float, L_band: float, title: str,
                 key_fn, pupil_guess_mm: float = 40.0):
        self.folder = Path(folder)
        self.path = self.folder / "progress.html"
        self.store = store
        self.grid = list(grid)
        self.flight = set(flight_keys)
        self.fs = float(full_scale)
        self.L_band = L_band
        self.title = title
        self.key = key_fn
        self.pupil_guess = pupil_guess_mm
        self.header: dict[str, str] = {}
        self.messages: list[str] = []
        self.live: dict = {}
        self.level_valid: set[str] = set()
        self.measuring: str | None = None
        self.black: list[dict] = []
        self.t0 = time.time()
        self._last = 0.0
        self._fit_cache = None

    # ---------------------------------------------------------------- state updates
    def log(self, msg: str) -> None:
        self.messages += [ln for ln in str(msg).splitlines() if ln.strip()]
        del self.messages[:-800]

    def set(self, **kw) -> None:
        for k, v in kw.items():
            if v is None or v == "":
                self.header.pop(k, None)
            else:
                self.header[k] = str(v)

    def show_frame(self, img: np.ndarray, ap=None, box=None, info: dict | None = None, trace=None) -> None:
        """The live image: a crop around the source (or the whole frame in the survey)."""
        if box is not None:
            y0, y1, x0, x1 = box
            crop = img[y0:y1, x0:x1]
        else:
            y0 = x0 = 0
            crop = img
        small, k = _shrink(crop)
        bg = float(np.median(small))
        self.live = dict(
            raw=image_uri(small, 0, self.fs, self.fs),
            stretch=image_uri(small, bg, max(float(small.max()), bg + 1), self.fs),
            w=small.shape[1], h=small.shape[0], k=k, x0=x0, y0=y0, ap=ap, info=info or {}, trace=list(trace or []),
        )

    def run_done(self) -> None:
        self._fit_cache = None
        self.write(force=True)

    # ---------------------------------------------------------------- quick fit (same model as the analysis)
    def _fit(self):
        if self._fit_cache is not None:
            return self._fit_cache
        from .fit import _abs_fit, _connected, _drift, _joint_fit, parse_runs

        res = dict(runs=[], levels={}, A={}, B={}, abs=None, table=[], drift={})
        try:
            runs = parse_runs(self.store.runs())
            levels = {lv["level_id"]: lv for lv in self.store.levels()}
            res.update(runs=runs, levels=levels)
            res["drift"] = _drift(runs, levels)
            rows = [r for r in runs if r["kind"] in ("LIGHT", "MONITOR") and r["status"] == "ok" and r["net_mean"] > 0]
            if len(rows) >= 3:
                abs_ids = [l for l, lv in levels.items() if lv.get("absolute") and any(r["level_id"] == l for r in rows)]
                ref = abs_ids[0] if abs_ids else rows[0]["level_id"]
                keep_l, _ = _connected(rows, ref)
                rows = [r for r in rows if r["level_id"] in keep_l]
                A, B, _, _, _ = _joint_fit(rows, ref, 0.002)
                res.update(A=A, B=B)
                kappa = 0.0
                abs_lv = [levels[l] for l in abs_ids if l in A]
                if abs_lv:
                    af = _abs_fit(abs_lv, A, self.L_band, None, self.pupil_guess, 2.0)
                    res["abs"] = dict(af, levels=abs_lv)
                    kappa = af["kappa"]
                by = defaultdict(list)
                for r in rows:
                    by[r["setting"]].append(r)
                for st, rs in by.items():
                    t = float(np.mean([r["exposure_rb_ms"] for r in rs]))
                    g = float(np.mean([r["gain_rb"] for r in rs]))
                    res["table"].append(dict(setting=st, g=g, t=t, gset=rs[0]["gain_set"], tset=rs[0]["exposure_set_ms"],
                                             C=float(np.exp(kappa + B[st][0]) / (t / 1000)), err=float(B[st][1]),
                                             n=len({r["level_id"] for r in rs}), absolute=bool(abs_lv)))
        except Exception as exc:  # a half-written csv line or a degenerate early fit: show what we have
            res["error"] = f"{type(exc).__name__}: {exc}"
        self._fit_cache = res
        return res

    # ---------------------------------------------------------------- tabs
    def _live_html(self) -> str:
        lv = self.live
        if not lv:
            return '<p class="muted">no frame yet</p>'
        overlay = ""
        ap = lv.get("ap")
        if ap is not None:
            k = lv["k"]
            cx, cy = (ap.cx - lv["x0"]) / k, (ap.cy - lv["y0"]) / k
            overlay = (f'<svg class="ov" viewBox="0 0 {lv["w"]} {lv["h"]}" preserveAspectRatio="none">'
                       f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ap.r_ap / k:.1f}" fill="none" stroke="#3c3" stroke-width="{0.6 * k ** 0 :.1f}"/>'
                       f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ap.r_in / k:.1f}" fill="none" stroke="#e90" stroke-dasharray="3 2"/>'
                       f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ap.r_out / k:.1f}" fill="none" stroke="#e90" stroke-dasharray="3 2"/></svg>')
        figs = (f'<figure><div class="im"><img src="{lv["raw"]}">{overlay}</div><figcaption>0 to full scale '
                f'(red = at full scale)</figcaption></figure>'
                f'<figure><div class="im"><img src="{lv["stretch"]}">{overlay}</div><figcaption>stretched (sqrt, background '
                f'to max); green = aperture, orange = background annulus</figcaption></figure>')
        rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in lv["info"].items())
        spark = ""
        tr = lv.get("trace")
        if tr and len(tr) > 1:
            y = np.array(tr, float)
            spark = svg_chart([dict(x=np.arange(1, len(y) + 1), y=y, mode="o-")], w=420, h=170,
                              xlabel="frame", ylabel="net (DN)", title="net signal, frame by frame")
        return f'<div class="imgs">{figs}</div><div class="imgs"><table>{rows}</table>{spark}</div>'

    def _map_html(self) -> str:
        fit = self._fit()
        runs = fit.get("runs", [])
        n_ok, status = defaultdict(int), {}
        levels_of = defaultdict(set)
        for r in runs:
            if r["kind"] in ("LIGHT", "MONITOR"):
                if r["status"] == "ok":
                    n_ok[r["setting"]] += 1
                    levels_of[r["setting"]].add(r["level_id"])
                else:
                    status.setdefault(r["setting"], r["status"])
        gains = sorted({g for g, _ in self.grid}, reverse=True)
        exps = sorted({e for _, e in self.grid})
        have = set(self.grid)
        head = "".join(f"<th>{_fmt(e)}</th>" for e in exps)
        body = []
        for g in gains:
            cells = []
            for e in exps:
                if (g, e) not in have:
                    cells.append("<td></td>")
                    continue
                k = self.key(g, e)
                cls = ["c"]
                txt = ""
                if n_ok[k]:
                    cls.append("ok")
                    txt = str(len(levels_of[k]))
                elif status.get(k) == "clipped":
                    cls.append("clip")
                    txt = "c"
                elif status.get(k) == "saturated":
                    cls.append("sat")
                    txt = "s"
                if (g, e) in self.flight:
                    cls.append("fl")
                if k in self.level_valid:
                    cls.append("lv")
                if k == self.measuring:
                    cls.append("now")
                tip = (f"{g:g} dB, {e:g} ms: {n_ok[k]} good run(s) at {len(levels_of[k])} level(s)"
                       + (f"; {status[k]}" if k in status and not n_ok[k] else "") + ("; FLIGHT SETTING" if (g, e) in self.flight else ""))
                cells.append(f'<td class="{" ".join(cls)}" title="{html.escape(tip)}">{txt}</td>')
            body.append(f"<tr><th>{g:g}</th>{''.join(cells)}</tr>")
        done = sum(1 for st in self.grid if n_ok[self.key(*st)])
        fl = sum(1 for st in self.flight if n_ok[self.key(*st)])
        legend = ('<span class="sw ok"></span>measured (number = levels it was seen at; 2+ ties levels together)'
                  '<span class="sw"></span>pending<span class="sw clip"></span>clipped by the black level'
                  '<span class="sw sat"></span>saturated<span class="sw fl"></span>flight setting'
                  '<span class="sw lv"></span>in the window at this level<span class="sw now"></span>measuring now')
        return (f'<p>{done}/{len(self.grid)} settings measured; flight settings {fl}/{len(self.flight)}.</p>'
                f'<p class="muted">{legend}</p><div class="wrap"><table class="map"><tr><th>dB \\ ms</th>{head}</tr>'
                f'{"".join(body)}</table></div>')

    def _response_html(self) -> str:
        fit = self._fit()
        tab = fit.get("table", [])
        if not tab:
            return '<p class="muted">nothing fitted yet' + (f' ({html.escape(fit["error"])})' if "error" in fit else "") + "</p>"
        absolute = tab[0]["absolute"]
        unit = "DN s-1 / (W m-2 nm-1)" if absolute else "relative (no absolute level yet)"
        exps = sorted({r["tset"] for r in tab})
        ser = []
        for i, e in enumerate(exps):
            rs = [r for r in tab if r["tset"] == e]
            ser.append(dict(x=[r["g"] for r in rs], y=[r["C"] / 10 ** (r["g"] / 20) for r in rs],
                            err=[r["C"] / 10 ** (r["g"] / 20) * r["err"] for r in rs], mode="o-",
                            color=PALETTE[i % len(PALETTE)], label=f"{_fmt(e)} ms",
                            tips=[f"{r['g']:.2f} dB {r['t']:g} ms: C = {r['C']:.4g} +- {100 * r['err']:.2f} % ({r['n']} levels)"
                                  for r in rs]))
        fl = [r for r in tab if (round(r["gset"], 4), round(r["tset"], 4)) in self.flight]
        if fl:
            ser.append(dict(x=[r["g"] for r in fl], y=[r["C"] / 10 ** (r["g"] / 20) for r in fl], mode="o", r=7,
                            hollow=True, color="#c0392b", label="flight",
                            tips=[f"FLIGHT {r['g']:.3f} dB: C = {r['C']:.5g} {unit}" for r in fl]))
        c1 = svg_chart(ser, ylog=False, w=640, h=340, xlabel="gain (dB, read back)", ylabel="C / 10^(g/20)",
                       title=f"gain law: responsivity with the nominal gain divided out ({unit})")
        gains = sorted({r["gset"] for r in tab})
        ser2 = []
        for i, g in enumerate(gains):
            rs = [r for r in tab if r["gset"] == g]
            if len(rs) < 2:
                continue
            ref = np.median([r["C"] for r in rs])
            ser2.append(dict(x=[r["t"] for r in rs], y=[r["C"] / ref for r in rs], err=[r["C"] / ref * r["err"] for r in rs],
                             mode="o-", color=PALETTE[i % len(PALETTE)], label=f"{g:g} dB",
                             tips=[f"{r['g']:.2f} dB {r['t']:g} ms: {r['C'] / ref:.4f}" for r in rs]))
        c2 = svg_chart(ser2, xlog=True, w=640, h=300, xlabel="exposure (ms, read back)", ylabel="C / median of the gain",
                       title="exposure law: flat = linear in exposure (short exposures read high: exposure offset)",
                       hlines=(1.0,)) if ser2 else ""
        rows = "".join(f"<tr><td>{r['g']:.3f}</td><td>{r['t']:.3f}</td><td>{r['C']:.5g}</td><td>{100 * r['err']:.2f} %</td>"
                       f"<td>{r['n']}</td></tr>" for r in fl)
        ftab = (f"<h2>Flight settings (running estimate)</h2><table><tr><th>gain dB</th><th>exposure ms</th><th>C ({unit})</th>"
                f"<th>map unc.</th><th>levels</th></tr>{rows}</table>") if fl else "<p class='muted'>no flight setting measured yet</p>"
        return (f'<p class="muted">Quick joint fit after every capture (the same model as the final analysis, without '
                f'outlier rejection or drift correction). Hover a point for its value.</p>{c1}{c2}{ftab}')

    def _levels_html(self) -> str:
        fit = self._fit()
        levels, A, af, drift, runs = fit.get("levels", {}), fit.get("A", {}), fit.get("abs"), fit.get("drift", {}), fit.get("runs", [])
        out = []
        if self.black:
            rows = "".join(f"<tr><td>{b['gain_db']:.3f}</td><td>{b['median']:.1f}</td><td>{b['noise']:.1f}</td>"
                           f"<td class='{'bad' if b['zero_frac'] > 0.002 else ''}'>{100 * b['zero_frac']:.2f} %</td></tr>"
                           for b in self.black)
            out.append("<h2>Black-level check</h2><table><tr><th>gain dB</th><th>background DN</th><th>noise DN</th>"
                       f"<th>pixels at 0</th></tr>{rows}</table>")
        kappa = af["kappa"] if af else None
        delta = af["delta_mm"] if af else self.pupil_guess
        blocked = defaultdict(list)
        for r in runs:
            if r["kind"] == "BLOCKED":
                lit = [x["net_mean"] for x in runs if x["level_id"] == r["level_id"] and x["setting"] == r["setting"]
                       and x["kind"] != "BLOCKED" and x["status"] == "ok"]
                if lit:
                    blocked[r["level_id"]].append(100 * r["net_mean"] / np.mean(lit))
        rows = []
        for lid in sorted(levels):
            lv = levels[lid]
            n = sum(1 for r in runs if r["level_id"] == lid and r["kind"] in ("LIGHT", "MONITOR") and r["status"] == "ok")
            T = ""
            if kappa is not None and lid in A:
                lnE = np.log(self.L_band * disk_factor(lv["aperture_mm"], lv["distance_mm"] + delta))
                t = float(np.exp(A[lid][0] - kappa - lnE))
                T = f"{t:.4f}" + (f" (OD {-np.log10(t):.3f})" if lv.get("nd") and t > 0 else "")
                if not lv.get("nd") and lv.get("pos") == "centre" and not lv.get("absolute"):
                    T += f" (aperture {lv['aperture_mm'] * np.sqrt(t) * 1000:.1f} um)"
            d = drift.get(lid, {})
            dr = f"{d['drift_pct']:+.2f} %" if np.isfinite(d.get("drift_pct", np.nan)) else ""
            bl = ", ".join(f"{b:+.3f} %" for b in blocked.get(lid, []))
            rows.append(f"<tr><td>{lid}</td><td>{lv['distance_mm']:g}</td><td>{lv['aperture_mm']:g}</td>"
                        f"<td>{html.escape(lv.get('nd') or '-')}</td><td>{html.escape(lv.get('pos', ''))}</td>"
                        f"<td>{'yes' if lv.get('absolute') else ''}</td><td>{n}</td><td>{T}</td><td>{dr}</td><td>{bl}</td>"
                        f"<td>{html.escape(lv.get('note', ''))}</td></tr>")
        out.append("<h2>Levels</h2><p class='muted'>T = fitted transmission relative to the geometry (inverse square and "
                   "aperture area, with the fitted pupil offset): 1 for no-ND on-axis levels, the real OD at 940 nm for ND "
                   "levels, vignetting for off-axis ones. Blocked = signal left in the aperture with the port capped.</p>"
                   "<div class='wrap'><table><tr><th>level</th><th>d (mm)</th><th>aperture (mm)</th><th>ND</th><th>pos</th>"
                   "<th>absolute</th><th>good runs</th><th>T</th><th>monitor drift</th><th>blocked</th><th>note</th></tr>"
                   + "".join(rows) + "</table></div>")
        if af:
            lvs = af["levels"]
            d = np.array([lv["distance_mm"] for lv in lvs])
            resid = 100 * np.asarray(af["residuals"])
            txt = (f"entrance pupil {af['delta_mm']:.1f} +- {af['delta_unc_mm']:.1f} mm behind the datum (fitted from "
                   f"{len(np.unique(d))} distances)" if af["delta_fitted"] else
                   f"pupil offset held at {af['delta_mm']:.1f} mm: measure a second distance to fit it")
            out.append(f"<h2>Absolute scale and pupil position</h2><p>{txt}; absolute-scale uncertainty "
                       f"{100 * af['kappa_unc']:.2f} %</p>")
            out.append(svg_chart([dict(x=d, y=resid, err=100 * np.asarray(af["sigma"]), mode="o",
                                       tips=[f"level {lv['level_id']}: {r:+.3f} %" for lv, r in zip(lvs, resid)])],
                                 w=560, h=260, xlabel="distance to datum (mm)", ylabel="residual (%)",
                                 title="no-ND levels against the inverse-square model", hlines=(0.0,)))
        ser = []
        for i, lid in enumerate(sorted(levels)):
            mon = sorted((r for r in runs if r["level_id"] == lid and r["kind"] == "MONITOR" and r["status"] == "ok"),
                         key=lambda r: r["t_mid"])
            if len(mon) >= 2:
                v = np.array([r["net_mean"] for r in mon])
                tm = np.array([r["t_mid"] for r in mon])
                ser.append(dict(x=(tm - tm[0]) / 60, y=100 * (v / v[0] - 1), mode="o-", color=PALETTE[i % len(PALETTE)],
                                label=f"L{lid}"))
        if ser:
            out.append(svg_chart(ser, w=560, h=260, xlabel="minutes into the level", ylabel="change (%)",
                                 title="lamp monitor (same setting re-measured)", hlines=(0.0,)))
        return "".join(out)

    def _result_html(self) -> str:
        summ = self.folder / "analysis" / "summary.txt"
        if not summ.exists():
            return '<p class="muted">The analysis runs when the session ends (or run analyze_radcal.py).</p>'
        img = self.folder / "analysis" / "analysis.png"
        pic = '<p><img src="analysis/analysis.png" style="max-width:100%"></p>' if img.exists() else ""
        return (f'<p class="muted">{html.escape(time.ctime(summ.stat().st_mtime))}: analysis/summary.txt, '
                f'analysis/radcal_product.json</p><pre class="log">{html.escape(summ.read_text(encoding="utf-8"))}</pre>{pic}')

    def _log_html(self) -> str:
        return f'<pre class="log">{html.escape(chr(10).join(self.messages[-400:]))}</pre>'

    # ---------------------------------------------------------------- page
    def render(self) -> str:
        fit = self._fit()
        ok = {r["setting"] for r in fit.get("runs", []) if r["kind"] in ("LIGHT", "MONITOR") and r["status"] == "ok"}
        done = sum(1 for st in self.grid if self.key(*st) in ok)
        total = len(self.grid)
        el = int(time.time() - self.t0)
        head = "".join(f'<div class="{"wait" if k == "WAITING FOR YOU" else ""}"><span>{html.escape(k)}</span> '
                       f'{html.escape(v)}</div>' for k, v in self.header.items())
        panels = {"live": self._live_html, "map": self._map_html, "response": self._response_html,
                  "levels": self._levels_html, "result": self._result_html, "log": self._log_html}
        sections = []
        for k, _ in self.TABS:
            try:
                body = panels[k]()
            except Exception as exc:  # never let a plotting problem stop the capture
                body = f'<p class="muted">({html.escape(type(exc).__name__)}: {html.escape(str(exc))})</p>'
            sections.append(f'<section class="panel" id="t-{k}">{body}</section>')
        buttons = "".join(f'<button type="button" data-t="{k}">{html.escape(n)}</button>' for k, n in self.TABS)
        names = ",".join(f'"{k}"' for k, _ in self.TABS)
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(self.title)}</title><style>
:root{{--bg:#fff;--fg:#1c1c1c;--muted:#666;--accent:#2a7ab9}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e8e8e8;--muted:#9aa0a6}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:16px}}
svg text{{fill:var(--fg)}} h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:15px;margin:16px 0 6px}} .muted{{color:var(--muted)}}
.head div{{margin:2px 0}} .head span{{display:inline-block;min-width:130px;color:var(--muted)}}
.head .wait{{font-weight:700;color:#d35400;font-size:15px}}
.bar{{height:10px;background:#8883;border-radius:5px;margin:8px 0;max-width:600px}}
.bar i{{display:block;height:100%;background:#3a9a4a;border-radius:5px;width:{100 * done / max(total, 1):.1f}%}}
table{{border-collapse:collapse}} td,th{{padding:3px 10px;text-align:left;border-bottom:1px solid #8883}}
.wrap{{overflow-x:auto}} .tabs{{display:flex;flex-wrap:wrap;gap:4px;margin:12px 0 10px;border-bottom:2px solid #8883}}
.tabs button{{background:none;border:0;border-bottom:3px solid transparent;color:var(--muted);font:inherit;padding:6px 14px;cursor:pointer;margin-bottom:-2px}}
.tabs button.on{{color:var(--fg);border-bottom-color:var(--accent);font-weight:600}}
.js .panel{{display:none}} .js .panel.on{{display:block}}
.imgs{{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:10px;align-items:flex-start}}
figure{{margin:0}} .im{{position:relative;width:320px}} .im img{{display:block;width:320px;height:auto;image-rendering:pixelated;background:#000}}
.im svg.ov{{position:absolute;left:0;top:0;width:100%;height:100%}} figcaption{{font-size:11px;color:var(--muted);max-width:320px}}
table.map td.c{{width:26px;height:18px;padding:0;text-align:center;font-size:10px;background:#8884;border:1px solid var(--bg)}}
table.map th{{font-size:10px;padding:0 4px}} table.map td.ok{{background:#3a9a4a;color:#fff}} table.map td.clip{{background:#e08a00;color:#fff}}
table.map td.sat{{background:#c0392b;color:#fff}} table.map td.fl{{outline:2px solid #2a7ab9;outline-offset:-2px}}
table.map td.lv{{box-shadow:inset 0 0 0 2px #f1c40f}} table.map td.now{{background:#e74c3c!important}}
.sw{{display:inline-block;width:14px;height:12px;margin:0 4px 0 12px;vertical-align:-1px;background:#8884}}
.sw.ok{{background:#3a9a4a}} .sw.clip{{background:#e08a00}} .sw.sat{{background:#c0392b}} .sw.fl{{outline:2px solid #2a7ab9;outline-offset:-2px}}
.sw.lv{{box-shadow:inset 0 0 0 2px #f1c40f}} .sw.now{{background:#e74c3c}} td.bad{{color:#c0392b;font-weight:700}}
svg.chart{{border:1px solid #8883;border-radius:4px;margin:6px 6px 6px 0}} pre.log{{font:12px ui-monospace,Consolas,monospace;white-space:pre-wrap;max-width:1100px}}
</style></head><body>
<h1>{html.escape(self.title)}</h1>
<div class="muted">{done}/{total} settings measured &middot; running {el // 3600}h{el // 60 % 60:02d}m &middot; updated {time.strftime('%H:%M:%S')}</div>
<div class="bar"><i></i></div><div class="head">{head}</div>
<div class="tabs">{buttons}<label class="muted" style="margin-left:auto;align-self:center"><input type="checkbox" id="auto" checked> auto-refresh</label></div>
{"".join(sections)}
<script>(function(){{var ids=[{names}],P="radcal:"+location.pathname+":",cur="live";
function get(k){{try{{var v=sessionStorage.getItem(P+k);if(v===null)v=localStorage.getItem(P+k);return v;}}catch(e){{return null;}}}}
function put(k,v){{try{{sessionStorage.setItem(P+k,v);}}catch(e){{}}try{{localStorage.setItem(P+k,v);}}catch(e){{}}}}
document.documentElement.classList.add("js");
function show(t){{if(ids.indexOf(t)<0)t="live";cur=t;
for(var i=0;i<ids.length;i++){{var on=ids[i]===t;document.getElementById("t-"+ids[i]).classList.toggle("on",on);
document.querySelector('.tabs button[data-t="'+ids[i]+'"]').classList.toggle("on",on);}}}}
show(get("tab")||(location.hash||"").slice(1));
var y0=parseFloat(get("y:"+cur));if(y0)window.scrollTo(0,y0);
window.addEventListener("scroll",function(){{put("y:"+cur,String(window.scrollY));}});
document.querySelectorAll(".tabs button").forEach(function(b){{b.onclick=function(){{
var t=b.getAttribute("data-t");put("tab",t);show(t);window.scrollTo(0,parseFloat(get("y:"+t))||0);sched();}};}});
var cb=document.getElementById("auto"),timer;cb.checked=get("auto")!=="0";
function sched(){{clearTimeout(timer);if(cb.checked)timer=setTimeout(function(){{location.reload();}},cur==="live"?1000:3000);}}
cb.onchange=function(){{put("auto",cb.checked?"1":"0");sched();}};sched();
}})();</script></body></html>"""

    def write(self, force: bool = False) -> None:
        """Rewrite the page (at most every 0.5 s unless forced). Never raises: the capture must not stop for it."""
        now = time.time()
        if not force and now - self._last < 0.5:
            return
        self._last = now
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(self.render(), encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass  # the browser may hold the file for a moment; the next update succeeds
