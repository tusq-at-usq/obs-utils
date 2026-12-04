"""The capture session.

A *level* is one physical set-up of the source: distance (port aperture -> datum on the camera), aperture
diameter, ND stack and field position. At each level the script:

1. surveys (finds an exposure where the source reads well, locates it, sizes the photometry aperture),
2. predicts every exposure x gain setting of the grid and captures each one that falls inside the signal
   window (so settings repeat across levels: those repeats tie the levels together in the fit),
3. re-measures one fixed *monitor* setting at the start, every few captures and at the end (lamp drift),
4. optionally asks you to cap the port and measures the background left in the aperture (stray light),
5. reports what is still missing and how much dimmer / brighter the next level should be.

Everything is appended to calibration_data/<name>/ so a rerun resumes.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import photometry as ph
from .source import band_radiance, disk_factor, fit_lamp, load_certificate, load_filter

HERE = Path(__file__).resolve().parent.parent

FLIGHT_SETTINGS = [  # (gain dB, exposure ms) read back in the KREPES3 filtered-camera flight data
    (36.0, 49.997347),
    (21.257600784301758, 49.997347),
    (34.235198974609375, 49.997347),
    (37.65869903564453, 49.997347),
]


@dataclass
class Settings:
    name: str = "radcal"
    camera_yaml: str = "../krepes3_filt_right.yaml"  # relative to the calibration folder
    data_root: str = "calibration_data"

    # --- the exposure x gain grid -------------------------------------------------------------------
    flight_settings: list = field(default_factory=lambda: list(FLIGHT_SETTINGS))
    gain_step_db: float = 3.0  # coarse grid: 0, 3, ... up to gain_max_db
    gain_max_db: float | None = None  # None = camera maximum
    dense_gain_step_db: float = 1.0  # dense gain axis at the flight exposure(s)
    exposure_min_ms: float = 0.1
    exposure_max_ms: float = 500.0
    exposures_per_decade: int = 4
    gains_db: list | None = None  # explicit coarse gains instead
    exposures_ms: list | None = None  # explicit coarse exposures instead

    # --- signal window (net peak of the source image, % of full scale) -------------------------------
    window_pct: tuple = (3.0, 80.0)
    target_pct: float = 35.0
    full_scale_dn: float | None = None  # None = from the pixel format (Mono12 -> 4095)
    sat_pixels: int = 3  # more aperture pixels than this at full scale = saturated
    max_zero_frac: float = 0.002  # more background pixels than this at 0 = black level clips the noise: run excluded

    # --- capture ------------------------------------------------------------------------------------
    frames: int = 10  # minimum kept frames per setting
    max_frames: int = 60  # more frames are taken (up to this) until the mean net sum reaches target_rel_sem
    target_rel_sem: float = 0.003  # 0.3 %: matters at high gain, where few photo-electrons make a 5 % FS signal
    discard: int = 2
    monitor_every: int = 15
    blocked_check: bool = True
    save_mean_crop: bool = True
    survey_start_ms: float = 1.0
    survey_max_ms: float = 200.0
    seed: int = 1

    # --- source -------------------------------------------------------------------------------------
    certificate: str = "lookups/LabSphere_CSTM_LR_2Z_4.txt"
    filter_csv: str | None = None
    filter_cwl_nm: float = 940.0
    filter_fwhm_nm: float = 10.0
    apertures_mm: list = field(default_factory=lambda: [25.4])
    nd_filters: list = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 2.0, 3.0, 4.0])
    pupil_offset_guess_mm: float = 40.0
    absolute_min_aperture_mm: float = 3.0  # smaller apertures (pinholes) are relative unless the level says abs=1
    min_bridges: int = 5  # the suggested next level keeps at least this many measured settings in its window
    levels_plan: list = field(default_factory=list)

    # --- modes --------------------------------------------------------------------------------------
    fake_camera: bool = False
    fake_truth: dict = field(default_factory=dict)
    scripted_inputs: list | None = None  # answers to the prompts, for unattended rehearsals and tests
    input_mode: str = "window"  # "window": a form per level (checked entries, no typing); "terminal": typed prompts
    run_analysis: bool = True
    progress_page: bool = True  # calibration_data/<name>/progress.html, rewritten as the session runs
    open_page: bool = True  # open it in the browser at the start


# ------------------------------------------------------------------------------------------------------
def build_grid(s: Settings, gain_range, exposure_range_ms) -> list[tuple[float, float]]:
    gmin, gmax = gain_range
    if s.gain_max_db is not None:
        gmax = min(gmax, s.gain_max_db)
    if s.gains_db is not None:
        gains = [g for g in s.gains_db if gmin <= g <= gmax]
    else:
        gains = list(np.arange(max(0.0, gmin), gmax + 1e-6, s.gain_step_db))
    if s.exposures_ms is not None:
        exps = list(s.exposures_ms)
    else:
        n = int(round(np.log10(s.exposure_max_ms / s.exposure_min_ms) * s.exposures_per_decade))
        exps = list(np.geomspace(s.exposure_min_ms, s.exposure_max_ms, n + 1))
    emin, emax = exposure_range_ms
    exps = [e for e in exps if emin <= e <= emax]
    grid = {(round(float(g), 4), round(float(e), 4)) for g in gains for e in exps}
    flight_exps = sorted({round(float(e), 4) for _, e in s.flight_settings})
    for e in flight_exps:
        for g in np.arange(max(0.0, gmin), gmax + 1e-6, s.dense_gain_step_db):
            grid.add((round(float(g), 4), e))
    for g, e in s.flight_settings:
        if gmin <= g <= gmax:
            grid.add((round(float(g), 4), round(float(e), 4)))
    return sorted(grid)


def key(g: float, t: float) -> str:
    return f"G{g:07.3f}_E{t:010.4f}"


# ------------------------------------------------------------------------------------------------------
class Store:
    RUN_FIELDS = [
        "run_id", "level_id", "kind", "setting", "gain_set", "exposure_set_ms", "gain_rb", "exposure_rb_ms",
        "t_start", "t_end", "n_frames", "net_mean", "net_std", "net_sem", "peak_mean", "peak_pct",
        "n_sat_max", "bg_mean", "bg_std", "bg_zero_frac", "n_ap", "temperature_c", "status",
    ]
    FRAME_FIELDS = ["run_id", "frame", "t", "net", "ap_sum", "bg_mean", "bg_std", "peak", "raw_max", "n_sat"]

    def __init__(self, folder: Path):
        self.folder = folder
        (folder / "crops").mkdir(parents=True, exist_ok=True)
        self.runs_csv = folder / "runs.csv"
        self.frames_csv = folder / "frames.csv"
        self.levels_jsonl = folder / "levels.jsonl"

    def runs(self) -> list[dict]:
        if not self.runs_csv.exists():
            return []
        with open(self.runs_csv, newline="") as f:
            return list(csv.DictReader(f))

    def levels(self) -> list[dict]:
        if not self.levels_jsonl.exists():
            return []
        return [json.loads(x) for x in self.levels_jsonl.read_text().splitlines() if x.strip()]

    def add_level(self, level: dict) -> None:
        with open(self.levels_jsonl, "a") as f:
            f.write(json.dumps(level) + "\n")

    def update_level(self, level: dict) -> None:
        lv = [level if x["level_id"] == level["level_id"] else x for x in self.levels()]
        self.levels_jsonl.write_text("".join(json.dumps(x) + "\n" for x in lv))

    def _append(self, path: Path, fields: list[str], rows: list[dict]) -> None:
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerows(rows)

    def add_run(self, run: dict, frames: list[dict]) -> None:
        self._append(self.frames_csv, self.FRAME_FIELDS, frames)
        self._append(self.runs_csv, self.RUN_FIELDS, [run])

    def next_run_id(self) -> int:
        r = self.runs()
        return 1 + max((int(x["run_id"]) for x in r), default=0)


# ------------------------------------------------------------------------------------------------------
class Session:
    def __init__(self, s: Settings, camera=None):
        self.s = s
        self.folder = HERE / s.data_root / s.name
        self.store = Store(self.folder)
        self.rng = np.random.default_rng(s.seed)
        self._answers = list(s.scripted_inputs) if s.scripted_inputs is not None else None
        cert = load_certificate(HERE / s.certificate)
        self.lamp = fit_lamp(cert)
        self.band = load_filter(HERE / s.filter_csv if s.filter_csv else None, s.filter_cwl_nm, s.filter_fwhm_nm)
        self.bandL = band_radiance(self.lamp, self.band)
        self.cam = camera
        self.log_path = self.folder / "session_log.txt"
        self.page = None  # the live progress page (radcal.progress.Progress), created in run()
        self._ap = None
        self.gui = None  # radcal.gui.Gui when input_mode == "window"
        self.advice = ""  # the last suggestion, shown in the level window

    # ------------------------------------------------------------------ io
    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        if self.page is not None:
            self.page.log(msg)
            self.page.write()

    def ask(self, prompt: str) -> str:
        if self.page is not None:
            first = next((ln.strip() for ln in prompt.splitlines() if ln.strip()), prompt)
            where = "the window" if self.gui is not None else "the terminal"
            self.page.set(**{"WAITING FOR YOU": first.rstrip(": ") + f" (answer in {where})"})
            self.page.write(force=True)
        if self._answers is not None:
            ans = self._answers.pop(0) if self._answers else "q"
            self.log(f"{prompt}{ans}   (scripted)")
        else:
            ans = input(prompt).strip()
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{prompt}{ans}\n")
        if self.page is not None:
            self.page.set(**{"WAITING FOR YOU": None})
            self.page.log(f"> {ans}")
            self.page.write(force=True)
        return ans

    # ------------------------------------------------------------------ camera helpers
    def open_camera(self):
        if self.cam is not None:
            return self.cam
        if self.s.fake_camera:
            from .camera import FakeCamera

            self.cam = FakeCamera(self.bandL.L_band, full_scale=self.s.full_scale_dn or 4095.0, **self.s.fake_truth)
        else:
            from .camera import AlviumCamera

            self.cam = AlviumCamera(HERE / self.s.camera_yaml, self.s.full_scale_dn)
        return self.cam

    def grab_at(self, g: float, t: float, n: int) -> tuple[float, float, list[np.ndarray]]:
        g_rb, t_rb = self.cam.set(g, t)
        for _ in range(self.s.discard):
            self.cam.grab()
        return g_rb, t_rb, [self.cam.grab() for _ in range(n)]

    # ------------------------------------------------------------------ level set-up prompt
    def parse_level(self, text: str, default: dict) -> dict:
        lv = dict(default)
        if "note=" in text:
            text, note = text.split("note=", 1)
            lv["note"] = note.strip()
        alias = {"d": "distance_mm", "distance": "distance_mm", "a": "aperture_mm", "aperture": "aperture_mm",
                 "nd": "nd", "pos": "pos", "position": "pos", "abs": "abs"}
        for tok in text.split():
            if "=" not in tok:
                raise ValueError(f"expected key=value, got {tok!r}")
            k, v = tok.split("=", 1)
            k = alias.get(k.lower())
            if k is None:
                raise ValueError(f"unknown key in {tok!r}: use d=, a=, nd=, pos=, abs=, note=")
            if k == "abs":
                if v.lower() not in ("0", "1", "yes", "no", "true", "false"):
                    raise ValueError("abs= takes 1 (sets the absolute scale) or 0 (relative only)")
                v = v.lower() in ("1", "yes", "true")
            lv[k] = v
        lv["distance_mm"] = float(lv["distance_mm"])
        lv["aperture_mm"] = float(lv["aperture_mm"])
        nd = str(lv.get("nd", "") or "").strip()
        nd = "" if nd.lower() in ("", "-", "0", "none") else nd
        lv["nd"] = nd

        def od(part):  # numeric parts are nominal ODs; any other label (e.g. 'window') counts 0
            try:
                return float(part)
            except ValueError:
                return 0.0

        lv["nd_od_nominal"] = float(sum(od(x) for x in nd.split("+"))) if nd else 0.0
        lv["pos"] = str(lv.get("pos", "centre") or "centre")
        if lv["distance_mm"] <= 0 or lv["aperture_mm"] <= 0:
            raise ValueError("distance and aperture must be > 0")
        return lv

    @staticmethod
    def describe(lv: dict) -> str:
        return f"d={lv['distance_mm']:g} a={lv['aperture_mm']:g} nd={lv.get('nd') or '-'} pos={lv.get('pos', 'centre')}"

    # ------------------------------------------------------------------ survey
    def survey(self, fs: float):
        s = self.s
        g = self.grid_gains[0]
        t = s.survey_start_ms
        tmin, tmax = self.cam.exposure_range_ms
        gmax = self.grid_gains[-1]
        lo, hi = 0.15, 0.85
        for _ in range(20):
            _, _, imgs = self.grab_at(g, t, 1)
            pk, nsat = ph.peak_of_frame(imgs[0], fs)
            frac = pk / fs
            if self.page is not None:
                self.page.show_frame(imgs[0], info={"phase": "survey (whole frame)", "gain dB": f"{g:.2f}",
                                                    "exposure ms": f"{t:.4g}", "source peak": f"{100 * frac:.1f} % FS",
                                                    "pixels at full scale": nsat})
                self.page.write()
            if nsat > 20 or frac > hi:
                if t <= tmin * 1.001 and g <= self.grid_gains[0]:
                    return None, "saturated at the shortest exposure and lowest gain: add attenuation (ND, smaller aperture or farther)"
                if g > self.grid_gains[0]:
                    g = self.grid_gains[0]
                else:
                    t = max(tmin, t / 8)
                continue
            if frac < lo:
                need = min(30.0, 0.45 / max(frac, 1e-4))
                if t * need <= s.survey_max_ms:
                    t *= need
                elif g < gmax:
                    rest = need * t / s.survey_max_ms
                    t = s.survey_max_ms
                    g = min(gmax, g + 20 * np.log10(rest))
                else:
                    return None, f"too dim even at {g:g} dB and {t:g} ms: remove attenuation, check the lamp and the lens cap"
                continue
            return (g, t), ""
        return None, "survey did not converge (unstable source?)"

    # ------------------------------------------------------------------ one capture
    def capture(self, level: dict, ap: ph.Aperture, box, masks, g: float, t: float, kind: str, fs: float) -> dict:
        s = self.s
        run_id = self.store.next_run_id()
        t0 = self.cam.now()
        g_rb, t_rb = self.cam.set(g, t)
        for _ in range(s.discard):
            self.cam.grab()
        y0, y1, x0, x1 = box
        frames, rows, acc = [], [], None
        i = 0
        if self.page is not None:
            self.page.measuring = key(g, t)
        while True:
            if i >= s.frames:
                net = np.array([p.net for p in frames])
                rel = net.std(ddof=1) / np.sqrt(net.size) / abs(net.mean()) if net.mean() else np.inf
                if kind == "BLOCKED" or i >= s.max_frames or rel <= s.target_rel_sem:
                    break
            img = self.cam.grab()
            crop = img[y0:y1, x0:x1]
            p = ph.measure(crop, masks[0], masks[1], fs)
            frames.append(p)
            rows.append(dict(run_id=run_id, frame=i, t=f"{self.cam.now():.3f}", net=f"{p.net:.3f}",
                             ap_sum=f"{p.ap_sum:.1f}", bg_mean=f"{p.bg_mean:.4f}", bg_std=f"{p.bg_std:.4f}",
                             peak=f"{p.peak:.2f}", raw_max=f"{p.raw_max:.0f}", n_sat=p.n_sat))
            acc = crop.astype(np.float64) if acc is None else acc + crop
            i += 1
            if self.page is not None:
                nets = [q.net for q in frames]
                sem = np.std(nets, ddof=1) / np.sqrt(len(nets)) / abs(np.mean(nets)) if len(nets) > 1 and np.mean(nets) else np.nan
                self.page.show_frame(img, self._ap, box, trace=nets, info={
                    "run": f"R{run_id:05d} {kind} (level {level['level_id']})", "gain dB": f"{g:.3f} (read back {g_rb:.3f})",
                    "exposure ms": f"{t:.4f} (read back {t_rb:.4f})", "frame": f"{i} (min {s.frames}, max {s.max_frames})",
                    "net (DN)": f"{p.net:.1f}", "mean net precision": f"{100 * sem:.2f} % (target {100 * s.target_rel_sem:.2f} %)",
                    "peak": f"{100 * p.peak / fs:.1f} % FS", "background": f"{p.bg_mean:.1f} DN, noise {p.bg_std:.1f} DN",
                    "background pixels at 0": f"{100 * p.bg_zero_frac:.2f} %", "aperture pixels at full scale": p.n_sat})
                self.page.write()
        net = np.array([p.net for p in frames])
        peak = float(np.mean([p.peak for p in frames]))
        n_sat = max(p.n_sat for p in frames)
        zero = float(np.mean([p.bg_zero_frac for p in frames]))
        lo, hi = s.window_pct
        if n_sat > s.sat_pixels:
            status = "saturated"
        elif zero > s.max_zero_frac:
            status = "clipped"
        elif kind != "BLOCKED" and 100 * peak / fs < lo / 2:
            status = "low"
        else:
            status = "ok"
        if s.save_mean_crop:
            np.save(self.folder / "crops" / f"R{run_id:05d}.npy", (acc / len(frames)).astype(np.float32))
        run = dict(
            run_id=run_id, level_id=level["level_id"], kind=kind, setting=key(g, t), gain_set=g, exposure_set_ms=t,
            gain_rb=round(g_rb, 5), exposure_rb_ms=round(t_rb, 6), t_start=f"{t0:.3f}", t_end=f"{self.cam.now():.3f}",
            n_frames=len(frames), net_mean=f"{net.mean():.3f}", net_std=f"{net.std(ddof=1):.3f}",
            net_sem=f"{net.std(ddof=1) / np.sqrt(len(net)):.3f}", peak_mean=f"{peak:.2f}",
            peak_pct=f"{100 * peak / fs:.2f}", n_sat_max=n_sat,
            bg_mean=f"{np.mean([p.bg_mean for p in frames]):.3f}", bg_std=f"{np.mean([p.bg_std for p in frames]):.3f}",
            bg_zero_frac=f"{zero:.5f}", n_ap=frames[0].n_ap, temperature_c=f"{self.cam.temperature():.2f}", status=status,
        )
        self.store.add_run(run, rows)
        if self.page is not None:
            self.page.measuring = None
            self.page.run_done()
        return run

    # ------------------------------------------------------------------ the level
    def run_level(self, level: dict, fs: float) -> dict | None:
        s = self.s
        res, why = self.survey(fs)
        if res is None:
            self.log(f"  survey failed: {why}")
            return None
        g0, t0 = res
        _, _, imgs = self.grab_at(g0, t0, 3)
        mean_img = np.mean(imgs, axis=0)
        try:
            ap = ph.design_aperture(mean_img)
        except RuntimeError as exc:
            self.log(f"  {exc}")
            return None
        box = ap.crop_box(mean_img.shape)
        masks = ap.masks(box)
        self._ap = ap
        if self.page is not None:
            self.page.set(phase=f"capturing level {level['level_id']}")
            self.page.show_frame(mean_img, ap, box, info={"phase": "source located", "centre": f"{ap.cx:.1f}, {ap.cy:.1f}",
                                                         "aperture radius px": f"{ap.r_ap:.1f}",
                                                         "annulus px": f"{ap.r_in:.1f} - {ap.r_out:.1f}"})
            self.page.write(force=True)
        np.save(self.folder / "crops" / f"L{level['level_id']:03d}_survey_full.npy", mean_img.astype(np.float32))
        y0, y1, x0, x1 = box
        p = ph.measure(mean_img[y0:y1, x0:x1], *masks, fs)
        rate = p.peak / (t0 * 10 ** (g0 / 20))  # net peak DN per ms per linear gain
        level.update(aperture=ap.to_dict(), frame_shape=list(mean_img.shape), survey_gain=g0, survey_exposure_ms=t0,
                     peak_rate=rate, net_rate=p.net / (t0 * 10 ** (g0 / 20)), t_start=self.cam.now())
        self.store.update_level(level)
        self.log(f"  source at x={ap.cx:.1f} y={ap.cy:.1f}; aperture r={ap.r_ap:.1f} px, annulus {ap.r_in:.1f}-{ap.r_out:.1f} px")
        edge = min(ap.cx, ap.cy, mean_img.shape[1] - ap.cx, mean_img.shape[0] - ap.cy)
        if edge < 0.25 * min(mean_img.shape):
            self.log("  note: the source is far from the frame centre (fine for a field-position level)")

        lo, hi = s.window_pct
        corr = [1.0]

        def pred_pct(st):
            return 100 * rate * np.median(corr) * st[1] * 10 ** (st[0] / 20) / fs

        valid = [st for st in self.grid if lo <= pred_pct(st) <= hi]
        if not valid:
            self.log("  no grid setting falls inside the window at this level")
            return level
        # monitor: lowest gain, closest to the target signal
        gmin_valid = min(st[0] for st in valid)
        monitor = min((st for st in valid if st[0] == gmin_valid), key=lambda st: abs(np.log(pred_pct(st) / s.target_pct)))
        order = [valid[i] for i in self.rng.permutation(len(valid)) if valid[i] != monitor]
        level["monitor"] = list(monitor)
        self.store.update_level(level)
        if self.page is not None:
            self.page.level_valid = {key(*st) for st in valid}
        n_flight = sum(1 for st in valid if st in self.flight_keys)
        self.log(f"  {len(valid)} settings in the {lo:g}-{hi:g} % window here ({n_flight} flight settings); "
                 f"monitor G{monitor[0]:g} dB / {monitor[1]:g} ms")

        def do(st, kind):
            if kind == "LIGHT" and (not lo <= pred_pct(st) <= hi or key(*st) in self.clipped):
                return None
            r = self.capture(level, ap, box, masks, st[0], st[1], kind, fs)
            pp = float(r["peak_pct"])
            if r["status"] == "ok" and pp > 2 * lo:
                corr.append(pp / (100 * rate * st[1] * 10 ** (st[0] / 20) / fs))
            if r["status"] == "ok":
                self.counts[key(*st)] = self.counts.get(key(*st), 0) + 1
            elif r["status"] == "clipped":
                self.clipped.add(key(*st))
            self.log(f"  R{int(r['run_id']):05d} {kind:7s} G{st[0]:6.2f} dB  {st[1]:9.4f} ms  "
                     f"peak {pp:5.1f} %  net {float(r['net_mean']):12.1f} +- {float(r['net_sem']):.1f}  {r['status']}")
            return r

        try:
            do(monitor, "MONITOR")
            for i, st in enumerate(order, 1):
                do(st, "LIGHT")
                if s.monitor_every and i % s.monitor_every == 0:
                    do(monitor, "MONITOR")
            do(monitor, "MONITOR")
        except KeyboardInterrupt:
            self.log("  interrupted: this level's data so far are kept")
        level["t_end"] = self.cam.now()
        level["gain_correction"] = float(np.median(corr))
        self.store.update_level(level)

        if s.blocked_check:
            txt = ("Blocked check: put the black cover over the SPHERE PORT (lamp stays on; do not touch the "
                   "camera, the lens cap stays OFF). It measures stray light left in the aperture.")
            if self.gui is not None:
                self.log("  " + txt)
                if self.page is not None:
                    self.page.set(**{"WAITING FOR YOU": "blocked check: cap the sphere port (answer in the window)"})
                    self.page.write(force=True)
                go = self.gui.confirm("Blocked check", txt, "Port is capped: capture", "Skip")
                if self.page is not None:
                    self.page.set(**{"WAITING FOR YOU": None})
                a = "" if go else "s"
            else:
                a = self.ask("  " + txt + " Enter = capture, s = skip: ")
            if a.lower() != "s":
                if hasattr(self.cam, "scene"):
                    self.cam.scene["blocked"] = True
                done = [st for st in valid if self.counts.get(key(*st))]
                worst = max(done, key=lambda st: (st[0] + 20 * np.log10(st[1]))) if done else monitor
                for st in {monitor, worst}:
                    r = self.capture(level, ap, box, masks, st[0], st[1], "BLOCKED", fs)
                    lit = [x for x in self.store.runs() if x["level_id"] == str(level["level_id"])
                           and x["setting"] == key(*st) and x["kind"] != "BLOCKED" and x["status"] == "ok"]
                    ref = np.mean([float(x["net_mean"]) for x in lit]) if lit else float("nan")
                    self.log(f"  blocked G{st[0]:g} dB {st[1]:g} ms: net {float(r['net_mean']):.1f} DN "
                             f"= {100 * float(r['net_mean']) / ref:+.3f} % of the lit signal")
                if hasattr(self.cam, "scene"):
                    self.cam.scene["blocked"] = False
                self.log("  -> uncap the port before the next level")
        level["pred_rate"] = rate * float(np.median(corr))
        if self.page is not None:
            self.page.level_valid = set()
            self.page.set(phase=f"level {level['level_id']} done")
        return level

    # ------------------------------------------------------------------ what next
    def suggest(self, level: dict, fs: float) -> dict | None:
        s = self.s
        remaining = [st for st in self.grid if not self.counts.get(key(*st)) and key(*st) not in self.clipped]
        if self.clipped:
            self.log(f"  {len(self.clipped)} settings are unusable (black level clips the noise): not counted below")
        flight_left = [st for st in remaining if st in self.flight_keys]
        self.log(f"\n  coverage: {len(self.grid) - len(remaining)}/{len(self.grid)} settings measured; "
                 f"flight settings left: {len(flight_left)}/{len(self.flight_keys)}")
        if not remaining or (not flight_left and len(remaining) <= max(2, 0.02 * len(self.grid))):
            # done (a corner setting or two may be out of the source's reach: not worth more levels)
            if remaining:
                self.log("  not reached (left out): " + ", ".join(f"{g:g} dB / {t:g} ms" for g, t in remaining))
            # finish with a repeat of a no-ND open-port distance (whole-session drift check), then q
            levels = self.store.levels()
            last = levels[-1] if levels else level
            dimmed = any(lv.get("nd") or not lv.get("absolute") for lv in levels[:-1])
            if last.get("absolute") and dimmed:
                msg = ("SESSION COMPLETE: every reachable setting is measured and the final drift check is done. "
                       "Finish the session (q, or 'Finish session' in the window).")
                self.advice = msg
                self.log("\n  " + msg)
                if self.page is not None:
                    self.page.set(**{"next level": msg})
                return None
            sweep = [lv["distance_mm"] for lv in levels if lv.get("absolute")]
            d_rep = 2000.0 if 2000.0 in sweep else (float(np.median(sweep)) if sweep else 2000.0)
            msg = (f"All reachable settings are measured. LAST STEP: back to the open port, no ND, d = {d_rep:g} mm "
                   "(a repeat of an earlier level: the whole-session drift check), then finish.")
            self.advice = msg
            self.log("\n  " + msg)
            if self.page is not None:
                self.page.set(**{"next level": msg})
            return dict(distance_mm=d_rep, aperture_mm=s.apertures_mm[0], nd="", pos="centre")
        if "pred_rate" not in level:
            return None
        lo, hi = s.window_pct
        pred = np.array([100 * level["pred_rate"] * st[1] * 10 ** (st[0] / 20) / fs for st in remaining])
        # settings already measured (at any level) that this level reads well: candidates for bridges
        done = [st for st in self.grid if self.counts.get(key(*st))]
        pb = np.array([100 * level["pred_rate"] * st[1] * 10 ** (st[0] / 20) / fs for st in done])
        lc = np.log10(pred / s.target_pct)
        best = None  # (enough bridges, n missing covered, -|logF|, logF, bridges)
        for f in np.arange(np.floor(lc.min() * 20) / 20, lc.max() + 0.05, 0.05):
            n = int(((pred / 10**f >= lo) & (pred / 10**f <= hi)).sum())
            # a bridge must sit comfortably inside the window at BOTH levels (the prediction is not exact)
            nb = int(((pb / 10**f >= 1.5 * lo) & (pb / 10**f <= hi / 1.25)).sum())
            cand = (nb >= s.min_bridges, n if nb >= s.min_bridges else nb, -abs(f), f, nb)
            if n > 0 and (best is None or cand[:3] > best[:3]):
                best = cand
        if best is None:
            return None
        F, best_n, n_bridge = 10 ** best[3], int(((pred / 10 ** best[3] >= lo) & (pred / 10 ** best[3] <= hi)).sum()), best[4]
        word = "dimmer" if F > 1 else "brighter"
        self.log(f"  next: one level {F if F > 1 else 1 / F:.3g}x {word} (OD {np.log10(F):+.2f}) covers {best_n} of the "
                 f"{len(remaining)} missing settings and keeps {n_bridge} measured ones in common"
                 + ("" if n_bridge >= s.min_bridges else
                    f"  (fewer than {s.min_bridges}: go in smaller steps or the levels will not tie together)"))
        x = level["distance_mm"] + s.pupil_offset_guess_mm
        new_d = np.sqrt(F) * x - s.pupil_offset_guess_mm
        opts = []
        if new_d > 0:
            opts.append(f"move to d = {new_d:.0f} mm")
        od_cur = level.get("nd_od_nominal", 0.0)
        for a2 in s.apertures_mm:  # another aperture, at the distance that gives the same step
            if a2 == level["aperture_mm"]:
                continue
            # E ~ a^2 10^-OD / x^2: keep the ND, or take it off (nominal OD: approximate, the fit measures it)
            for keep_nd in ((True, False) if od_cur > 0 else (True,)):
                gain = 1.0 if keep_nd else 10**od_cur
                d2 = x * (a2 / level["aperture_mm"]) * np.sqrt(F * gain) - s.pupil_offset_guess_mm
                if d2 > 0:
                    what = "same ND" if keep_nd or not od_cur else "ND off (approx.: nominal OD)"
                    opts.append(f"aperture {a2:g} mm at d = {d2:.0f} mm, {what}")
        od_now = level.get("nd_od_nominal", 0.0)
        od_want = od_now + np.log10(F)
        if od_want > 0.05:
            opts.append(f"ND stack of about OD {od_want:.1f} nominal (OD at 940 nm is lower than the label; the fit measures it)")
        elif od_now > 0:
            opts.append("remove the ND")
        self.log("  options: " + ("; ".join(opts) if opts else "none: change two things at once"))
        self.advice = (f"Covers {best_n} missing settings, {n_bridge} shared with earlier levels. Equivalent options "
                       "(pick what the room allows): " + ("; ".join(opts) if opts else "change two things at once"))
        if self.page is not None:
            self.page.set(**{"next level": f"{best_n} missing settings fit a level {F if F > 1 else 1 / F:.3g}x {word} "
                                           f"({n_bridge} shared with earlier levels): "
                                           + ("; ".join(opts) if opts else "change two things at once")})
        if remaining and F < 1 and not opts:
            self.log("  the missing settings may simply be too dark for this source (lowest gain x shortest exposures)")
        return dict(level, distance_mm=round(float(max(new_d, 100.0)), 0))

    # ------------------------------------------------------------------ black level
    def black_level_check(self) -> list[dict]:
        """Background level and noise against gain. If the noise reaches 0 DN the black level clips it, the
        background mean is biased and those settings are unusable, here AND in the flight frames."""
        gains = sorted({self.grid_gains[0], self.grid_gains[-1], *(round(g, 4) for g, _ in self.s.flight_settings)})
        t = float(np.median([e for _, e in self.s.flight_settings]))
        out = []
        self.log(f"black-level check ({t:g} ms): gain dB, background median DN, noise DN, fraction of pixels at 0")
        for g in gains:
            _, _, imgs = self.grab_at(g, t, 1)
            x = imgs[0].astype(np.float64)
            p16, p50, p84 = np.percentile(x, [16, 50, 84])
            z = float(np.mean(x <= 0))
            out.append(dict(gain_db=g, median=p50, noise=p84 - p50, zero_frac=z))
            flag = "   <-- CLIPPED: noise reaches 0 DN" if z > self.s.max_zero_frac else ""
            self.log(f"   {g:7.3f}  {p50:8.1f}  {p84 - p50:7.1f}  {z:.4f}{flag}")
        if any(o["zero_frac"] > self.s.max_zero_frac for o in out):
            self.log("WARNING: the black level clips the noise at some gains. Runs at those gains will be marked\n"
                     "  'clipped' and left out. Check the flight frames for the same pile-up at 0: if they have it,\n"
                     "  their background (and so the photometry) is biased whatever this calibration says.")
        return out

    # ------------------------------------------------------------------ main
    def run(self) -> int:
        s = self.s
        self.folder.mkdir(parents=True, exist_ok=True)
        cam = self.open_camera()
        with cam:
            fs = float(s.full_scale_dn or cam.full_scale)
            self.grid = build_grid(s, cam.gain_range, cam.exposure_range_ms)
            self.grid_gains = sorted({g for g, _ in self.grid})
            self.flight_keys = {(round(float(g), 4), round(float(e), 4)) for g, e in s.flight_settings}
            if s.progress_page:
                from .progress import Progress

                self.page = Progress(self.folder, self.store, self.grid, self.flight_keys, fs, self.bandL.L_band,
                                     f"KREPES3 filtered camera: radiometric calibration ({s.name})", key,
                                     s.pupil_offset_guess_mm)
                self.page.set(camera=cam.name, phase="black-level check")
                self.page.write(force=True)
                if s.open_page and self._answers is None:
                    import webbrowser

                    webbrowser.open(self.page.path.resolve().as_uri())
                    print(f"progress page: {self.page.path}")
            if s.input_mode == "window" and self._answers is None:
                try:
                    from .gui import Gui, available

                    if available():
                        self.gui = Gui()
                    else:
                        print("no display: typed prompts in the terminal instead of the input window")
                except ImportError as exc:
                    print(f"input window unavailable ({exc}): typed prompts in the terminal instead")
            black = self.black_level_check()
            if self.page is not None:
                self.page.black = black
            meta = dict(settings=asdict(s), camera=cam.info(), full_scale=fs, grid=self.grid, black_level_check=black,
                        lamp=dict(T=self.lamp.temperature_k, rms_pct=self.lamp.rms_pct, certificate=self.lamp.certificate.path),
                        band=asdict(self.bandL), filter=self.band.description, started=time.strftime("%Y-%m-%d %H:%M:%S"))
            sess_json = self.folder / "session.json"
            if sess_json.exists():
                old = json.loads(sess_json.read_text())
                meta["previous_starts"] = old.get("previous_starts", []) + [old.get("started")]
            sess_json.write_text(json.dumps(meta, indent=1, default=str))

            self.counts: dict[str, int] = {}
            self.clipped: set[str] = set()  # settings where the black level clips the noise: never usable
            for r in self.store.runs():
                if r["kind"] in ("LIGHT", "MONITOR") and r["status"] == "ok":
                    self.counts[r["setting"]] = self.counts.get(r["setting"], 0) + 1
                elif r["status"] == "clipped":
                    self.clipped.add(r["setting"])
            levels = self.store.levels()

            self.log(f"\n=== KREPES3 filtered camera radiometric calibration: {self.folder}")
            self.log(f"camera {cam.name}; full scale {fs:g} DN; {len(self.grid)} settings in the grid "
                     f"({len(self.grid_gains)} gains, {len({e for _, e in self.grid})} exposures)")
            self.log(f"lamp: greybody T={self.lamp.temperature_k:.0f} K fits the certificate to {self.lamp.rms_pct:.2f} % rms; "
                     f"band-weighted L = {self.bandL.L_band:.4g} W m-2 sr-1 nm-1 ({self.band.description})")
            if levels:
                self.log(f"resuming: {len(levels)} levels and {len(self.counts)} settings already measured")
            self.log("Checklist: lamp on at its certificate current and warmed up (>= 30 min); room lights off;\n"
                     "  iris taped as flown; focused ONCE on the source at ~4 m, focus taped, never touched again;\n"
                     "  distance: laser meter's back edge on the lens-cap face -> white label beside the hole, mean of\n"
                     "  2-3 readings, same meter setting all session (the pupil offset is fitted); LENS CAP OFF before\n"
                     "  capturing. Ctrl+C ends a level early.")

            default = levels[-1] if levels else dict(distance_mm=1500.0, aperture_mm=s.apertures_mm[0], nd="", pos="centre")
            for k in ("level_id", "aperture", "monitor", "t_start", "t_end"):
                default.pop(k, None)
            n_new = 0
            while True:
                plan_idx = len(levels)
                if plan_idx < len(s.levels_plan):
                    default = {**default, **s.levels_plan[plan_idx]}
                prompt = (f"\nLevel {len(levels) + 1}: set up the source and enter it "
                          f"[{self.describe(self.parse_level('', default))}]\n"
                          "  1. place the source (mark the floor), on axis;  2. lens cap ON, laser distance (2-3 readings);\n"
                          "  3. LENS CAP OFF, port uncapped, ND / pinhole as entered;  4. enter it:\n"
                          "  (Enter = as shown; or e.g. 'd=2000 a=0.7 nd=1.0+0.3 pos=centre note=...'; q = finish): ")
                if self.gui is not None:
                    n = len(levels) + 1
                    self.log(f"\nLevel {n}: fill in the window (suggested: {self.describe(self.parse_level('', default))})")
                    if self.page is not None:
                        self.page.set(**{"WAITING FOR YOU": f"set up level {n} and fill in the Level {n} window"})
                        self.page.write(force=True)
                    positions = sorted({str(x.get("pos", "centre")) for x in levels} | {"centre", "corner"})
                    lv = self.gui.level(n, self.parse_level("", default), self.advice, s, positions, self.parse_level)
                    if self.page is not None:
                        self.page.set(**{"WAITING FOR YOU": None})
                    if lv is None:
                        self.log("  finished from the window")
                        break
                    self.advice = ""
                else:
                    try:
                        ans = self.ask(prompt)
                    except (KeyboardInterrupt, EOFError):
                        ans = "q"
                    if ans.lower() in ("q", "quit", "exit"):
                        break
                    try:
                        lv = self.parse_level(ans, default)
                    except ValueError as exc:
                        self.log(f"  {exc}")
                        continue
                lv["level_id"] = 1 + max((x["level_id"] for x in levels), default=0)
                # absolute = sets the absolute scale: no ND, on axis, and an aperture whose area is known well
                # (a small pinhole's area is uncertain by several %: by default it is fitted, like an ND)
                big = lv["aperture_mm"] >= s.absolute_min_aperture_mm
                lv["absolute"] = (not lv["nd"]) and lv["pos"] == "centre" and bool(lv.pop("abs", big))
                self.store.add_level(lv)
                if hasattr(cam, "scene"):
                    cam.scene.update(distance_mm=lv["distance_mm"], aperture_mm=lv["aperture_mm"],
                                     nd_od=lv["nd_od_nominal"], pos=lv["pos"])
                self.log(f"--- level {lv['level_id']}: {self.describe(lv)}")
                if self.page is not None:
                    self.page.set(level=f"{lv['level_id']}: {self.describe(lv)}" + (" (absolute)" if lv["absolute"] else ""),
                                  phase=f"survey, level {lv['level_id']}", **{"next level": None})
                done = self.run_level(lv, fs)
                levels = self.store.levels()
                n_new += 1
                default = {k: v for k, v in lv.items() if k in ("distance_mm", "aperture_mm", "nd", "pos")}
                if done is not None:
                    sug = self.suggest(done, fs)
                    if sug is not None and plan_idx + 1 >= len(s.levels_plan):
                        default = {k: v for k, v in sug.items() if k in ("distance_mm", "aperture_mm", "nd", "pos")}

        if self.page is not None:
            self.page.set(phase="session ended", level=None)
        self.log(f"\nsession ended: {len(levels)} levels, {len(self.counts)} settings measured. "
                 f"Data in {self.folder}")
        return 0


def run(s: Settings, camera=None) -> int:
    sess = Session(s, camera)
    rc = sess.run()
    if s.run_analysis:
        from .fit import analyse

        try:
            analyse(HERE / s.data_root / s.name)
            msg = "analysis written: see the Result tab"
        except Exception as exc:
            msg = f"analysis failed: {exc}"
            print(msg)
        if sess.page is not None:
            sess.page.set(phase=msg)
            sess.page.write(force=True)
    return rc
