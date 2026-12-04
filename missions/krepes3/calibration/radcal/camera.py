"""Camera access for the calibration: the real Alvium through obs_cameras (same class, yaml and settings
path as the flight script cam_filter_right.py), and a simulated camera to rehearse the session.

Both expose: set(gain_db, exposure_ms) -> (gain read-back, exposure read-back ms), grab() -> 2-D array,
limits, full_scale, temperature(), info(), now().
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

from .source import disk_factor

FULL_SCALE = {
    "Mono8": 255,
    "Mono10": 1023,
    "Mono10p": 1023,
    "Mono12": 4095,
    "Mono12p": 4095,
    "Mono12Packed": 4095,
    "Mono14": 16383,
    "Mono16": 65535,
}

# features read into session.json so the calibration can be matched to the flight configuration
_INFO_FEATURES = (
    "DeviceModelName", "DeviceSerialNumber", "DeviceFirmwareVersion", "PixelFormat", "SensorBitDepth",
    "BinningHorizontal", "BinningVertical", "BinningHorizontalMode", "BinningVerticalMode", "BinningMode",
    "Width", "Height", "OffsetX", "OffsetY", "BlackLevel", "Gamma", "GainAuto", "ExposureAuto",
    "ReverseX", "ReverseY", "DeviceTemperature", "SensorPixelSize",
)


class AlviumCamera:
    """The flight camera, opened exactly as cam_filter_right.py opens it, with auto exposure / gain forced off."""

    def __init__(self, yaml_path: str | Path, full_scale: float | None = None):
        from obs_cameras.alvium import Alvium811
        from obs_utils.config import apply_camera_settings, load_camera_config

        self.yaml_path = Path(yaml_path)
        if not self.yaml_path.exists():
            raise FileNotFoundError(self.yaml_path)
        self.config = load_camera_config(self.yaml_path)
        self.cam = Alvium811()
        apply_camera_settings(self.cam, self.config)
        self._fs_override = full_scale
        self.name = f"Alvium811 {self.config.get('camera_id')}"

    def __enter__(self):
        self.cam.__enter__()
        for feat in ("ExposureAuto", "GainAuto"):
            f = getattr(self.cam._vmbcam, feat, None)
            if f is not None:
                try:
                    f.set("Off")
                except Exception as exc:  # pragma: no cover - hardware
                    warnings.warn(f"could not set {feat}=Off ({exc}); check it is off in Vimba X")
        return self

    def __exit__(self, *exc):
        self.cam.__exit__(*exc)

    @property
    def gain_range(self) -> tuple[float, float]:
        lo, hi = self.cam._limits["gain"]
        return float(lo), float(hi)

    @property
    def exposure_range_ms(self) -> tuple[float, float]:
        lo, hi = self.cam._limits["exposure"]  # us
        return float(lo) / 1e3, float(hi) / 1e3

    @property
    def full_scale(self) -> float:
        if self._fs_override:
            return float(self._fs_override)
        return float(FULL_SCALE.get(str(self.cam.pixel_format), 4095))

    def set(self, gain_db: float, exposure_ms: float) -> tuple[float, float]:
        self.cam.set_gain(float(gain_db))
        self.cam.set_exposure(float(exposure_ms))
        return float(self.cam.gain), float(self.cam.exposure)

    def grab(self) -> np.ndarray:
        px = self.cam.get_frame().pixels
        return np.array(px).squeeze()

    def temperature(self) -> float:
        try:
            return float(self.cam._vmbcam.DeviceTemperature.get())
        except Exception:
            return float("nan")

    def info(self) -> dict:
        out = {"class": "Alvium811", "yaml": str(self.yaml_path), "yaml_settings": dict(self.config)}
        for feat in _INFO_FEATURES:
            f = getattr(self.cam._vmbcam, feat, None)
            if f is None:
                continue
            try:
                v = f.get()
                out[feat] = v if isinstance(v, (int, float, str, bool)) else str(v)
            except Exception:
                pass
        out["pixel_format_applied"] = str(self.cam.pixel_format)
        out["limits"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.cam._limits.items()}
        return out

    @staticmethod
    def now() -> float:
        return time.time()


class FakeCamera:
    """Simulated camera + source for rehearsing the session and testing the analysis.

    Truth (recoverable by the analysis): count rate `resp` DN/ms per W m^-2 nm^-1 at 0 dB, pupil `delta_mm`
    behind the distance datum, an exposure offset, a gain law slightly off nominal, ND filters weaker than
    their label at 940 nm, vignetting off centre and a slow lamp drift.
    """

    def __init__(self, L_band: float, shape=(400, 400), full_scale=4095.0, seed=0, **truth):
        self.L_band = L_band
        self.shape = shape
        self.full_scale = float(full_scale)
        self.rng = np.random.default_rng(seed)
        self.truth = dict(
            resp=1.1e9, delta_mm=38.0, t0_ms=0.012, nd_factor=0.88, vignette=0.95, drift_per_hour=-0.004,
            black=10.0, read_noise=2.0, dn_per_e=0.25, gain_ripple=0.03,
            pinhole_diam_factor=1.02,  # apertures < 3 mm: real diameter / entered diameter
        )
        self.truth.update(truth)
        self.gain_range = (0.0, 48.0)
        self.exposure_range_ms = (0.03, 2000.0)
        self.name = "FakeCamera"
        self._g, self._t = 0.0, 1.0
        self._clock = 1.8e9
        self._t_start = self._clock
        self.scene = dict(distance_mm=1000.0, aperture_mm=25.4, nd_od=0.0, pos="centre", blocked=False)
        hot = self.rng.integers(0, min(shape), size=(15, 2))
        self._hot = (hot[:, 0], hot[:, 1])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def gain_lin(self, g: float) -> float:
        return 10 ** (g / 20) * (1 + self.truth["gain_ripple"] * np.tanh((g - 30.0) / 10.0))

    def set(self, gain_db, exposure_ms):
        self._g = float(np.clip(round(gain_db, 1), *self.gain_range))
        self._t = float(np.clip(round(exposure_ms * 1000) / 1000, *self.exposure_range_ms))
        return self._g, self._t

    def irradiance(self) -> float:
        s, tr = self.scene, self.truth
        a = s["aperture_mm"] * (tr["pinhole_diam_factor"] if s["aperture_mm"] < 3 else 1.0)
        E = self.L_band * float(disk_factor(a, s["distance_mm"] + tr["delta_mm"]))
        E *= 10 ** (-tr["nd_factor"] * s["nd_od"])
        if s["pos"] != "centre":
            E *= tr["vignette"]
        hours = (self._clock - self._t_start) / 3600
        return E * (1 + tr["drift_per_hour"] * hours)

    def grab(self) -> np.ndarray:
        tr, s = self.truth, self.scene
        self._clock += max(self._t, 20.0) / 1000 + 0.02
        h, w = self.shape
        glin = self.gain_lin(self._g)
        N = 0.0 if s["blocked"] else tr["resp"] * self.irradiance() * (self._t + tr["t0_ms"]) * glin
        sigma = 2.0 + 6000.0 / s["distance_mm"]
        cx, cy = (w / 2 + 3.3, h / 2 - 2.1) if s["pos"] == "centre" else (w / 2 + 40, h / 2 + 35)
        yy, xx = np.indices(self.shape)
        psf = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma**2) / (2 * np.pi * sigma**2)
        sig = N * psf + 0.0004 * self._t * glin  # signal + a small dark current
        var = sig * tr["dn_per_e"] * glin + (tr["read_noise"] * max(1.0, glin / 4)) ** 2
        img = tr["black"] + sig + self.rng.normal(size=self.shape) * np.sqrt(var)
        img[self._hot] += 50 * self._t * glin
        return np.clip(np.round(img), 0, self.full_scale).astype(np.uint16)

    def temperature(self) -> float:
        return 35.0

    def info(self) -> dict:
        return {"class": "FakeCamera", "truth": self.truth, "shape": list(self.shape)}

    def now(self) -> float:
        return self._clock
