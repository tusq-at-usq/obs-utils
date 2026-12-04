"""The calibration product and how to apply it.

    C(g, t)  [DN s^-1 per W m^-2 nm^-1]: net counts per second of exposure, summed over the whole image of
             an unresolved source, per unit band-averaged spectral irradiance at the camera's entrance pupil.

    E_lambda = net_DN / (C(g, t) * t_s)                 W m^-2 nm^-1   (band average through the filter)
    Phi      = E_lambda * W_eq = integral E(l) T(l) dl  W m^-2         (T normalised to its peak)

net_DN is aperture-minus-annulus photometry of one frame (same method as the calibration), g the gain read
back in dB, t the exposure read back in ms. E is at the camera, i.e. INSIDE the aircraft window: divide by
the window transmittance at 940 nm (at the flight incidence angle) to get the irradiance outside.

C(g, t) comes from the setting measured directly when there is one (gain within 0.06 dB, exposure within
0.1 %), otherwise from the separable model ln C = alpha(gain) + beta(exposure), interpolated linearly in dB
and in ln t.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RadCal:
    data: dict

    @classmethod
    def load(cls, path: str | Path) -> "RadCal":
        return cls(json.loads(Path(path).read_text()))

    # ---------------------------------------------------------------- responsivity
    def _measured(self, gain_db: float, exposure_ms: float):
        best = None
        for row in self.data["settings"]:
            if abs(row["gain_rb_db"] - gain_db) <= 0.06 and abs(row["exposure_rb_ms"] / exposure_ms - 1) <= 1e-3:
                if best is None or row["rel_unc_stat"] < best["rel_unc_stat"]:
                    best = row
        return best

    def model_ln_c(self, gain_db: float, exposure_ms: float) -> tuple[float, bool]:
        m = self.data["separable_model"]
        g, a = np.array(m["gains_db"]), np.array(m["alpha"])
        t, b = np.array(m["exposures_ms"]), np.array(m["beta"])
        inside = g[0] - 1e-6 <= gain_db <= g[-1] + 1e-6 and t[0] * 0.999 <= exposure_ms <= t[-1] * 1.001
        alpha = np.interp(gain_db, g, a, left=np.nan, right=np.nan)
        beta = np.interp(np.log(exposure_ms), np.log(t), b, left=np.nan, right=np.nan)
        return float(m["kappa_offset"] + alpha + beta), inside

    def responsivity(self, gain_db: float, exposure_ms: float) -> dict:
        """C in DN s^-1 / (W m^-2 nm^-1), its relative uncertainty (total, k=1) and where it came from."""
        sys = self.data["uncertainty"]["systematic_rel"]
        row = self._measured(gain_db, exposure_ms)
        if row is not None:
            c, stat, src = row["C"], row["rel_unc_stat"], "measured"
        else:
            lnc, inside = self.model_ln_c(gain_db, exposure_ms)
            if not inside or not np.isfinite(lnc):
                raise ValueError(f"G={gain_db} dB, t={exposure_ms} ms is outside the calibrated map")
            c, stat, src = float(np.exp(lnc)), self.data["separable_model"]["rms_rel"], "model"
        return dict(C=c, rel_unc=float(np.hypot(stat, sys)), rel_unc_stat=stat, source=src)

    # ---------------------------------------------------------------- conversions
    def spectral_irradiance(self, net_dn, gain_db: float, exposure_ms: float):
        """Band-averaged spectral irradiance at the entrance pupil, W m^-2 nm^-1 (inside the window)."""
        r = self.responsivity(gain_db, exposure_ms)
        return np.asarray(net_dn, float) / (r["C"] * exposure_ms / 1000.0)

    def filter_weighted_irradiance(self, net_dn, gain_db: float, exposure_ms: float):
        """integral E(l) T(l) dl with T normalised to peak 1, W m^-2 (inside the window)."""
        return self.spectral_irradiance(net_dn, gain_db, exposure_ms) * self.data["source"]["equivalent_width_nm"]
