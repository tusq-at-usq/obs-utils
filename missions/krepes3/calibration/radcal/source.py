"""Reference source: lamp certificate, the filter band, and the irradiance a lit aperture gives at the lens.

Units everywhere: wavelength nm, spectral radiance W m^-2 sr^-1 nm^-1, spectral irradiance W m^-2 nm^-1,
lengths mm.

The source is the integrating sphere port (certified spectral radiance L) with a circular aperture of
diameter D in front of it. A Lambertian disk of radiance L and radius a, seen on axis from a distance x,
gives the irradiance

    E = pi L a^2 / (a^2 + x^2)

(exact on axis; no small-source approximation needed). x is measured to the lens entrance pupil.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_BOLTZMANN = 1.380649e-23

# certificate unit strings -> factor to W m^-2 sr^-1 nm^-1 (1 mW/cm^2 = 10 W/m^2; per um -> per nm is /1000)
_UNIT_FACTORS = {
    "mw/cm2-sr-mum": 1e-2,
    "mw/cm2-sr-um": 1e-2,
    "w/m2-sr-nm": 1.0,
    "w/m2-sr-um": 1e-3,
}


@dataclass
class Certificate:
    wavelength_nm: np.ndarray
    radiance: np.ndarray  # W m^-2 sr^-1 nm^-1
    header: list[str]
    path: str


def load_certificate(path: str | Path) -> Certificate:
    """Two-column certificate (wavelength in um or nm, radiance in the units named in the header)."""
    path = Path(path)
    header: list[str] = []
    wl: list[float] = []
    rad: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.replace(",", " ").split()
        try:
            w, r = float(parts[0]), float(parts[1])
        except (IndexError, ValueError):
            if line.strip():
                header.append(line.strip())
            continue
        wl.append(w * 1000.0 if w < 10.0 else w)
        rad.append(r)
    units = None
    for line in header:
        m = re.search(r"\(([^)]*)\)\s*$", line)
        if m and "radiance" in line.lower():
            units = m.group(1).strip().lower().replace(" ", "")
    if units not in _UNIT_FACTORS:
        raise ValueError(f"unrecognised radiance units {units!r} in {path}; add them to _UNIT_FACTORS")
    order = np.argsort(wl)
    return Certificate(np.asarray(wl)[order], np.asarray(rad)[order] * _UNIT_FACTORS[units], header, str(path))


def planck(wavelength_nm, temperature_k: float) -> np.ndarray:
    lam = np.asarray(wavelength_nm, float) * 1e-9
    x = H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * temperature_k)
    return 2 * H_PLANCK * C_LIGHT**2 / lam**5 / np.expm1(x) * 1e-9  # W m^-2 sr^-1 nm^-1


@dataclass
class LampModel:
    """Greybody fitted to the certificate near the band: ln L = ln B(T) + c0 + c1 (lambda - ref)/100."""

    temperature_k: float
    c0: float
    c1: float
    ref_nm: float
    fit_range_nm: tuple[float, float]
    rms_pct: float
    certificate: Certificate

    def radiance(self, wavelength_nm) -> np.ndarray:
        w = np.asarray(wavelength_nm, float)
        return planck(w, self.temperature_k) * np.exp(self.c0 + self.c1 * (w - self.ref_nm) / 100.0)

    def interpolated(self, wavelength_nm) -> np.ndarray:
        """Log-linear interpolation between certificate points, for comparison with the model."""
        c = self.certificate
        return np.exp(np.interp(wavelength_nm, c.wavelength_nm, np.log(c.radiance)))


def fit_lamp(cert: Certificate, fit_range_nm=(600.0, 1300.0), ref_nm: float = 940.0) -> LampModel:
    sel = (cert.wavelength_nm >= fit_range_nm[0]) & (cert.wavelength_nm <= fit_range_nm[1])
    w, L = cert.wavelength_nm[sel], cert.radiance[sel]
    if w.size < 4:
        raise ValueError(f"need at least 4 certificate points in {fit_range_nm} nm, found {w.size}")
    X = np.column_stack([np.ones_like(w), (w - ref_nm) / 100.0])

    def solve(T):
        y = np.log(L) - np.log(planck(w, T))
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        return float(np.sqrt(np.mean(res**2))), coef

    temps = np.arange(1500.0, 4000.0, 5.0)
    rms = np.array([solve(T)[0] for T in temps])
    i = int(np.argmin(rms))
    fine = np.arange(temps[max(i - 1, 0)], temps[min(i + 1, temps.size - 1)], 0.1)
    best = min(fine, key=lambda T: solve(T)[0])
    r, coef = solve(best)
    return LampModel(float(best), float(coef[0]), float(coef[1]), ref_nm, tuple(fit_range_nm), 100 * r, cert)


@dataclass
class FilterBand:
    wavelength_nm: np.ndarray
    transmission: np.ndarray  # normalised to peak 1
    description: str

    @property
    def equivalent_width_nm(self) -> float:
        return float(np.trapezoid(self.transmission, self.wavelength_nm))

    @property
    def centroid_nm(self) -> float:
        return float(np.trapezoid(self.transmission * self.wavelength_nm, self.wavelength_nm) / self.equivalent_width_nm)


def load_filter(csv_path: str | Path | None, cwl_nm: float = 940.0, fwhm_nm: float = 10.0) -> FilterBand:
    """Measured filter curve (two numeric columns: nm, transmission in % or fraction), or a nominal Gaussian."""
    if csv_path is None:
        sigma = fwhm_nm / (2 * np.sqrt(2 * np.log(2)))
        w = np.linspace(cwl_nm - 6 * sigma, cwl_nm + 6 * sigma, 1201)
        t = np.exp(-0.5 * ((w - cwl_nm) / sigma) ** 2)
        return FilterBand(w, t, f"nominal Gaussian CWL {cwl_nm} nm FWHM {fwhm_nm} nm")
    rows = []
    for line in Path(csv_path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = re.split(r"[,\t; ]+", line.strip())
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (IndexError, ValueError):
            continue
    a = np.array(sorted(rows))
    if a.shape[0] < 5:
        raise ValueError(f"could not read a filter curve from {csv_path}")
    w, t = a[:, 0], np.clip(a[:, 1], 0, None)
    t = t / t.max()
    keep = t > 1e-4  # drop the far out-of-band floor (blocking-region noise would bias the integrals)
    lo, hi = np.argmax(keep), len(keep) - np.argmax(keep[::-1])
    return FilterBand(w[lo:hi], t[lo:hi], f"measured curve {Path(csv_path).name}")


@dataclass
class BandRadiance:
    L_band: float  # band-weighted spectral radiance  integral(L T) / integral(T)   W m^-2 sr^-1 nm^-1
    L_phi: float  # filter-weighted radiance  integral(L T) dlambda                    W m^-2 sr^-1
    L_centre_interp: float  # certificate log-interpolated at the band centroid, for comparison
    equivalent_width_nm: float
    centroid_nm: float


def band_radiance(lamp: LampModel, band: FilterBand) -> BandRadiance:
    L = lamp.radiance(band.wavelength_nm)
    num = float(np.trapezoid(L * band.transmission, band.wavelength_nm))
    W = band.equivalent_width_nm
    return BandRadiance(num / W, num, float(lamp.interpolated(band.centroid_nm)), W, band.centroid_nm)


def disk_factor(aperture_diam_mm, distance_mm):
    """E / L for a Lambertian disk on axis (sr): pi a^2 / (a^2 + x^2)."""
    a = np.asarray(aperture_diam_mm, float) / 2.0
    x = np.asarray(distance_mm, float)
    return np.pi * a**2 / (a**2 + x**2)
