"""Point-source photometry: find the source image, size an aperture from its profile, and measure
(sum in the aperture) - (pixels x the sigma-clipped mean of a surrounding annulus) per frame.

The local annulus removes the black level, the dark signal and any smooth stray light in every frame,
so no capped darks are needed for the measurement itself (the blocked-port check in the session tests
that assumption). Use the same kind of photometry on the flight frames: the calibration is for the
TOTAL flux of an unresolved source, so the flight aperture must also enclose all of it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def box_smooth(img: np.ndarray, k: int) -> np.ndarray:
    """k x k moving average (k odd), same shape, edges shrink-wrapped. numpy only."""
    if k <= 1:
        return img.astype(np.float64)
    r = k // 2
    a = np.pad(img.astype(np.float64), r, mode="edge")
    c = a.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def background_mean(x: np.ndarray, nsig: float = 6.0) -> tuple[float, float, float]:
    """Mean of the annulus with only the upper tail clipped (hot pixels, a stray star). No lower clip and
    no MAD: if the black level is low, the noise piles up at 0 and a symmetric clip would bias the mean.
    Returns (mean, std, fraction of pixels at 0)."""
    x = np.asarray(x, np.float64).ravel()
    p50, p84 = np.percentile(x, [50, 84])
    v = x[x <= p50 + nsig * max(p84 - p50, 1.0)]
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, float(np.mean(x <= 0))


@dataclass
class Aperture:
    cx: float
    cy: float
    r_ap: float
    r_in: float
    r_out: float

    def to_dict(self) -> dict:
        return {k: round(float(v), 2) for k, v in asdict(self).items()}

    def crop_box(self, shape: tuple[int, int], pad: int = 3) -> tuple[int, int, int, int]:
        """(y0, y1, x0, x1) covering the outer annulus, clipped to the frame."""
        h, w = shape
        r = int(np.ceil(self.r_out)) + pad
        y0, y1 = max(0, int(self.cy) - r), min(h, int(self.cy) + r + 1)
        x0, x1 = max(0, int(self.cx) - r), min(w, int(self.cx) + r + 1)
        return y0, y1, x0, x1

    def masks(self, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        y0, y1, x0, x1 = box
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - self.cx, yy - self.cy)
        return rr <= self.r_ap, (rr >= self.r_in) & (rr <= self.r_out)


def locate(img: np.ndarray, smooth: int = 5) -> tuple[float, float, float, float]:
    """Centroid (x, y), half-max radius (px) and smoothed net peak of the brightest compact source."""
    sm = box_smooth(img, smooth)
    sm -= np.median(sm)
    iy, ix = np.unravel_index(int(np.argmax(sm)), sm.shape)
    peak = float(sm[iy, ix])
    if peak <= 0:
        raise RuntimeError("no source found (frame is flat)")
    yy, xx = np.indices(sm.shape)
    cx, cy, r_half = float(ix), float(iy), 0.0
    lim = 0.25 * min(sm.shape)
    for _ in range(4):
        m = (sm > 0.5 * peak) & (np.hypot(xx - cx, yy - cy) < lim)
        if m.sum() < 1:
            break
        wts = sm[m]
        cx, cy = float((xx[m] * wts).sum() / wts.sum()), float((yy[m] * wts).sum() / wts.sum())
        r_half = float(np.sqrt(m.sum() / np.pi))
        lim = 2.5 * r_half + 8
    return cx, cy, r_half, peak


def radial_profile(img: np.ndarray, cx: float, cy: float, rmax: float) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - cx, yy - cy)
    sel = rr <= rmax
    ri = rr[sel].astype(int)
    sums = np.bincount(ri, weights=img[sel].astype(np.float64))
    counts = np.bincount(ri)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = sums / counts
    return np.arange(prof.size), prof


def design_aperture(
    img: np.ndarray,
    edge_frac: float = 0.005,
    grow: float = 1.25,
    min_pad_px: float = 4.0,
    annulus_area_factor: float = 3.0,
) -> Aperture:
    """Aperture from the radial profile of a (mean) frame of the source.

    The edge is where the azimuthal mean falls below edge_frac of the core level and stays there; the
    aperture is grow x that edge + min_pad_px (so a small shift or a focus change does not lose flux), the
    annulus starts a gap outside it and has annulus_area_factor x the aperture's area where the frame allows.
    """
    cx, cy, r_half, _ = locate(img)
    h, w = img.shape
    room = min(cx, cy, w - 1 - cx, h - 1 - cy)
    _, prof = radial_profile(img, cx, cy, room)
    tail = prof[int(0.8 * room) :]
    bg = float(np.nanmedian(tail)) if tail.size else float(np.nanmedian(img))
    net = prof - bg
    core = float(np.nanmax(net[: max(2, int(r_half) + 1)]))
    below = net < edge_frac * core
    r_edge = None
    start = max(1, int(r_half))
    for r in range(start, len(below) - 5):
        if below[r : r + 5].all():
            r_edge = r
            break
    if r_edge is None:
        raise RuntimeError(
            f"the source's profile does not fall to {edge_frac:.1%} of its peak inside the frame "
            f"(centre {cx:.0f},{cy:.0f}, room {room:.0f} px): centre the source or reduce defocus"
        )
    r_ap = grow * r_edge + min_pad_px
    r_in = r_ap + max(4.0, 0.1 * r_ap)
    for factor in (annulus_area_factor, 2.0, 1.0, 0.5):
        r_out = float(np.sqrt(r_in**2 + factor * r_ap**2))
        if r_out <= room:
            return Aperture(cx, cy, r_ap, r_in, r_out)
    raise RuntimeError(
        f"aperture r={r_ap:.0f} px plus a background annulus does not fit around the source at "
        f"({cx:.0f},{cy:.0f}); centre the source in the frame"
    )


@dataclass
class FramePhot:
    net: float  # DN, background-subtracted sum in the aperture
    ap_sum: float
    n_ap: int
    bg_mean: float  # DN / px
    bg_std: float
    peak: float  # 99.9th percentile of (aperture pixels - bg): robust to hot pixels
    raw_max: float
    n_sat: int  # aperture pixels at full scale
    bg_zero_frac: float  # annulus pixels reading 0: the black level is clipping the noise


def measure(crop: np.ndarray, ap_mask: np.ndarray, an_mask: np.ndarray, full_scale: float) -> FramePhot:
    a = crop[ap_mask].astype(np.float64)
    bg, bs, z = background_mean(crop[an_mask])
    return FramePhot(
        net=float(a.sum() - a.size * bg),
        ap_sum=float(a.sum()),
        n_ap=int(a.size),
        bg_mean=bg,
        bg_std=bs,
        peak=float(np.percentile(a, 99.9) - bg),
        raw_max=float(a.max()),
        n_sat=int((a >= full_scale).sum()),
        bg_zero_frac=z,
    )


def peak_of_frame(img: np.ndarray, full_scale: float) -> tuple[float, int]:
    """Quick look for the survey: 3x3-smoothed net peak (DN, ignores single hot pixels) and the number of
    pixels at full scale."""
    sm = box_smooth(img, 3)
    return float(sm.max() - np.median(sm)), int((img >= full_scale).sum())
