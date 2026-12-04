# KREPES3 filtered camera: absolute radiometric calibration

Camera: Alvium 811 `DEV_1AB22C050B18`, 50 mm lens, Thorlabs FBH940-10 (940 nm, 10 nm FWHM). It runs in the
flight configuration [`krepes3_filt_right.yaml`](../krepes3_filt_right.yaml): Mono12, 2x2 **sum** binning.

Source: the Labsphere integrating sphere (certificate [`lookups/LabSphere_CSTM_LR_2Z_4.txt`](lookups/LabSphere_CSTM_LR_2Z_4.txt),
spectral radiance, calibrated in 2011), with a circular aperture plate on its port.

The result gives, for every exposure x gain setting, the counts per second from an **unresolved** source per
unit spectral irradiance at the camera:

```
C(g, t)   [DN s^-1 per W m^-2 nm^-1]
E_940 = net_DN / (C(g, t) * t)          band-averaged spectral irradiance at the lens, W m^-2 nm^-1
```

`net_DN` is the sum over the whole image of the source, minus the local background. The calibration does
the same photometry on the source image.

> **The aircraft window is not included.** E is the irradiance at the camera, inside the cabin. To get the
> irradiance outside, divide by the window transmittance at 940 nm at the flight viewing angle. See
> "Aircraft window" below for a way to measure it with this set-up.

## Why a point source, and where to measure the distance

The re-entry target is unresolved. What matters is the total flux the lens collects, and that equals
irradiance x pupil area x transmission. The sphere port, stopped down by an aperture of diameter D and seen
from a distance x, is a small Lambertian disk. Its irradiance on axis is exact:

```
E = pi * L_band * (D/2)^2 / ((D/2)^2 + x^2)
```

This method does not need the focal length, the pixel size or the f-number. It also does not need the
focus, because the total flux in a defocused blob is the same as in a sharp one.

**What x is.** x is the distance from the aperture plate to the lens's **entrance pupil**. It is not the
distance to the filter, the lens front or the sensor. The entrance pupil is the image of the iris seen from
the front, somewhere inside the lens, and its position is not known well enough to measure to.

- Measure every distance from the **aperture plate to the front face of the filter**, the most convenient
  datum. Use a tape or a laser rangefinder along the axis, to about ±2 mm.
- Take the sweep at several distances. The analysis fits the offset `delta`, which is how far the pupil
  sits behind the filter face, from how the signal falls with distance. This matters: a 20 mm error in
  where the pupil is gives a 2 % error at 2 m.
- On the simulated camera the fit recovers the offset to about ±2 mm. With only one distance it falls back
  to `pupil_offset_guess_mm`, and the result is then only as good as that guess.

**What distances.** The distance has to satisfy two things:

- *Far enough* that the defocused source image, together with a background annulus around it, fits in the
  frame. The lens stays at infinity focus. At 1 m a 25 mm aperture images to about 1.3 mm, plus a defocus
  blur of f²/(N·x), which is about 1.8 mm at f/1.4. That is roughly 550 binned pixels across the
  1424-pixel frame, which is tight. 1.5 m and beyond is comfortable. At closer range use a smaller aperture.
- *A spread of distances*, so the pupil offset is well determined. Lab distances are fine: no need for tens
  of metres.

**Suggested sweep:** 1.5, 2.0, 2.5, 3.0 and 4.0 m, with no ND and the source on axis. This is the default
`levels_plan`.

## Set-up checklist

1. **Lens exactly as flown.** The iris (f-number) matters most: tape the iris ring. Leave the focus at the
   flight setting.
   - Refocusing is allowed physically, since the flux is independent of focus, but it moves the entrance
     pupil by a few mm. If you refocus, do it once, before the distance sweep, and never between distances.
2. **Filter as flown**, at the same tilt. Its passband shifts with incidence angle.
3. **Lamp** at its certificate current and warmed up for at least 30 minutes.
4. **Aperture plate:**
   - black on both faces, flush on the port, smaller than the port;
   - **measure its diameter** (0.02 mm on 25.4 mm is 0.16 % in area), and enter what you measured, not the
     nominal value.
5. **Stray light:** lights off, black cloth on the bench and the walls behind the source, and a baffle
   between the sphere body and the camera if possible. The blocked-port check measures what is left.
6. **Alignment:** point the camera at the aperture so the image lands where the target sat in the flight
   frames, normally the centre.
   - For off-axis targets, add levels with `pos=<name>` (the camera turned so the image falls there). The
     analysis reports their response relative to the centre (vignetting).
7. **Camera configuration:** the script uses the flight yaml and forces auto exposure and auto gain off.
   - Do not change BlackLevel or any other camera setting from the flight values. The script records them in
     `session.json`.
   - Close the flight viewer first.

## Running

From the obs-utils root, on the acquisition PC:

```bash
uv run missions/krepes3/calibration/capture_radcal.py     # edit SETTINGS at the top first
uv run missions/krepes3/calibration/analyze_radcal.py     # runs automatically at the end too
```

**Rehearsal.** Set `fake_camera=True` in `capture_radcal.py` to rehearse the whole session on a simulated
camera. The tests run it end to end and check that the fit recovers the simulated truth:
`uv run pytest missions/krepes3/calibration/tests`.

**What happens:**

1. **Black-level check.** One frame at the lowest gain, the flight gains and the highest gain. If the noise
   reaches 0 DN, the black level is clipping it and the background mean is biased. Those settings are
   marked `clipped` and left out. **Check the flight frames for the same pile-up at 0:** if they have it,
   their photometry is biased whatever this calibration says.
2. **The levels.** For each level the script asks for its set-up. Press Enter to accept the plan, or type
   changes, for example `d=2000 a=10 nd=1.0+0.3 pos=centre note=...`. Then it:
   - surveys (finds a readable exposure, locates the source, sizes the aperture and the annulus);
   - captures every grid setting predicted to read 3-80 % of full scale at the source peak, in random
     order, with a monitor setting re-measured for lamp drift;
   - takes frames until the summed signal reaches 0.3 % precision (10 to 60 frames);
   - asks you to cap the port for the blocked check;
   - prints what is still missing, with options to reach it (distance, aperture or ND).
3. **The grid.** Gains 0 dB to the camera maximum in 3 dB steps, against exposures 0.1-500 ms at 4 per
   decade. Added to that:
   - a dense 1 dB gain axis at the flight exposure, 49.997 ms;
   - the four flight settings themselves: 36.0, 21.26, 34.24 and 37.66 dB at 49.997 ms.

   Settings measured at more than one level tie the levels together.
4. **Interrupting and resuming.** Ctrl+C ends a level early and keeps its data. `q` at the prompt ends the
   session. Rerunning with the same `name` resumes.

**Reaching the flight gains.** The sphere is far brighter than the target. At 36 dB and 50 ms you need
about 3-4 OD less light than at 0 dB and 1 ms. The script suggests how to get there: farther, a smaller
aperture, or ND. Absorptive ND filters are not calibrated at 940 nm, and their real OD there is usually below
the label. That does not matter, because the fit measures each level's attenuation from the shared settings.
Only the no-ND, on-axis levels set the absolute scale.

## Output (`calibration_data/<name>/analysis/`)

- `radcal_product.json`: C for every measured setting, a separable model for settings in between, the
  flight settings, the pupil offset, the uncertainty budget and the camera configuration.
- `settings_table.csv`, `levels_table.csv`: the per-level table has the fitted transmission against the
  geometry: 1 for the absolute levels, the real OD at 940 nm for ND levels, vignetting for off-axis levels.
- `summary.txt`, `analysis.png`. The plot has four panels:
  - the gain law;
  - the inverse-square residuals;
  - the lamp drift;
  - residuals against signal level, which is the linearity check.

## Applying it to flight frames

```python
import numpy as np
from radcal.product import RadCal
from radcal import photometry as ph

cal = RadCal.load("calibration_data/radcal_2026-12/analysis/radcal_product.json")
img = np.load(frame_path)                      # flight .npy, Mono12, 2x2 sum binned
ap = ph.Aperture(cx, cy, r_ap, r_in, r_out)    # around the target; r_ap must enclose ALL its flux
box = ap.crop_box(img.shape)
p = ph.measure(img[box[0]:box[1], box[2]:box[3]], *ap.masks(box), 4095)
E = cal.spectral_irradiance(p.net, gain_db, exposure_ms)   # read-back gain / exposure from metadata_log.csv
E_outside = E / T_window_940
```

## Uncertainty (k = 1) and what is not included

- **Lamp certificate:** an input, 2 % by default. The certificate is from 2011: recertify the sphere, or
  add an allowance for aging.
- **Lamp spectral model at 940 nm: 2.6 %.** This is the difference between a smooth greybody through the
  certificate and straight interpolation between its 900 and 1050 nm points. Both neighbours sit about 1 %
  below the smooth curve. A spectroradiometer reading of the sphere near 940 nm would remove this term.
- **Aperture area:** 2 x the diameter uncertainty.
- **Statistical:** the fit, distances and pupil offset, typically 0.2-1 %. It is larger at high gain,
  where a few-% full-scale signal is only a few hundred photo-electrons.
- **Spectral shape of the target:** C is per *band-averaged* spectral irradiance and is valid for a target
  spectrum smooth across the 10 nm band.
  - For line emission use `filter_weighted_irradiance`, which is the integral of E(λ)·T(λ), together with a
    **measured** filter curve (`filter_csv`). The default is a nominal Gaussian.
  - The quantum-efficiency slope across 10 nm is neglected.
- **Aircraft window: not included.**
  - To measure it with this set-up, put a spare pane, or the window itself, between the source and the
    camera at the flight angle.
  - Enter that level as `nd=window` at the same distance as a no-window level. The level table then gives
    its transmission.
  - Coatings, angle and polarisation all matter, so measure at the real angle.
- **Same camera configuration as the flight:** binning, pixel format, black level, iris and temperature
  range. The temperature is logged for every run.
