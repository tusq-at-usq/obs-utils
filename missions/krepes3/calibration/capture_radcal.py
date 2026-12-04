"""Absolute radiometric calibration capture for the KREPES3 filtered camera (Alvium 811, FBH940-10).
Edit the SETTINGS below, then run from the obs-utils root:

    uv run missions/krepes3/calibration/capture_radcal.py

The camera is opened exactly as cam_filter_right.py opens it (krepes3_filt_right.yaml: Mono12, 2x2 sum
binning), with auto exposure and gain off. Close the flight viewer first. See README.md for the set-up.

Each *level* is one source set-up (distance, aperture, ND, field position). The script prompts for it,
surveys, captures every grid setting that reads inside the window there, re-measures a monitor setting for
lamp drift, optionally asks you to cap the port for a background check, and says what to change next.
Ctrl+C ends a level early (its data are kept); 'q' at the prompt ends the session; rerun to resume.
The analysis runs at the end (or: uv run missions/krepes3/calibration/analyze_radcal.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from radcal.session import Settings, run  # noqa: E402

SETTINGS = Settings(
    name="radcal_2026-12",                    # folder under calibration/calibration_data/; same name = resume
    camera_yaml="../krepes3_filt_right.yaml",  # the flight configuration

    # --- exposure x gain grid. The flight settings below are always included, plus a dense gain axis
    # (dense_gain_step_db) at the flight exposure, plus a coarse grid over the whole range.
    # flight_settings=[(36.0, 49.997347), (21.2576, 49.997347), (34.2352, 49.997347), (37.6587, 49.997347)],
    gain_step_db=3.0,                          # coarse grid 0, 3, ... dB
    gain_max_db=None,                          # None = the camera's maximum
    dense_gain_step_db=1.0,
    exposure_min_ms=0.1,
    exposure_max_ms=500.0,
    exposures_per_decade=4,

    # --- signal window: net peak of the source image, % of full scale (Mono12 = 4095 DN)
    window_pct=(3.0, 80.0),
    target_pct=35.0,

    # --- capture
    frames=10,
    discard=2,
    monitor_every=15,                          # lamp-drift monitor every N captures (and first / last)
    blocked_check=True,                        # cap the port after each level: background left in the aperture

    # --- the source
    certificate="lookups/LabSphere_CSTM_LR_2Z_4.txt",   # sphere radiance certificate (2011)
    filter_csv=None,                           # measured FBH940-10 curve (nm, %T) if you have it; None = nominal
    apertures_mm=[25.4],                       # aperture plates you have (MEASURE the one you use)
    nd_filters=[0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 2.0, 3.0, 4.0],
    distance_range_mm=(800.0, 5000.0),         # what the lab allows (aperture plate -> filter front face)
    pupil_offset_guess_mm=40.0,                # only used for suggestions / if a single distance is measured

    # Planned first levels (prompted one by one; Enter accepts, or type changes). The distance sweep with no ND
    # gives the absolute scale and the pupil position; after it the script suggests what to change.
    # Distances: aperture plate -> FRONT FACE OF THE FILTER. With a 25 mm aperture at infinity focus, 1.5 m+ keeps
    # the blob and its background annulus inside the frame; go closer only with a smaller aperture.
    levels_plan=[
        dict(distance_mm=1500, aperture_mm=25.4, nd="", pos="centre"),
        dict(distance_mm=2000, aperture_mm=25.4, nd="", pos="centre"),
        dict(distance_mm=2500, aperture_mm=25.4, nd="", pos="centre"),
        dict(distance_mm=3000, aperture_mm=25.4, nd="", pos="centre"),
        dict(distance_mm=4000, aperture_mm=25.4, nd="", pos="centre"),
    ],

    # --- rehearsal without the camera
    fake_camera=False,
)

if __name__ == "__main__":
    raise SystemExit(run(SETTINGS))
