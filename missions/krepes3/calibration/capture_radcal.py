"""Absolute radiometric calibration capture for the KREPES3 filtered camera (Alvium 811, FBH940-10).
Edit the SETTINGS below, then run from the obs-utils root:

    uv run missions/krepes3/calibration/capture_radcal.py

The camera is opened exactly as cam_filter_right.py opens it (krepes3_filt_right.yaml: Mono12, 2x2 sum
binning), with auto exposure and gain off. Close the flight viewer first. See README.md for the set-up.

Each *level* is one source set-up (distance, aperture, ND, field position). A window asks for it (checklist,
2-3 laser readings, aperture from a list, ND filters ticked; it warns if the set-up's brightness is not what was
suggested), then the script surveys, captures every grid setting that reads inside the signal window there,
re-measures a monitor setting for lamp drift, asks you to cap the SPHERE PORT for a background check, and
suggests what to change next. Ctrl+C ends a level early (its data are kept); 'Finish session' in the window
ends the session; rerun to resume.
Progress page: calibration_data/<name>/progress.html (opens in the browser).
The analysis runs at the end (or: uv run missions/krepes3/calibration/analyze_radcal.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from radcal.session import Settings, run  # noqa: E402

# The open sphere port is the large aperture that sets the absolute scale. MEASURE its inner diameter at the
# narrowest opening (calipers; 0.05 mm on 50 mm = 0.2 % in area) and enter it here.
PORT_DIAMETER_MM = None
PINHOLE_DIAMETER_MM = 0.7  # Thorlabs precision pinhole (nominal; a microscope value can be applied at analysis time)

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
    # Aperture DIAMETERS (mm): the open port sets the absolute scale. The pinhole is below absolute_min_aperture_mm
    # (3 mm), so its levels are relative, like an ND: its real area is fitted from shared settings (reported as
    # 'effective aperture'). A microscope diameter can be applied later in analyze_radcal.py, no recapture needed.
    apertures_mm=[PORT_DIAMETER_MM or 0.0, PINHOLE_DIAMETER_MM],
    nd_filters=[0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 2.0, 3.0, 4.0],
    pupil_offset_guess_mm=40.0,                # only used for suggestions / if a single distance is measured

    # Planned first levels (prompted one by one; Enter accepts, or type changes). The distance sweep with no ND
    # gives the absolute scale and the pupil position; after it the script suggests what to change.
    # Distances: laser meter's back edge on the lens-cap face (the camera datum) -> white label on the sphere face
    # beside the port (for pinhole levels: on the pinhole plate beside the hole). The datum's offset from the entrance
    # pupil is fitted. Same meter reference setting all session; cap OFF to capture.
    # A 2" port at 1.5 m still fits the frame (focus at ~4 m); for a bigger port start at ~2.5 m.
    # Order: start close (the largest blob: check it fits), then NOT monotonic, so a slow lamp drift cannot mimic
    # the distance trend (and bias the pupil fit); end far, where the ND levels for the flight gains happen anyway.
    # Finish the whole session by repeating one no-ND distance (e.g. d=2000): a whole-session drift check.
    levels_plan=[
        dict(distance_mm=d, aperture_mm=PORT_DIAMETER_MM or 0.0, nd="", pos="centre")
        for d in (1500, 3000, 2000, 4000, 2500)
    ],

    # --- input: "window" (a form per level, no typing) or "terminal" (typed prompts, e.g. over ssh)
    input_mode="window",

    # --- rehearsal without the camera
    fake_camera=False,
)

if __name__ == "__main__":
    if not PORT_DIAMETER_MM and not SETTINGS.fake_camera:
        raise SystemExit("Set PORT_DIAMETER_MM at the top of capture_radcal.py: the MEASURED inner diameter of the "
                         "sphere port (it sets the absolute scale).")
    if not PORT_DIAMETER_MM:  # fake-camera rehearsal only: a MADE-UP port size, not your sphere's
        SIMULATED_PORT_MM = 50.8
        SETTINGS.apertures_mm[0] = SIMULATED_PORT_MM
        for lv in SETTINGS.levels_plan:
            lv["aperture_mm"] = SIMULATED_PORT_MM
    raise SystemExit(run(SETTINGS))
