"""Analyse a capture session and write the calibration product. Edit the inputs, then run:

    uv run missions/krepes3/calibration/analyze_radcal.py

Writes <session>/analysis/: radcal_product.json (load it with radcal.product.RadCal), settings_table.csv,
levels_table.csv, summary.txt and analysis.png. Rerunning only reanalyses: nothing is recaptured.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from radcal.fit import analyse  # noqa: E402

SESSION = HERE / "calibration_data" / "radcal_2026-12"

# uncertainty inputs (k = 1)
CERT_UNC_PCT = 2.0             # lamp certificate at 940 nm. The certificate is from 2011: recertify, or add aging.
DISTANCE_UNC_MM = 2.0          # repeatability of each distance reading
DELTA_FIXED_MM = None          # None = fit the entrance-pupil offset (needs >= 2 distances); a number holds it

# Apertures, keyed by the diameter ENTERED at capture (mm).
# The pinhole's levels are relative by default: the fit measures its real area against the port and reports it
# as 'effective aperture' in summary.txt. Once the pinhole has been measured under a microscope:
#   - put the measured diameter here (it replaces the nominal value for those levels), and compare it with the
#     fitted effective aperture: agreement checks the port diameter, the port uniformity (the pinhole samples
#     the port centre, the open port its average) and the inverse-square model in one go;
#   - optionally add it to ABSOLUTE_APERTURES_MM so its levels help set the absolute scale.
APERTURE_MEASURED_MM = {}      # e.g. {0.7: 0.7031}
APERTURE_DIAM_UNC_MM = {0.7: 0.010}   # {entered diameter: uncertainty}; others default to 0.02 mm (calipers)
ABSOLUTE_APERTURES_MM = None   # None = as recorded at capture (the open port only); e.g. [50.8, 0.7] (port, pinhole)

if __name__ == "__main__":
    analyse(SESSION, cert_unc_pct=CERT_UNC_PCT, distance_unc_mm=DISTANCE_UNC_MM, delta_fixed_mm=DELTA_FIXED_MM,
            aperture_measured_mm=APERTURE_MEASURED_MM, aperture_diam_unc_mm=APERTURE_DIAM_UNC_MM,
            absolute_apertures_mm=ABSOLUTE_APERTURES_MM)
