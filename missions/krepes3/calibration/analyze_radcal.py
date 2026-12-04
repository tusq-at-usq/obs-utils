"""Analyse a capture session and write the calibration product. Edit the inputs, then run:

    uv run missions/krepes3/calibration/analyze_radcal.py

Writes <session>/analysis/: radcal_product.json (load it with radcal.product.RadCal), settings_table.csv,
levels_table.csv, summary.txt and analysis.png.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from radcal.fit import analyse  # noqa: E402

SESSION = HERE / "calibration_data" / "radcal_2026-12"

# uncertainty inputs (k = 1)
CERT_UNC_PCT = 2.0             # lamp certificate at 940 nm. The certificate is from 2011: recertify, or add aging.
APERTURE_DIAM_UNC_MM = 0.02    # how well you measured the aperture diameter
DISTANCE_UNC_MM = 2.0          # repeatability of each distance reading
DELTA_FIXED_MM = None          # None = fit the entrance-pupil offset (needs >= 2 distances); a number holds it

if __name__ == "__main__":
    analyse(SESSION, cert_unc_pct=CERT_UNC_PCT, aperture_diam_unc_mm=APERTURE_DIAM_UNC_MM,
            distance_unc_mm=DISTANCE_UNC_MM, delta_fixed_mm=DELTA_FIXED_MM)
