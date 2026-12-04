"""Run with:  uv run pytest missions/krepes3/calibration/tests"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radcal import photometry as ph  # noqa: E402
from radcal.fit import analyse  # noqa: E402
from radcal.product import RadCal  # noqa: E402
from radcal.session import HERE, Settings, run  # noqa: E402
from radcal.source import band_radiance, disk_factor, fit_lamp, load_certificate, load_filter  # noqa: E402


def test_lamp_and_band():
    lamp = fit_lamp(load_certificate(HERE / "lookups/LabSphere_CSTM_LR_2Z_4.txt"))
    assert lamp.rms_pct < 1.5
    b = band_radiance(lamp, load_filter(None))
    # certificate: 1.16e2 mW cm-2 sr-1 um-1 at 900 nm, 1.25e2 at 1050 nm -> about 1.2 W m-2 sr-1 nm-1 at 940
    assert 1.1 < b.L_band < 1.3
    # greybody vs straight log-interpolation 900-1050 nm: ~2.6 %, reported as a systematic in the analysis
    assert abs(b.L_band / b.L_centre_interp - 1) < 0.04
    assert abs(b.equivalent_width_nm - 10.64) < 0.05


def test_disk_factor_far_field():
    assert np.isclose(disk_factor(25.4, 2000.0), np.pi * 12.7**2 / 2000.0**2, rtol=1e-4)


def test_photometry_recovers_flux():
    rng = np.random.default_rng(1)
    yy, xx = np.indices((300, 300))
    s = 6.0
    img = 20 + 5e5 * np.exp(-0.5 * ((xx - 151.3) ** 2 + (yy - 148.7) ** 2) / s**2) / (2 * np.pi * s**2)
    img = img + rng.normal(0, 2, img.shape)
    ap = ph.design_aperture(img)
    box = ap.crop_box(img.shape)
    p = ph.measure(img[box[0]:box[1], box[2]:box[3]], *ap.masks(box), 4095)
    assert abs(p.net / 5e5 - 1) < 0.003
    assert abs(ap.cx - 151.3) < 0.2 and abs(ap.cy - 148.7) < 0.2


@pytest.fixture(scope="module")
def fake_session(tmp_path_factory):
    root = tmp_path_factory.mktemp("radcal")
    levels = ["", "d=1500", "d=2000", "d=3000", "d=4000",           # absolute sweep
              "d=4000 nd=1", "d=5000 nd=2", "d=5000 nd=3",           # open port + ND, towards the high gains
              "d=1500 a=0.7 nd=", "d=3000",                          # the pinhole (relative: its area is fitted)
              "d=5000 a=50.8 nd=4", "d=5000 nd=4+1",
              "d=2000 nd= pos=corner"]                               # one off-axis level
    answers = []
    for lv in levels:
        answers += [lv, "s"]  # level set-up, then skip the blocked check ...
    answers[1] = ""  # ... except after the first level
    answers.append("q")
    s = Settings(
        name="fake", data_root=str(root), fake_camera=True, scripted_inputs=answers, run_analysis=False,
        gain_step_db=6.0, dense_gain_step_db=3.0, exposures_per_decade=2, exposure_max_ms=300.0, frames=4,
        discard=0, levels_plan=[dict(distance_mm=1000, aperture_mm=50.8, nd="", pos="centre")],
        apertures_mm=[50.8, 0.7],
        # black level high enough for the flight gains, but the 48 dB noise (~125 DN) still reaches 0
        fake_truth=dict(black=150.0),
    )
    assert run(s) == 0
    return root / "fake"


def test_fake_session_end_to_end(fake_session):
    prod = analyse(fake_session, plots=False)
    truth = dict(resp=1.1e9, delta_mm=38.0, t0_ms=0.012, gain_ripple=0.03)
    assert prod["absolute"]["pupil_offset_fitted"]
    assert abs(prod["absolute"]["pupil_offset_mm"] - truth["delta_mm"]) < 6

    def true_C(g, t):
        glin = 10 ** (g / 20) * (1 + truth["gain_ripple"] * np.tanh((g - 30.0) / 10.0))
        return truth["resp"] * 1000 * (t + truth["t0_ms"]) / t * glin

    rc = RadCal(prod)
    errs = np.array([r["C"] / true_C(r["gain_rb_db"], r["exposure_rb_ms"]) - 1 for r in prod["settings"]])
    unc = np.array([r["rel_unc_stat"] for r in prod["settings"]])
    assert abs(np.median(errs)) < 0.01, np.median(errs)
    assert np.percentile(np.abs(errs), 90) < 0.02
    assert np.percentile(np.abs(errs) / unc, 95) < 3.5  # the reported uncertainty is honest
    # every flight setting calibrated, within 2 % of the truth
    for f in prod["flight_settings"]:
        assert f["C"] is not None, f
        g = round(f["gain_db"], 1)
        assert abs(f["C"] / true_C(g, round(f["exposure_ms"], 3)) - 1) < 0.02
    # conversion round trip
    r = rc.responsivity(36.0, 49.997347)
    E = rc.spectral_irradiance(r["C"] * 0.049997347, 36.0, 49.997347)
    assert np.isclose(E, 1.0)
    # the ND levels come out weaker than nominal (fake: OD_true = 0.88 x label); the corner level shows vignetting
    lv = {x["level_id"]: x for x in prod["levels"]}
    nd = [x for x in lv.values() if x["nd"] == "1"]
    assert nd and abs(nd[0]["od_fitted"] - 0.88) < 0.02
    # the pinhole levels are not absolute, and the fit measures their real diameter (fake: 2 % over the label)
    pin = [x for x in lv.values() if x["aperture_mm"] == 0.7]
    assert len(pin) == 2 and not any(x["absolute"] for x in pin)
    for x in pin:
        assert abs(x["aperture_eff_mm"] / (0.7 * 1.02) - 1) < 0.01, x
    assert prod["absolute"]["levels"] == [1, 2, 3, 4, 5]


def test_reanalysis_with_measured_pinhole(fake_session, tmp_path):
    """A microscope diameter applied afterwards, and the pinhole added to the absolute scale: no recapture.
    (50.8 mm is a made-up port size for the simulation, not the real sphere.)"""
    prod = analyse(fake_session, tmp_path, plots=False, aperture_measured_mm={0.7: 0.714},
                   aperture_diam_unc_mm={0.7: 0.002}, absolute_apertures_mm=[50.8, 0.7])
    lv = {x["level_id"]: x for x in prod["levels"]}
    pin = [x for x in lv.values() if x["aperture_mm"] == 0.714]
    assert len(pin) == 2 and all(x["absolute"] for x in pin)
    assert all(abs(x["transmission"] - 1) < 0.01 for x in pin)  # pinhole and port agree
    assert len(prod["absolute"]["levels"]) == 7
    truth = 1.1e12 * (49.997347 + 0.012) / 49.997347 * 10 ** (36 / 20) * (1 + 0.03 * np.tanh(0.6))
    f36 = [f for f in prod["flight_settings"] if f["gain_db"] == 36.0][0]
    assert abs(f36["C"] / truth - 1) < 0.02
    corner = [x for x in lv.values() if x["pos"] == "corner"]
    assert corner and abs(corner[0]["transmission"] - 0.95) < 0.01
    # 48 dB: the black level clips the noise -> those runs are flagged and not in the product
    import csv

    with open(fake_session / "runs.csv", newline="") as f:
        runs = list(csv.DictReader(f))
    assert any(r["status"] == "clipped" and float(r["gain_set"]) == 48.0 for r in runs)
    assert not any(r["gain_set"] == 48.0 for r in prod["settings"])
