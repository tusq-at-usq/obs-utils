"""The level window, driven offscreen (no display needed)."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radcal.gui import Gui, LevelDialog  # noqa: E402
from radcal.session import Session, Settings  # noqa: E402


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    Gui()  # the QApplication
    s = Settings(name="gui", data_root=str(tmp_path_factory.mktemp("g")), apertures_mm=[60.0, 0.7])
    sess = Session(s)
    bench = sess.parse_level("", dict(distance_mm=2000.0, aperture_mm=60.0, nd="1", pos="centre"))
    return s, sess.parse_level, bench


def test_level_window_values(parts):
    s, parse, bench = parts
    d = LevelDialog(3, bench, s, ["centre", "corner"], parse)
    # nothing ticked, no reading: cannot start; the readings start empty every level
    assert not d.start.isEnabled()
    assert all(sp.value() == 0 for sp in d.readings)
    for c in d.checks:
        c.setChecked(True)
    assert not d.start.isEnabled()  # still no distance
    d.readings[0].setValue(3001.0)
    d.readings[1].setValue(2999.0)
    assert d.start.isEnabled()
    lv, errors, warns = d.values()
    assert not errors and not warns
    assert lv["distance_mm"] == 3000.0 and lv["aperture_mm"] == 60.0
    assert lv["nd"] == "1" and lv["nd_od_nominal"] == 1.0  # pre-set from what is on the bench
    # a 0.3 + "window" stack, the pinhole, an off-axis position
    for c in d.nd_boxes:
        c.setChecked(c.property("od") == 0.3)
    d.nd_other.setText("window")
    d.ap.setCurrentIndex(1)
    d.pos.setCurrentText("corner")
    lv, errors, warns = d.values()
    assert lv["nd"] == "0.3+window" and lv["nd_od_nominal"] == 0.3
    assert lv["aperture_mm"] == 0.7 and lv["pos"] == "corner"
    # readings that disagree by > 3 mm: warning (start still allowed after a confirm)
    d.readings[2].setValue(3010.0)
    lv, errors, warns = d.values()
    assert not errors and any("spread" in w for w in warns)
    # one checklist item unticked: cannot start
    d.checks[1].setChecked(False)
    assert not d.start.isEnabled()


def test_any_distance_accepted(parts):
    """There is no allowed distance range: any positive reading is accepted."""
    s, parse, bench = parts
    d = LevelDialog(1, bench, s, [], parse)
    for c in d.checks:
        c.setChecked(True)
    d.readings[0].setValue(12000.0)
    lv, errors, _ = d.values()
    assert not errors and lv["distance_mm"] == 12000.0
