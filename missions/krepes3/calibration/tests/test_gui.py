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
    default = sess.parse_level("", dict(distance_mm=2000.0, aperture_mm=60.0, nd="1", pos="centre"))
    return s, sess.parse_level, default


def test_level_window_values(parts):
    s, parse, default = parts
    d = LevelDialog(3, default, "advice", s, ["centre", "corner"], parse)
    # nothing ticked, no reading: cannot start
    assert not d.start.isEnabled()
    for c in d.checks:
        c.setChecked(True)
    assert not d.start.isEnabled()  # still no distance
    d.readings[0].setValue(2001.0)
    d.readings[1].setValue(1999.0)
    assert d.start.isEnabled()
    lv, errors, warns = d.values()
    assert not errors and not warns
    assert lv["distance_mm"] == 2000.0 and lv["aperture_mm"] == 60.0
    assert lv["nd"] == "1" and lv["nd_od_nominal"] == 1.0  # pre-ticked from the suggestion
    # a forgotten ND: 10x brighter than suggested -> warning, but still allowed
    for c in d.nd_boxes:
        c.setChecked(False)
    lv, errors, warns = d.values()
    d.update_state()
    assert lv["nd"] == "" and any("brightness" in w for w in warns)
    assert "absolute scale" in d.summary.text()
    # a 0.3 + "window" stack, the pinhole, an off-axis position
    [c for c in d.nd_boxes if c.property("od") == 0.3][0].setChecked(True)
    d.nd_other.setText("window")
    d.ap.setCurrentIndex(1)
    d.pos.setCurrentText("corner")
    lv, errors, warns = d.values()
    assert lv["nd"] == "0.3+window" and lv["nd_od_nominal"] == 0.3
    assert lv["aperture_mm"] == 0.7 and lv["pos"] == "corner"
    assert "relative level" in d.summary.text()
    # readings that disagree by > 3 mm: warning
    d.readings[2].setValue(2010.0)
    assert any("spread" in w for w in d.values()[2])


def test_no_range_limit(parts):
    """There is no allowed distance range: any positive reading is accepted."""
    s, parse, default = parts
    d = LevelDialog(1, default, "", s, [], parse)
    for c in d.checks:
        c.setChecked(True)
    d.readings[0].setValue(12000.0)
    lv, errors, _ = d.values()
    assert not errors and lv["distance_mm"] == 12000.0
