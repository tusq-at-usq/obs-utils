"""Input window for the capture session (PyQt6, already an obs-utils dependency), so nothing is typed at a
prompt: the distance is entered as 2-3 laser readings (mean and spread shown), the aperture is picked from a
list and the ND filters are ticked. A short checklist must be ticked before the level can start.
"""

from __future__ import annotations

import numpy as np

from PyQt6 import QtCore
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QPushButton, QVBoxLayout, QWidget)

# what must be true before every level's capture
CHECKLIST = [
    "Distance read 2-3 times with the lens cap ON",
    "Lens cap OFF, port uncapped",
    "Aperture and ND filters in place as entered below",
]


class LevelDialog(QDialog):
    def __init__(self, n: int, default: dict, s, positions: list[str], parse):
        super().__init__()
        self.s, self.parse = s, parse
        self.result_level: dict | None = None
        self.finish = False
        self.setWindowTitle(f"Radiometric calibration: level {n}")
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(520)
        root = QVBoxLayout(self)

        box = QGroupBox(f"Level {n}: checklist")
        v = QVBoxLayout(box)
        self.checks = [QCheckBox(t) for t in CHECKLIST]
        for c in self.checks:
            c.toggled.connect(self.update_state)
            v.addWidget(c)
        root.addWidget(box)

        form = QFormLayout()
        # --- distance readings (empty each level)
        row = QHBoxLayout()
        self.readings = []
        for i in range(3):
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 50000.0)
            sp.setDecimals(1)
            sp.setSuffix(" mm")
            sp.setSpecialValueText("-")  # 0 = not used
            sp.setToolTip(f"laser reading {i + 1} (0 = not used)")
            sp.valueChanged.connect(self.update_state)
            self.readings.append(sp)
            row.addWidget(sp)
        w = QWidget()
        w.setLayout(row)
        form.addRow("Distance readings", w)
        self.dist_info = QLabel()
        form.addRow("", self.dist_info)

        # --- aperture, ND, position: pre-set to the previous level's (what is already on the bench)
        self.ap = QComboBox()
        for a in s.apertures_mm:
            self.ap.addItem(self._ap_name(a), a)
        i = next((k for k, a in enumerate(s.apertures_mm) if abs(a - default["aperture_mm"]) < 1e-6), 0)
        self.ap.setCurrentIndex(i)
        self.ap.currentIndexChanged.connect(self.update_state)
        form.addRow("Aperture", self.ap)

        grid = QGridLayout()
        want = self._split_nd(default.get("nd", ""))
        self.nd_boxes = []
        for k, od in enumerate(s.nd_filters):
            c = QCheckBox(f"OD {od:g}")
            c.setProperty("od", float(od))
            if od in want:
                c.setChecked(True)
                want.remove(od)
            c.toggled.connect(self.update_state)
            self.nd_boxes.append(c)
            grid.addWidget(c, k // 5, k % 5)
        w = QWidget()
        w.setLayout(grid)
        form.addRow("ND filters in the beam", w)
        self.nd_other = QLineEdit()
        self.nd_other.setPlaceholderText("anything else in the beam (leave empty if none)")
        self.nd_other.textChanged.connect(self.update_state)
        form.addRow("Other in beam", self.nd_other)

        self.pos = QComboBox()
        self.pos.setEditable(True)
        for p in ["centre"] + [p for p in positions if p != "centre"]:
            self.pos.addItem(p)
        self.pos.setCurrentText(default.get("pos", "centre"))
        self.pos.currentTextChanged.connect(self.update_state)
        form.addRow("Field position", self.pos)
        self.note = QLineEdit()
        form.addRow("Note (optional)", self.note)
        root.addLayout(form)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.TextFormat.RichText)
        root.addWidget(self.summary)
        bb = QDialogButtonBox()
        self.start = QPushButton("Start level")
        self.start.setDefault(True)
        done = QPushButton("Finish session")
        bb.addButton(self.start, QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton(done, QDialogButtonBox.ButtonRole.RejectRole)
        self.start.clicked.connect(self.on_start)
        done.clicked.connect(self.on_finish)
        root.addWidget(bb)
        self.update_state()

    # ------------------------------------------------------------------
    def _ap_name(self, a: float) -> str:
        return f"open port ({a:g} mm)" if a >= self.s.absolute_min_aperture_mm else f"pinhole ({a * 1000:g} um)"

    @staticmethod
    def _split_nd(nd: str) -> list[float]:
        out = []
        for p in str(nd or "").split("+"):
            try:
                out.append(float(p))
            except ValueError:
                pass
        return out

    def values(self) -> tuple[dict | None, list[str], list[str]]:
        """(level or None, errors, warnings)"""
        errors, warns = [], []
        r = [sp.value() for sp in self.readings if sp.value() > 0]
        if not r:
            errors.append("enter at least one distance reading")
        elif len(r) >= 2 and max(r) - min(r) > 3.0:
            warns.append(f"readings spread {max(r) - min(r):.1f} mm (> 3 mm): re-measure?")
        if not all(c.isChecked() for c in self.checks):
            errors.append("tick every checklist item")
        if not r:
            return None, errors, warns
        nds = [f"{c.property('od'):g}" for c in self.nd_boxes if c.isChecked()]
        other = self.nd_other.text().strip().replace(" ", "_")
        if other:
            nds.append(other)
        lv = dict(distance_mm=float(np.mean(r)), aperture_mm=float(self.ap.currentData()),
                  nd="+".join(nds), pos=self.pos.currentText().strip() or "centre")
        if self.note.text().strip():
            lv["note"] = self.note.text().strip()
        try:
            lv = self.parse("", lv)
        except ValueError as exc:
            errors.append(str(exc))
            return None, errors, warns
        return lv, errors, warns

    def update_state(self, *_):
        lv, errors, warns = self.values()
        r = [sp.value() for sp in self.readings if sp.value() > 0]
        self.dist_info.setText((f"mean {np.mean(r):.1f} mm" + (f", spread {max(r) - min(r):.1f} mm" if len(r) > 1 else ""))
                               if r else "")
        html = ""
        if lv is not None:
            html = (f"<b>d = {lv['distance_mm']:.1f} mm, {self._ap_name(lv['aperture_mm'])}, "
                    f"ND {lv['nd'] or 'none'}, {lv['pos']}</b>")
        if warns:
            html += "<br><span style='color:#d35400'>" + "<br>".join(warns) + "</span>"
        if errors:
            html += "<br><span style='color:#c0392b'>" + "<br>".join(errors) + "</span>"
        self.summary.setText(html)
        self.start.setEnabled(not errors)

    def on_start(self):
        lv, errors, warns = self.values()
        if errors or lv is None:
            return
        if warns:
            ok = QMessageBox.question(self, "Check before starting", "\n".join(warns) + "\n\nStart anyway?")
            if ok != QMessageBox.StandardButton.Yes:
                return
        self.result_level = lv
        self.accept()

    def on_finish(self):
        ok = QMessageBox.question(self, "Finish", "End the session (the analysis then runs)?")
        if ok == QMessageBox.StandardButton.Yes:
            self.finish = True
            self.reject()


_APP = None  # one QApplication for the process, never garbage-collected (Qt crashes if it goes first)


class Gui:
    def __init__(self):
        global _APP
        if _APP is None:
            _APP = QApplication.instance() or QApplication([])
        self.app = _APP

    def level(self, n, default, s, positions, parse) -> dict | None:
        """The level set-up; None = finish the session."""
        while True:
            dlg = LevelDialog(n, default, s, positions, parse)
            dlg.raise_()
            dlg.activateWindow()
            dlg.exec()
            if dlg.result_level is not None:
                return dlg.result_level
            if dlg.finish:
                return None
            # closed with the window's X: ask, do not end the session by accident
            ok = QMessageBox.question(None, "Finish?", "Window closed. End the session?")
            if ok == QMessageBox.StandardButton.Yes:
                return None

    def confirm(self, title: str, text: str, yes: str, no: str) -> bool:
        box = QMessageBox()
        box.setWindowTitle(title)
        box.setText(text)
        box.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, True)
        b_yes = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        box.addButton(no, QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is b_yes


def available() -> bool:
    """A display is there (Linux: DISPLAY / WAYLAND_DISPLAY), and PyQt6 imported (it did, if we got here)."""
    import os
    import sys

    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or \
            os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    return True
