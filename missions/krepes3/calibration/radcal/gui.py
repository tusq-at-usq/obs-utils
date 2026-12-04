"""Input windows for the capture session (PyQt6, already an obs-utils dependency), so nothing is typed at a
prompt: distances are entered as 2-3 laser readings (mean and spread checked), the aperture is picked from a
list, ND filters are ticked, and the set-up's expected brightness is compared with the script's suggestion
so a wrong digit or a forgotten filter shows up before any capture. A checklist must be ticked before the
level can start.
"""

from __future__ import annotations

import numpy as np

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QPushButton, QVBoxLayout, QWidget)

CHECKLIST = [
    "Source in place, on axis, floor position marked",
    "Lens cap ON for the laser; distance read 2-3 times (meter back edge on the cap, same setting as before)",
    "LENS CAP OFF and the port uncapped",
    "ND filters / pinhole exactly as ticked below",
]


def _brightness(lv: dict, delta_mm: float) -> float:
    """Relative irradiance at the lens: a^2 10^-OD / (d + delta)^2 (nominal OD)."""
    return lv["aperture_mm"] ** 2 * 10 ** (-lv.get("nd_od_nominal", 0.0)) / (lv["distance_mm"] + delta_mm) ** 2


class LevelDialog(QDialog):
    def __init__(self, n: int, default: dict, advice: str, s, positions: list[str], parse):
        super().__init__()
        self.s, self.parse, self.default = s, parse, default
        self.result_level: dict | None = None
        self.finish = False
        self.setWindowTitle(f"Radiometric calibration: level {n}")
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(640)
        root = QVBoxLayout(self)

        sug = QLabel(f"<b>Level {n}.</b> Suggested set-up: <b>d = {default['distance_mm']:g} mm, "
                     f"{self._ap_name(default['aperture_mm'])}, ND {default.get('nd') or 'none'}, "
                     f"{default.get('pos', 'centre')}</b>" + (f"<br><span style='color:gray'>{advice}</span>" if advice else ""))
        sug.setWordWrap(True)
        root.addWidget(sug)

        # --- checklist
        box = QGroupBox("Checklist (all must be ticked)")
        v = QVBoxLayout(box)
        self.checks = [QCheckBox(t) for t in CHECKLIST]
        for c in self.checks:
            c.toggled.connect(self.update_state)
            v.addWidget(c)
        root.addWidget(box)

        form = QFormLayout()
        # --- distance readings
        row = QHBoxLayout()
        self.readings = []
        for i in range(3):
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 20000.0)
            sp.setDecimals(1)
            sp.setSuffix(" mm")
            sp.setSpecialValueText("-")  # 0 = not used
            sp.setToolTip(f"laser reading {i + 1} (0 = not used)")
            sp.valueChanged.connect(self.update_state)
            self.readings.append(sp)
            row.addWidget(sp)
        self.dist_info = QLabel()
        w = QWidget()
        w.setLayout(row)
        form.addRow("Distance readings", w)
        form.addRow("", self.dist_info)

        # --- aperture
        self.ap = QComboBox()
        for a in s.apertures_mm:
            self.ap.addItem(self._ap_name(a), a)
        i = next((k for k, a in enumerate(s.apertures_mm) if abs(a - default["aperture_mm"]) < 1e-6), 0)
        self.ap.setCurrentIndex(i)
        self.ap.currentIndexChanged.connect(self.update_state)
        form.addRow("Aperture", self.ap)

        # --- ND filters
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
        self.nd_other.setPlaceholderText("anything else in the beam, e.g. window (leave empty if none)")
        self.nd_other.textChanged.connect(self.update_state)
        form.addRow("Other in beam", self.nd_other)

        # --- position, note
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

        # --- summary + buttons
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
        nds = [f"{c.property('od'):g}" for c in self.nd_boxes if c.isChecked()]
        other = self.nd_other.text().strip().replace(" ", "_")
        if other:
            nds.append(other)
        if errors and not r:
            return None, errors, warns
        lv = dict(distance_mm=float(np.mean(r)) if r else 0.0, aperture_mm=float(self.ap.currentData()),
                  nd="+".join(nds), pos=self.pos.currentText().strip() or "centre")
        if self.note.text().strip():
            lv["note"] = self.note.text().strip()
        try:
            lv = self.parse("", lv)
        except ValueError as exc:
            errors.append(str(exc))
            return None, errors, warns
        lv_ratio = None
        if lv["distance_mm"] > 0:
            d = self.s.pupil_offset_guess_mm
            lv_ratio = _brightness(lv, d) / _brightness(self.parse("", self.default), d)
            if not 0.77 <= lv_ratio <= 1.3:
                warns.append(f"{lv_ratio:.2f}x the suggested set-up's brightness: not what was suggested. Check the "
                             "distance, the aperture and the ND (fine if you meant to change it)")
        self.ratio = lv_ratio
        return lv, errors, warns

    def update_state(self, *_):
        lv, errors, warns = self.values()
        r = [sp.value() for sp in self.readings if sp.value() > 0]
        self.dist_info.setText(f"mean {np.mean(r):.1f} mm from {len(r)} reading(s)" + (
            f", spread {max(r) - min(r):.1f} mm" if len(r) > 1 else "") if r else "enter the laser reading(s)")
        lines = []
        if lv is not None and lv["distance_mm"] > 0:
            if 0.77 <= self.ratio <= 1.3:
                lines.append(f"{self.ratio:.2f}x the suggested set-up's brightness")
            nd_txt = lv["nd"] or "none"
            absolute = (not lv["nd"]) and lv["pos"] == "centre" and lv["aperture_mm"] >= self.s.absolute_min_aperture_mm
            lines.insert(0, f"<b>d = {lv['distance_mm']:.1f} mm, {self._ap_name(lv['aperture_mm'])}, ND {nd_txt} "
                            f"(nominal OD {lv['nd_od_nominal']:g}), {lv['pos']}</b>; "
                            + ("sets the absolute scale" if absolute else "relative level"))
        html = "<br>".join(lines)
        if warns:
            html += "<br><span style='color:#d35400'>" + "<br>".join("&#9888; " + w for w in warns) + "</span>"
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

    def level(self, n, default, advice, s, positions, parse) -> dict | None:
        """The level set-up; None = finish the session."""
        while True:
            dlg = LevelDialog(n, default, advice, s, positions, parse)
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
