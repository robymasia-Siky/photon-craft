"""Stem mixer & model settings panel (StemSettingsView + SettingsPanel)."""

from typing import Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..models_catalog import MODELS, MODELS_BY_ID, WorkflowFamily


class StemRowWidget(QWidget):
    gain_changed = Signal(str, float)
    mute_toggled = Signal(str, bool)
    solo_toggled = Signal(str, bool)

    def __init__(self, stem_id: str, label: str, color_hex: str, default_gain: float = 1.0, parent=None) -> None:
        super().__init__(parent)
        self.stem_id = stem_id
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        top = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {color_hex}; font-size: 13px;")
        name_lbl = QLabel(label)
        name_lbl.setStyleSheet("font-weight: 600;")

        self.val_lbl = QLabel(f"{int(default_gain * 100)}%")
        self.val_lbl.setObjectName("MonoTime")
        self.val_lbl.setMinimumWidth(42)
        self.val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.mute_btn = QPushButton("M")
        self.mute_btn.setObjectName("PillBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedWidth(26)
        self.mute_btn.toggled.connect(lambda checked: self.mute_toggled.emit(self.stem_id, checked))

        self.solo_btn = QPushButton("S")
        self.solo_btn.setObjectName("PillBtn")
        self.solo_btn.setCheckable(True)
        self.solo_btn.setFixedWidth(26)
        self.solo_btn.toggled.connect(lambda checked: self.solo_toggled.emit(self.stem_id, checked))

        top.addWidget(dot)
        top.addWidget(name_lbl, 1)
        top.addWidget(self.val_lbl)
        top.addWidget(self.mute_btn)
        top.addWidget(self.solo_btn)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 200)
        self.slider.setValue(int(default_gain * 100))
        self.slider.valueChanged.connect(self._on_slide)

        layout.addLayout(top)
        layout.addWidget(self.slider)

    def _on_slide(self, val: int) -> None:
        self.val_lbl.setText(f"{val}%")
        self.gain_changed.emit(self.stem_id, val / 100.0)


class ParamRowWidget(QWidget):
    param_changed = Signal(str, float)

    def __init__(self, param_id: str, label: str, min_v: float, max_v: float, default_v: float, unit: str, parent=None) -> None:
        super().__init__(parent)
        self.param_id = param_id
        self.unit = unit
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(3)

        top = QHBoxLayout()
        lbl = QLabel(label)
        self.val_lbl = QLabel(f"{default_v:.0f}{unit}")
        self.val_lbl.setObjectName("MonoTime")
        top.addWidget(lbl, 1)
        top.addWidget(self.val_lbl)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(min_v), int(max_v))
        self.slider.setValue(int(default_v))
        self.slider.valueChanged.connect(self._on_slide)

        layout.addLayout(top)
        layout.addWidget(self.slider)

    def _on_slide(self, val: int) -> None:
        self.val_lbl.setText(f"{val}{self.unit}")
        self.param_changed.emit(self.param_id, float(val))


class StemPanel(QFrame):
    model_changed = Signal(str)
    mix_dirty = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("SidePanel")
        self.setFixedWidth(290)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        self.model_title = QLabel("Model:")
        self.model_title.setStyleSheet("font-weight: 600; color: #9aa3b2;")
        self.model_combo = QComboBox()
        for m in MODELS:
            tag = "Voice" if m.family == WorkflowFamily.VOICE_ENHANCE else "Stems"
            self.model_combo.addItem(f"{m.name}  [{tag}]", m.id)
        self.model_combo.currentIndexChanged.connect(self._on_model_idx)

        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet("color: #8e96a6; font-size: 11px;")

        root.addWidget(self.model_title)
        root.addWidget(self.model_combo)
        root.addWidget(self.desc_lbl)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.controls_host = QWidget()
        self.controls_layout = QVBoxLayout(self.controls_host)
        self.controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_layout.setSpacing(6)
        self.scroll.setWidget(self.controls_host)
        root.addWidget(self.scroll, 1)

        self.gains: Dict[str, float] = {}
        self.mutes: Dict[str, bool] = {}
        self.solos: Dict[str, bool] = {}
        self.params: Dict[str, float] = {}

        self._rebuild_controls(self.current_model_id)

    @property
    def current_model_id(self) -> str:
        return str(self.model_combo.currentData())

    def _on_model_idx(self, _idx: int) -> None:
        mid = self.current_model_id
        self._rebuild_controls(mid)
        self.model_changed.emit(mid)

    def _clear_controls(self) -> None:
        while self.controls_layout.count():
            item = self.controls_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _rebuild_controls(self, model_id: str) -> None:
        self._clear_controls()
        spec = MODELS_BY_ID[model_id]
        self.desc_lbl.setText(spec.description)
        self.gains = {s.id: s.default_gain for s in spec.stems}
        self.mutes = {s.id: False for s in spec.stems}
        self.solos = {s.id: False for s in spec.stems}
        self.params = {p.id: p.default_val for p in spec.parameters}

        for s in spec.stems:
            row = StemRowWidget(s.id, s.label, s.color, s.default_gain)
            row.gain_changed.connect(self._set_gain)
            row.mute_toggled.connect(self._set_mute)
            row.solo_toggled.connect(self._set_solo)
            self.controls_layout.addWidget(row)

        if spec.parameters:
            sep = QLabel("- Settings -")
            sep.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sep.setStyleSheet("color: #8e96a6; margin-top: 6px; font-weight: 600;")
            self.controls_layout.addWidget(sep)
            for p in spec.parameters:
                prow = ParamRowWidget(p.id, p.label, p.min_val, p.max_val, p.default_val, p.unit)
                prow.param_changed.connect(self._set_param)
                self.controls_layout.addWidget(prow)

        self.controls_layout.addStretch(1)

    def _set_gain(self, sid: str, val: float) -> None:
        self.gains[sid] = val
        self.mix_dirty.emit()

    def _set_mute(self, sid: str, val: bool) -> None:
        self.mutes[sid] = val
        self.mix_dirty.emit()

    def _set_solo(self, sid: str, val: bool) -> None:
        self.solos[sid] = val
        self.mix_dirty.emit()

    def _set_param(self, pid: str, val: float) -> None:
        self.params[pid] = val
        self.mix_dirty.emit()
