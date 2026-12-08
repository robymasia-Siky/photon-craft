"""Dialogs for Photon Craft: File Info, Settings, Export Stems, and Video Preview."""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ..audio_player import list_output_devices
from ..dsp_engine import clear_cache, get_cache_size_mb, render_mixdown
from ..i18n import tr
from ..media_io import (
    MediaInfo,
    export_audio_file,
    export_video_with_audio,
    extract_video_frame,
    format_file_size,
)
from ..models_catalog import MODELS_BY_ID


class FileInfoWindow(QDialog):
    def __init__(self, info: MediaInfo, lang: str = "English", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr(lang, "file_info"))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        form.addRow(tr(lang, "audio_samplerate") + ":", QLabel(f"{info.sample_rate} Hz"))
        form.addRow(tr(lang, "audio_channels") + ":", QLabel(str(info.channels)))
        form.addRow(tr(lang, "audio_bit_depth") + ":", QLabel(info.bit_depth))
        form.addRow(tr(lang, "audio_codec") + ":", QLabel(info.audio_codec))
        if info.has_video:
            form.addRow(tr(lang, "video_resolution") + ":", QLabel(f"{info.video_width} x {info.video_height}"))
            form.addRow(tr(lang, "video_aspect") + ":", QLabel(info.video_aspect or "N/A"))
            form.addRow(tr(lang, "video_codec") + ":", QLabel(info.video_codec or "N/A"))
            fps_str = f"{info.video_fps:.2f}" if info.video_fps else "N/A"
            form.addRow(tr(lang, "video_fps") + ":", QLabel(fps_str))
        form.addRow(tr(lang, "file_size") + ":", QLabel(format_file_size(info.file_size_bytes)))
        path_lbl = QLabel(info.path)
        path_lbl.setWordWrap(True)
        form.addRow(tr(lang, "full_path") + ":", path_lbl)
        layout.addLayout(form)

        close_btn = QPushButton(tr(lang, "close"))
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)


class SettingsWindow(QDialog):
    device_selected = Signal(object)
    language_selected = Signal(str)

    def __init__(self, current_device: Optional[int], current_lang: str, parent=None) -> None:
        super().__init__(parent)
        self.lang = current_lang
        self.setWindowTitle(tr(current_lang, "settings"))
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Playback Settings
        pb_title = QLabel(tr(current_lang, "playback_settings"))
        pb_title.setStyleSheet("font-weight: 600; font-size: 13px;")
        layout.addWidget(pb_title)

        self.dev_combo = QComboBox()
        self.dev_combo.addItem("Default System Device", None)
        for idx, name in list_output_devices():
            self.dev_combo.addItem(name, idx)
        if current_device is not None:
            for i in range(self.dev_combo.count()):
                if self.dev_combo.itemData(i) == current_device:
                    self.dev_combo.setCurrentIndex(i)
                    break
        self.dev_combo.currentIndexChanged.connect(
            lambda _: self.device_selected.emit(self.dev_combo.currentData())
        )
        layout.addWidget(QLabel(tr(current_lang, "audio_output_device")))
        layout.addWidget(self.dev_combo)

        # Cache Settings
        cache_title = QLabel(tr(current_lang, "cache_settings"))
        cache_title.setStyleSheet("font-weight: 600; font-size: 13px; margin-top: 6px;")
        layout.addWidget(cache_title)

        cache_row = QHBoxLayout()
        self.cache_lbl = QLabel(f"{tr(current_lang, 'processed_cache')}: {get_cache_size_mb():.2f} MB")
        self.del_cache_btn = QPushButton(tr(current_lang, "delete_cache"))
        self.del_cache_btn.clicked.connect(self._on_delete_cache)
        cache_row.addWidget(self.cache_lbl, 1)
        cache_row.addWidget(self.del_cache_btn)
        layout.addLayout(cache_row)

        # Language
        lang_row = QHBoxLayout()
        lang_row.addWidget(QLabel(tr(current_lang, "language")))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["English", "Italiano"])
        self.lang_combo.setCurrentText(current_lang)
        self.lang_combo.currentTextChanged.connect(self.language_selected.emit)
        lang_row.addWidget(self.lang_combo)
        layout.addLayout(lang_row)

        ok_btn = QPushButton(tr(current_lang, "ok"))
        ok_btn.setObjectName("PrimaryBtn")
        ok_btn.clicked.connect(self.accept)
        layout.addWidget(ok_btn, alignment=Qt.AlignmentFlag.AlignRight)

    def _on_delete_cache(self) -> None:
        reply = QMessageBox.question(
            self,
            tr(self.lang, "delete_cache"),
            f"{tr(self.lang, 'delete_cache_confirm')}\n{tr(self.lang, 'delete_cache_note')}",
        )
        if reply == QMessageBox.StandardButton.Yes:
            freed = clear_cache()
            self.cache_lbl.setText(f"{tr(self.lang, 'processed_cache')}: {get_cache_size_mb():.2f} MB")
            QMessageBox.information(self, tr(self.lang, "delete_cache"), f"Freed {freed:.2f} MB")


class ExportWorker(QThread):
    progress = Signal(int)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        out_dir: str,
        base_name: str,
        fmt: str,
        mode: str,
        selected_stems: list[str],
        bypass: bool,
        sample_rate: int,
        original: np.ndarray,
        stems: Dict[str, np.ndarray],
        gains: Dict[str, float],
        mutes: Dict[str, bool],
        solos: Dict[str, bool],
        params: Dict[str, float],
        model_id: str,
        media_info: MediaInfo,
    ) -> None:
        super().__init__()
        self.out_dir = out_dir
        self.base_name = base_name
        self.fmt = fmt
        self.mode = mode
        self.selected_stems = selected_stems
        self.bypass = bypass
        self.sample_rate = sample_rate
        self.original = original
        self.stems = stems
        self.gains = gains
        self.mutes = mutes
        self.solos = solos
        self.params = params
        self.model_id = model_id
        self.media_info = media_info

    def run(self) -> None:
        try:
            out_path = Path(self.out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            ext = self.fmt.lower()

            if self.fmt == "VIDEO" and self.media_info.has_video:
                src_ext = Path(self.media_info.path).suffix or ".mp4"
                target = out_path / f"{self.base_name}_photon{src_ext}"
                mix = render_mixdown(
                    self.original, self.stems, self.gains, self.mutes, self.solos, self.params, self.model_id, self.bypass
                )
                export_video_with_audio(
                    self.media_info.path,
                    mix,
                    self.sample_rate,
                    str(target),
                    progress_cb=lambda p: self.progress.emit(int(p * 100)),
                )
                self.finished_ok.emit(str(target))
                return

            if self.mode == "mixdown" or self.bypass:
                mix = render_mixdown(
                    self.original, self.stems, self.gains, self.mutes, self.solos, self.params, self.model_id, self.bypass
                )
                target = out_path / f"{self.base_name}_mixdown.{ext}"
                export_audio_file(mix, self.sample_rate, str(target), self.fmt)
                self.progress.emit(100)
                self.finished_ok.emit(str(target))
                return

            total = max(1, len(self.selected_stems))
            for i, sid in enumerate(self.selected_stems):
                buf = self.stems.get(sid)
                if buf is None:
                    continue
                target = out_path / f"{self.base_name}_{sid}.{ext}"
                export_audio_file(buf * self.gains.get(sid, 1.0), self.sample_rate, str(target), self.fmt)
                self.progress.emit(int(((i + 1) / total) * 100))

            self.finished_ok.emit(str(out_path))
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportWindow(QDialog):
    def __init__(
        self,
        media_info: MediaInfo,
        sample_rate: int,
        original: np.ndarray,
        stems: Dict[str, np.ndarray],
        gains: Dict[str, float],
        mutes: Dict[str, bool],
        solos: Dict[str, bool],
        params: Dict[str, float],
        model_id: str,
        bypass: bool,
        lang: str = "English",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.media_info = media_info
        self.sample_rate = sample_rate
        self.original = original
        self.stems = stems
        self.gains = gains
        self.mutes = mutes
        self.solos = solos
        self.params = params
        self.model_id = model_id
        self.bypass = bypass
        self.lang = lang
        self._worker: Optional[ExportWorker] = None

        self.setWindowTitle(tr(lang, "export_stems"))
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # Mode
        self.rb_all = QRadioButton(tr(lang, "all"))
        self.rb_mix = QRadioButton(tr(lang, "mixdown"))
        self.rb_all.setChecked(True)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.rb_all)
        mode_row.addWidget(self.rb_mix)
        layout.addLayout(mode_row)

        # Stem checkboxes
        self.stem_checks: Dict[str, QCheckBox] = {}
        spec = MODELS_BY_ID[model_id]
        for s in spec.stems:
            cb = QCheckBox(s.label)
            cb.setChecked(True)
            self.stem_checks[s.id] = cb
            layout.addWidget(cb)

        # Format
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel(tr(lang, "format") + ":"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("WAV", "WAV")
        self.fmt_combo.addItem("FLAC", "FLAC")
        self.fmt_combo.addItem("AIFF", "AIFF")
        self.fmt_combo.addItem("MP3", "MP3")
        if media_info.has_video:
            self.fmt_combo.addItem(tr(lang, "video_same_format"), "VIDEO")
        fmt_row.addWidget(self.fmt_combo, 1)
        layout.addLayout(fmt_row)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        btns = QHBoxLayout()
        self.cancel_btn = QPushButton(tr(lang, "cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.export_btn = QPushButton(tr(lang, "export"))
        self.export_btn.setObjectName("PrimaryBtn")
        self.export_btn.clicked.connect(self._start_export)
        btns.addStretch(1)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.export_btn)
        layout.addLayout(btns)

    def _start_export(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, tr(self.lang, "export_stems"))
        if not out_dir:
            return
        base_name = Path(self.media_info.path).stem
        selected = [sid for sid, cb in self.stem_checks.items() if cb.isChecked()]
        mode = "mixdown" if self.rb_mix.isChecked() else "all"
        fmt = str(self.fmt_combo.currentData())

        self.export_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setValue(0)

        self._worker = ExportWorker(
            out_dir=out_dir,
            base_name=base_name,
            fmt=fmt,
            mode=mode,
            selected_stems=selected,
            bypass=self.bypass,
            sample_rate=self.sample_rate,
            original=self.original,
            stems=self.stems,
            gains=self.gains,
            mutes=self.mutes,
            solos=self.solos,
            params=self.params,
            model_id=self.model_id,
            media_info=self.media_info,
        )
        self._worker.progress.connect(self.progress.setValue)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._worker.start()

    def _on_done(self, target: str) -> None:
        QMessageBox.information(self, tr(self.lang, "export"), f"Exported to:\n{target}")
        self.accept()

    def _on_fail(self, err: str) -> None:
        self.export_btn.setEnabled(True)
        QMessageBox.critical(self, tr(self.lang, "export"), err)


class VideoWindow(QDialog):
    def __init__(self, video_path: str, parent=None) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.setWindowTitle("Photon Craft — Video")
        self.resize(480, 300)
        layout = QVBoxLayout(self)
        self.label = QLabel("Loading frame...")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label, 1)
        self.update_timestamp(0.0)

    def update_timestamp(self, sec: float) -> None:
        rgb = extract_video_frame(self.video_path, sec)
        if rgb is None:
            return
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.label.setPixmap(pix)
