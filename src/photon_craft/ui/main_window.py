"""Main application window for Photon Craft (recreation of iZotope Photon 2027)."""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..audio_player import AudioPlayer
from ..dsp_engine import process_stems, render_mixdown
from ..i18n import tr
from ..media_io import MediaInfo, load_media
from ..models_catalog import MODELS_BY_ID
from .dialogs import ExportWindow, FileInfoWindow, SettingsWindow, VideoWindow
from .stem_panel import StemPanel
from .theme import DARK_QSS
from .waveform_widget import WaveformWidget


TARGET_SR = 44100


class ProcessingWorker(QThread):
    progress = Signal(int)
    finished_stems = Signal(dict)
    failed = Signal(str)

    def __init__(self, audio: np.ndarray, sr: int, model_id: str, source_path: str) -> None:
        super().__init__()
        self.audio = audio
        self.sr = sr
        self.model_id = model_id
        self.source_path = source_path

    def run(self) -> None:
        try:
            stems = process_stems(
                self.audio,
                self.sr,
                self.model_id,
                source_path=self.source_path,
                progress_cb=lambda p: self.progress.emit(int(p * 100)),
            )
            self.finished_stems.emit(stems)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Photon Craft — iZotope Photon 2027 Recreation")
        # Matches default MainWindow size in Photon.settings (1352x480)
        self.resize(1352, 540)
        self.setStyleSheet(DARK_QSS)

        self.lang = "English"
        self.player = AudioPlayer(sample_rate=TARGET_SR)
        self.device_index: Optional[int] = None

        self.media_info: Optional[MediaInfo] = None
        self.original_audio: Optional[np.ndarray] = None
        self.stems: Dict[str, np.ndarray] = {}
        self.current_mix: Optional[np.ndarray] = None
        self.bypass: bool = False
        self._proc_worker: Optional[ProcessingWorker] = None
        self._video_win: Optional[VideoWindow] = None

        self._build_ui()
        self._bind_shortcuts()

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30fps UI playhead update
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Top Navigation Bar ---
        nav = QFrame()
        nav.setObjectName("TopNavBar")
        nav.setFixedHeight(48)
        nav_l = QHBoxLayout(nav)
        nav_l.setContentsMargins(12, 6, 12, 6)
        nav_l.setSpacing(8)

        brand = QLabel("PHOTON CRAFT")
        brand.setStyleSheet("font-weight: 700; font-size: 13px; letter-spacing: 1px; color: #5098e8;")
        nav_l.addWidget(brand)

        self.import_btn = QPushButton(tr(self.lang, "import"))
        self.import_btn.clicked.connect(self._open_file_dialog)
        nav_l.addWidget(self.import_btn)

        self.file_lbl = QLabel(tr(self.lang, "no_file_loaded"))
        self.file_lbl.setStyleSheet("color: #cfd5e0; font-weight: 500; padding: 0 8px;")
        nav_l.addWidget(self.file_lbl, 1)

        self.status_bar = QProgressBar()
        self.status_bar.setFixedWidth(130)
        self.status_bar.setVisible(False)
        nav_l.addWidget(self.status_bar)

        self.wave_mode_btn = QPushButton("Multi")
        self.wave_mode_btn.setToolTip(tr(self.lang, "cycle_waveform"))
        self.wave_mode_btn.clicked.connect(self._cycle_waveform_mode)
        nav_l.addWidget(self.wave_mode_btn)

        self.info_btn = QPushButton(tr(self.lang, "file_info"))
        self.info_btn.setEnabled(False)
        self.info_btn.clicked.connect(self._show_file_info)
        nav_l.addWidget(self.info_btn)

        self.video_btn = QPushButton(tr(self.lang, "video_preview"))
        self.video_btn.setEnabled(False)
        self.video_btn.clicked.connect(self._toggle_video_window)
        nav_l.addWidget(self.video_btn)

        self.settings_btn = QPushButton(tr(self.lang, "settings"))
        self.settings_btn.clicked.connect(self._show_settings)
        nav_l.addWidget(self.settings_btn)

        self.export_btn = QPushButton(tr(self.lang, "export"))
        self.export_btn.setObjectName("PrimaryBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._show_export)
        nav_l.addWidget(self.export_btn)

        root.addWidget(nav)

        # --- Body: StemPanel + Waveform ---
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self.stem_panel = StemPanel()
        self.stem_panel.model_changed.connect(self._on_model_changed)
        self.stem_panel.mix_dirty.connect(self._recompute_mix)
        body.addWidget(self.stem_panel)

        self.waveform = WaveformWidget()
        self.waveform.seek_requested.connect(self._on_seek)
        self.waveform.file_dropped.connect(self.load_file)
        body.addWidget(self.waveform, 1)

        root.addLayout(body, 1)

        # --- Transport Bar ---
        trans = QFrame()
        trans.setObjectName("TransportBar")
        trans.setFixedHeight(48)
        tr_l = QHBoxLayout(trans)
        tr_l.setContentsMargins(12, 6, 12, 6)
        tr_l.setSpacing(10)

        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setFixedWidth(90)
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_play)
        tr_l.addWidget(self.play_btn)

        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_play)
        tr_l.addWidget(self.stop_btn)

        self.time_lbl = QLabel("00:00.0 / 00:00.0")
        self.time_lbl.setObjectName("MonoTime")
        tr_l.addWidget(self.time_lbl)

        tr_l.addStretch(1)

        self.bypass_btn = QPushButton(tr(self.lang, "bypass"))
        self.bypass_btn.setCheckable(True)
        self.bypass_btn.toggled.connect(self._on_bypass)
        tr_l.addWidget(self.bypass_btn)

        root.addWidget(trans)

    def _bind_shortcuts(self) -> None:
        play_act = QAction(self)
        play_act.setShortcut(QKeySequence(Qt.Key.Key_Space))
        play_act.triggered.connect(self._toggle_play)
        self.addAction(play_act)

        open_act = QAction(self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._open_file_dialog)
        self.addAction(open_act)

    def _open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr(self.lang, "open_file"),
            "",
            "Media Files (*.wav *.mp3 *.flac *.aiff *.ogg *.mp4 *.mov *.mkv);;All Files (*.*)",
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str) -> None:
        self.player.stop()
        try:
            audio, info = load_media(path, target_sr=TARGET_SR)
        except Exception as exc:
            QMessageBox.warning(self, tr(self.lang, "open_file"), str(exc))
            return

        self.original_audio = audio
        self.media_info = info
        self.stems = {}
        self.current_mix = audio.copy()
        self.player.set_buffer(self.current_mix, reset_pos=True)

        self.file_lbl.setText(Path(path).name)
        self.info_btn.setEnabled(True)
        self.video_btn.setEnabled(info.has_video)
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.export_btn.setEnabled(True)

        self._run_model()

    def _run_model(self) -> None:
        if self.original_audio is None or self.media_info is None:
            return
        self.status_bar.setVisible(True)
        self.status_bar.setValue(10)
        self._proc_worker = ProcessingWorker(
            self.original_audio,
            TARGET_SR,
            self.stem_panel.current_model_id,
            self.media_info.path,
        )
        self._proc_worker.progress.connect(self.status_bar.setValue)
        self._proc_worker.finished_stems.connect(self._on_stems_ready)
        self._proc_worker.failed.connect(self._on_proc_failed)
        self._proc_worker.start()

    def _on_stems_ready(self, stems: Dict[str, np.ndarray]) -> None:
        self.status_bar.setVisible(False)
        self.stems = stems
        self._recompute_mix()

    def _on_proc_failed(self, err: str) -> None:
        self.status_bar.setVisible(False)
        QMessageBox.critical(self, "Processing Error", err)

    def _on_model_changed(self, _model_id: str) -> None:
        if self.original_audio is not None:
            self._run_model()

    def _recompute_mix(self) -> None:
        if self.original_audio is None:
            return
        mix = render_mixdown(
            self.original_audio,
            self.stems,
            self.stem_panel.gains,
            self.stem_panel.mutes,
            self.stem_panel.solos,
            self.stem_panel.params,
            self.stem_panel.current_model_id,
            bypass=self.bypass,
        )
        self.current_mix = mix
        self.player.set_buffer(mix, reset_pos=False)

        spec = MODELS_BY_ID[self.stem_panel.current_model_id]
        vis_stems = {}
        for s in spec.stems:
            if s.id in self.stems:
                vis_stems[s.id] = (s.label, s.color, self.stems[s.id] * self.stem_panel.gains.get(s.id, 1.0))

        duration = self.media_info.duration_seconds if self.media_info else 0.0
        self.waveform.set_audio(mix, duration, vis_stems)

    def _toggle_play(self) -> None:
        if self.original_audio is None:
            return
        playing = self.player.toggle()
        self.play_btn.setText("❚❚ Pause" if playing else "▶ Play")

    def _stop_play(self) -> None:
        self.player.stop()
        self.play_btn.setText("▶ Play")
        self.waveform.set_playhead(0.0)

    def _on_seek(self, sec: float) -> None:
        self.player.seek_seconds(sec)
        self.waveform.set_playhead(sec)
        if self._video_win and self._video_win.isVisible():
            self._video_win.update_timestamp(sec)

    def _on_bypass(self, checked: bool) -> None:
        self.bypass = checked
        self._recompute_mix()

    def _cycle_waveform_mode(self) -> None:
        mode = self.waveform.cycle_mode()
        self.wave_mode_btn.setText(mode.value)

    def _on_tick(self) -> None:
        if self.media_info is None:
            return
        pos = self.player.position_seconds
        dur = self.media_info.duration_seconds
        self.waveform.set_playhead(pos)
        self.time_lbl.setText(f"{self._fmt_time(pos)} / {self._fmt_time(dur)}")
        if not self.player.is_playing and self.play_btn.text().startswith("❚❚"):
            self.play_btn.setText("▶ Play")

    @staticmethod
    def _fmt_time(sec: float) -> str:
        m = int(sec // 60)
        s = sec % 60
        return f"{m:02d}:{s:04.1f}"

    def _show_file_info(self) -> None:
        if self.media_info:
            FileInfoWindow(self.media_info, lang=self.lang, parent=self).exec()

    def _toggle_video_window(self) -> None:
        if not self.media_info or not self.media_info.has_video:
            return
        if self._video_win is None:
            self._video_win = VideoWindow(self.media_info.path, parent=self)
        self._video_win.show()
        self._video_win.update_timestamp(self.player.position_seconds)

    def _show_settings(self) -> None:
        dlg = SettingsWindow(self.device_index, self.lang, parent=self)
        dlg.device_selected.connect(self._on_device_selected)
        dlg.language_selected.connect(self._on_language_selected)
        dlg.exec()

    def _on_device_selected(self, dev_idx: Optional[int]) -> None:
        self.device_index = dev_idx
        try:
            self.player.set_device(dev_idx)
        except Exception as exc:
            QMessageBox.warning(self, tr(self.lang, "settings"), str(exc))

    def _on_language_selected(self, lang: str) -> None:
        self.lang = lang
        self.import_btn.setText(tr(lang, "import"))
        if self.media_info is None:
            self.file_lbl.setText(tr(lang, "no_file_loaded"))
        self.info_btn.setText(tr(lang, "file_info"))
        self.video_btn.setText(tr(lang, "video_preview"))
        self.settings_btn.setText(tr(lang, "settings"))
        self.export_btn.setText(tr(lang, "export"))
        self.bypass_btn.setText(tr(lang, "bypass"))
        self.waveform.set_drop_texts(tr(lang, "drop_title"), tr(lang, "drop_subtitle"))

    def _show_export(self) -> None:
        if self.media_info is None or self.original_audio is None:
            return
        dlg = ExportWindow(
            media_info=self.media_info,
            sample_rate=TARGET_SR,
            original=self.original_audio,
            stems=self.stems,
            gains=self.stem_panel.gains,
            mutes=self.stem_panel.mutes,
            solos=self.stem_panel.solos,
            params=self.stem_panel.params,
            model_id=self.stem_panel.current_model_id,
            bypass=self.bypass,
            lang=self.lang,
            parent=self,
        )
        dlg.exec()

    def closeEvent(self, event) -> None:
        self.player.shutdown()
        super().closeEvent(event)
