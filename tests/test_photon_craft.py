"""Automated verification tests for Photon Craft."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from photon_craft.dsp_engine import process_stems, render_mixdown
from photon_craft.media_io import export_audio_file, load_media
from photon_craft.models_catalog import MODELS, MODELS_BY_ID


def _make_test_audio(sr: int = 44100, duration: float = 1.2) -> np.ndarray:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    bass = 0.25 * np.sin(2.0 * np.pi * 80.0 * t)
    vocal = 0.25 * np.sin(2.0 * np.pi * 650.0 * t)
    hihat = 0.1 * np.sin(2.0 * np.pi * 7500.0 * t) * ((np.arange(len(t)) % 4410) < 200)
    left = bass + vocal + hihat
    right = bass + vocal * 0.9 - hihat
    return np.stack([left, right], axis=1).astype(np.float32)


class TestPhotonCraft(unittest.TestCase):
    def test_catalog_contains_all_nine_models(self):
        self.assertEqual(len(MODELS), 9)
        for key in (
            "bs_roformer",
            "scnet",
            "music4_hq",
            "bandit_v2",
            "voice_separator_2",
            "drumsep",
            "voice_enhance",
            "voice_enhance_hq",
            "voice_restore_design",
        ):
            self.assertIn(key, MODELS_BY_ID)

    def test_stem_separation_models_and_mixdown(self):
        from unittest.mock import patch

        sr = 44100
        audio = _make_test_audio(sr, 1.0)

        def fake_sep(input_wav: Path, model_filename: str, out_dir: Path):
            out = {}
            for tag in ("vocals", "instrumental", "bass", "drums", "other", "kick", "snare", "toms", "hh", "ride", "crash", "dry", "noreverb", "reverb"):
                p = out_dir / f"test_({tag}).wav"
                sf.write(str(p), audio * 0.25, sr)
                out[tag] = p
            return out

        with patch("photon_craft.dsp_engine._run_separator", side_effect=fake_sep):
            for mid in ("bs_roformer", "bandit_v2", "voice_separator_2", "drumsep", "voice_enhance_hq"):
                stems = process_stems(audio, sr, mid, source_path=None)
                expected_ids = {s.id for s in MODELS_BY_ID[mid].stems}
                self.assertEqual(set(stems.keys()), expected_ids)
                for buf in stems.values():
                    self.assertEqual(buf.shape, audio.shape)

                gains = {k: 1.0 for k in stems}
                mutes = {k: False for k in stems}
                solos = {k: False for k in stems}
                mix = render_mixdown(audio, stems, gains, mutes, solos, {}, mid, bypass=False)
                self.assertEqual(mix.shape, audio.shape)
                bypassed = render_mixdown(audio, stems, gains, mutes, solos, {}, mid, bypass=True)
                np.testing.assert_allclose(bypassed, audio, atol=1e-6)

    def test_media_io_roundtrip_and_short_file_rejection(self):
        sr = 44100
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            audio = _make_test_audio(sr, 1.0)
            sf.write(str(wav_path), audio, sr)
            loaded, info = load_media(str(wav_path), target_sr=sr)
            self.assertGreater(len(loaded), sr * 0.9)
            self.assertEqual(info.channels, 2)
            self.assertFalse(info.has_video)

            mp3_path = Path(tmp) / "out.mp3"
            export_audio_file(loaded, sr, str(mp3_path), "MP3")
            self.assertTrue(mp3_path.exists())
            self.assertGreater(mp3_path.stat().st_size, 1000)

            short_path = Path(tmp) / "short.wav"
            sf.write(str(short_path), audio[: int(sr * 0.2)], sr)
            with self.assertRaises(ValueError):
                load_media(str(short_path), target_sr=sr)

    def test_ui_headless_instantiation(self):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from photon_craft.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        self.assertEqual(win.width(), 1352)
        win.close()


if __name__ == "__main__":
    unittest.main()
