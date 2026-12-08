# Photon Craft

**Photon Craft** is a desktop audio/video stem-separation and voice-restoration application built in Python (`PySide6`, `PyAV`, `sounddevice`) and powered by GPU-accelerated open-source neural models via `audio-separator` (PyTorch CUDA).

---

## Origins & Provenance

Photon Craft was created as an independent recreation of **iZotope Photon 2027** (Boris FX / Artel Software Inc) after inspecting the shipped Windows binary (`iZotope Photon 2027.exe`) in **Deep mode** with **[Craft Anything](https://github.com/storytold/craft-anything)** (`v0.6.1` MCP).

### Architectural Findings from iZotope Photon 2027

Inspection of the original Windows x64 executable revealed the following design, which guided Photon Craft's feature set and UI:

| Layer | Original (`iZotope Photon 2027.exe`) | Photon Craft Recreation |
|---|---|---|
| **UI & State** | JUCE `v8.0.10` (Direct2D swap chain) with `lager` / `immer` reactive state | `PySide6` (Qt 6) dark workstation UI (`1352x540` default window) |
| **Media I/O** | FFmpeg (`avcodec-61`, `avformat-61`, `avutil-59`, `swresample-5`, `swscale-8`) | `PyAV` (`av`) + `soundfile` + bundled `ffmpeg` (`imageio-ffmpeg`) |
| **Audio Playback** | Windows Audio / JUCE `AudioDeviceManager` | `sounddevice` with live output device selection |
| **AI Inference** | ONNX Runtime (DirectML / CUDA / CPU) | `audio-separator` + `torch` (CUDA 13.0) + `onnxruntime-gpu` |
| **Workflows** | Stem Separation & Voice Enhance / Restore | All 9 models mapped to open-source neural checkpoints |
| **Stem Palette** | 6-color ARGB palette extracted from `.rdata` | Exact hex palette (`#709c6d`, `#5098e8`, `#d9904a`, `#738cf2`, `#acb64d`, `#6abb66`) |

> **Note:** Photon Craft does not contain any proprietary code or model weights from Boris FX / iZotope. All separation and voice-restoration models use open-source pretrained checkpoints downloaded on demand by `audio-separator`.

---

## Supported Models

### Stem Separation

| Model in UI | Stems | Neural Backend |
|---|---|---|
| **BS-Roformer** | `Vocals`, `Bass`, `Drums`, `Other` | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (Vocals) + `htdemucs_ft.yaml` (Bass/Drums/Other) |
| **SCNet** | `Vocals`, `Bass`, `Drums`, `Other` | `htdemucs.yaml` |
| **Music 4 HQ** | `Voice`, `Bass`, `Drums`, `Other` | `htdemucs_ft.yaml` |
| **Bandit v2** | `Voice`, `Music`, `Effects` | `htdemucs.yaml` |
| **Voice Separator 2** | `Voice`, `Music` | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` |
| **Drumsep** | `Kick`, `Snare`, `Toms`, `Hi-Hat`, `Cymbals` | `MDX23C-DrumSep-aufr33-jarredou.ckpt` |

### Voice Enhance / Restore

| Model in UI | Stems & Parameters | Neural Backend |
|---|---|---|
| **Voice Enhance** | `Mic`, `Room`, `Noise` · `Strength`, `Mic Tone`, `Phase`, `Level` | `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt` |
| **Voice Enhance HQ** | `Mic`, `Room`, `Noise` · `Strength`, `Remove Room`, `Remove Noise`, `Mic Tone`, `Level` | `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt` + `deverb_bs_roformer_8_384dim_10depth.ckpt` |
| **Voice Restore Design** | `Mic`, `Room`, `Noise` · `Algorithm 2–3`, `Remove Room`, `Remove Noise`, `Mic Tone`, `Level` | `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt` + `deverb_bs_roformer_8_384dim_10depth.ckpt` |

---

## Features

- **Drag-and-Drop Media Loading:** Supports WAV, MP3, FLAC, AIFF, OGG, MP4, MOV, MKV (rejects clips shorter than `0.5s`, matching Photon's constraint).
- **Multi-Mode Waveform Display:** Cycle between `Mono`, `Stereo`, and color-coded `Multi`-stem lanes with click/drag scrubbing and time ruler.
- **Real-Time Stem Mixer:** Per-stem gain (`0%–200%`), Mute (`M`), Solo (`S`), and global `Bypass` (`Space` to Play/Pause, `Ctrl+O` to Open).
- **Video Preview & File Info:** Inspect audio sample rate, channel count, bit depth, codec, video resolution, aspect ratio, FPS, and preview video frames at the current playhead.
- **Export Stems & Video:** Export individual stems (`All`) or summed `Mixdown` to `WAV`, `FLAC`, `AIFF`, `MP3`, or `Video (same format as source)` (remuxing the original video stream with the processed mixdown).
- **Disk Cache & Settings:** Caches processed stems in `%LOCALAPPDATA%\PhotonCraft\cache` and downloaded neural weights in `%LOCALAPPDATA%\PhotonCraft\models`; includes output device switching and `English` / `Italiano` UI translation.

---

## Project Structure

```text
photon-craft/
├── pyproject.toml                  # Dependencies & PyTorch CUDA 13.0 index
├── src/photon_craft/
│   ├── main.py                     # Application entry point
│   ├── models_catalog.py           # 9 models, workflows, parameters, stem colors
│   ├── dsp_engine.py               # Neural separation pipeline & mixdown renderer
│   ├── media_io.py                 # PyAV/soundfile decoding, video frame extraction, export
│   ├── audio_player.py             # Real-time sounddevice playback & device switching
│   ├── i18n.py                     # English & Italiano UI strings
│   └── ui/
│       ├── main_window.py          # MainWindow, TopNavBar, TransportBar, workers
│       ├── waveform_widget.py      # Mono/Stereo/Multi waveform & drop zone
│       ├── stem_panel.py           # Model selector, stem sliders, M/S, voice params
│       ├── dialogs.py              # FileInfoWindow, SettingsWindow, ExportWindow, VideoWindow
│       └── theme.py                # Dark JUCE-inspired QSS stylesheet
└── tests/
    └── test_photon_craft.py        # Unit & headless UI tests
```

---

## Requirements & Setup

- **OS:** Windows x64
- **GPU:** NVIDIA GPU with CUDA support recommended (tested on NVIDIA GeForce RTX 4060 with PyTorch `cu130`)
- **Tools:** Python 3.12 and [`uv`](https://docs.astral.sh/uv/)

```powershell
git clone https://github.com/robymasia-Siky/photon-craft.git
cd photon-craft
uv sync
uv run photon-craft
```

## Running Tests

```powershell
uv run python -m unittest discover -s tests -v
```
