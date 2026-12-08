<p align="center">
  <img src="docs/images/banner.png" alt="Photon Craft — AI Audio Stem Separation & Voice Restoration" width="100%">
</p>

<h1 align="center">Photon Craft</h1>

<p align="center">
  <b>GPU-accelerated desktop workstation for AI audio/video stem separation and voice restoration.</b><br>
  Built with Python, PySide6, PyAV, and neural models (BS-Roformer, HTDemucs, MDX23C DrumSep, Mel-Roformer).
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="PySide6 Qt6" src="https://img.shields.io/badge/UI-PySide6%20(Qt6)-41cd52?style=flat-square&logo=qt&logoColor=white">
  <img alt="PyTorch CUDA 13.0" src="https://img.shields.io/badge/PyTorch-CUDA%2013.0-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Windows x64" src="https://img.shields.io/badge/Platform-Windows%20x64-0078d4?style=flat-square&logo=windows&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/Package%20Manager-uv-de5fe9?style=flat-square">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#origins--provenance">Origins &amp; Provenance</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#requirements--setup">Installation</a> ·
  <a href="#project-structure">Architecture</a>
</p>

<br>

<p align="center">
  <img src="docs/images/screenshot.png" alt="Photon Craft main window showing BS-Roformer 4-stem separation with color-coded Multi waveforms and real-time mixer" width="100%">
  <br>
  <sub>Photon Craft running <b>BS-Roformer</b> 4-stem separation with color-coded Multi-stem waveforms, Mute/Solo controls, and real-time playback.</sub>
</p>

---

## Features

<table>
  <tr>
    <td width="25%" valign="top">
      <h3>🎚️ Studio Neural Stems</h3>
      Separate music into <b>Vocals, Bass, Drums, Other</b>, broadcast <b>Voice / Music / Effects</b>, or 5-part <b>Drumsep</b> using BS-Roformer, HTDemucs, and MDX23C on GPU.
    </td>
    <td width="25%" valign="top">
      <h3>🎙️ Voice Restoration</h3>
      Clean dialogue with <b>Mel-Roformer Denoise</b> and <b>BS-Roformer DeReverb</b>, exposing independent <b>Mic</b>, <b>Room</b>, and <b>Noise</b> stems plus tone and level controls.
    </td>
    <td width="25%" valign="top">
      <h3>🎬 Audio &amp; Video I/O</h3>
      Drag-and-drop WAV, MP3, FLAC, AIFF, OGG, MP4, MOV, and MKV via PyAV. Inspect media metadata, preview video frames, and export stems or remuxed video.
    </td>
    <td width="25%" valign="top">
      <h3>⚡ Real-Time Mixer</h3>
      Cycle <b>Mono / Stereo / Multi</b> waveform views, scrub the timeline, toggle per-stem Mute/Solo/Gain (<code>0–200%</code>), A/B Bypass, and switch audio output devices.
    </td>
  </tr>
</table>

---

## Origins & Provenance

**Photon Craft** was created as an independent recreation of **iZotope Photon 2027** (Boris FX / Artel Software Inc) after inspecting the shipped Windows binary (`iZotope Photon 2027.exe`) in **Deep mode** with **[Craft Anything](https://github.com/storytold/craft-anything)** (`v0.6.1` MCP).

### Architectural Findings from `iZotope Photon 2027.exe`

| Layer | Original (`iZotope Photon 2027.exe`) | Photon Craft Recreation |
|---|---|---|
| **UI & State** | JUCE `v8.0.10` (Direct2D swap chain) + `lager` / `immer` | `PySide6` (Qt 6) dark workstation UI (`1352x540` default window) |
| **Media I/O** | FFmpeg (`avcodec-61`, `avformat-61`, `avutil-59`, `swresample-5`, `swscale-8`) | `PyAV` (`av`) + `soundfile` + bundled `ffmpeg` (`imageio-ffmpeg`) |
| **Audio Playback** | Windows Audio / JUCE `AudioDeviceManager` | `sounddevice` with live output device selection |
| **AI Inference** | ONNX Runtime (DirectML / CUDA / CPU) | `audio-separator` + `torch` (CUDA 13.0) + `onnxruntime-gpu` |
| **Workflows** | Stem Separation & Voice Enhance / Restore | All 9 models mapped to open-source neural checkpoints |
| **Stem Palette** | 6-color ARGB palette extracted from `.rdata` | Exact hex palette (`#709c6d`, `#5098e8`, `#d9904a`, `#738cf2`, `#acb64d`, `#6abb66`) |

> [!NOTE]
> Photon Craft contains **no proprietary code or model weights** from Boris FX / iZotope. All separation and voice-restoration models use open-source pretrained checkpoints downloaded on demand by `audio-separator`.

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

Processed stems are cached in `%LOCALAPPDATA%\PhotonCraft\cache` and neural checkpoints in `%LOCALAPPDATA%\PhotonCraft\models` (both manageable from **Settings → Cache Settings**).

### Running Tests

```powershell
uv run python -m unittest discover -s tests -v
```

---

## Project Structure

```text
photon-craft/
├── docs/images/
│   ├── banner.png                  # Repository banner
│   └── screenshot.png              # Application screenshot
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
