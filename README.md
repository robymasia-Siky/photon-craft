# Photon Craft

Desktop audio/video stem separation and voice restoration application (built with Python, PySide6, PyAV, and GPU-accelerated neural models via `audio-separator`).

## Features

- **Stem Separation:** BS-Roformer, SCNet / HTDemucs, Music 4 HQ (HTDemucs-FT), Bandit v2, Voice Separator 2, Drumsep (Kick, Snare, Toms, Hi-Hat, Cymbals).
- **Voice Enhance / Restore:** Mel-Roformer Denoise + BS-Roformer DeReverb (`Mic`, `Room`, `Noise` stems + tone/level controls).
- **Media I/O:** Audio & video decoding/export via PyAV (`WAV`, `FLAC`, `AIFF`, `MP3`, and `Video (same format as source)`), File Info, and Video Preview.
- **Visualization & Playback:** Mono / Stereo / Multi-stem color-coded waveform view, real-time `sounddevice` playback with output device selection, disk cache management, and EN/IT localization.

## Requirements

- Windows x64 (NVIDIA GPU with CUDA recommended)
- Python 3.12 and `uv`

## Setup & Run

```powershell
uv sync
uv run photon-craft
```

## Tests

```powershell
uv run python -m unittest discover -s tests -v
```
