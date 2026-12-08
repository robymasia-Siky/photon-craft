"""Neural audio separation & voice restoration engine backed by audio-separator (GPU/CUDA).

Uses real pretrained neural models:
- BS-Roformer (model_bs_roformer_ep_317_sdr_12.9755.ckpt)
- HTDemucs / HTDemucs-FT (htdemucs.yaml / htdemucs_ft.yaml)
- MDX23C DrumSep (MDX23C-DrumSep-aufr33-jarredou.ckpt)
- Mel-Roformer Denoise (denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt)
- BS-Roformer DeReverb (deverb_bs_roformer_8_384dim_10depth.ckpt)
"""

import hashlib
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy import signal
import soundfile as sf

from .models_catalog import MODELS_BY_ID, WorkflowFamily


def get_cache_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PhotonCraft" / "cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_models_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "PhotonCraft" / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_cache_size_mb() -> float:
    total = 0
    cache_dir = get_cache_dir()
    for p in cache_dir.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total / (1024.0 * 1024.0)


def clear_cache() -> float:
    cache_dir = get_cache_dir()
    freed_mb = get_cache_size_mb()
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
    return freed_mb


def _cache_key(source_path: str, model_id: str, sample_rate: int) -> str:
    p = Path(source_path)
    stat = p.stat() if p.exists() else None
    raw = f"neural_v1|{source_path}|{stat.st_size if stat else 0}|{stat.st_mtime_ns if stat else 0}|{model_id}|{sample_rate}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _align_audio(arr: np.ndarray, target_len: int, src_sr: int, target_sr: int) -> np.ndarray:
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]

    if src_sr != target_sr and len(arr) > 0:
        new_len = max(1, int(round(len(arr) * target_sr / float(src_sr))))
        arr = signal.resample(arr, new_len, axis=0)

    arr = arr.astype(np.float32, copy=False)
    if len(arr) > target_len:
        return arr[:target_len]
    if len(arr) < target_len:
        return np.pad(arr, ((0, target_len - len(arr)), (0, 0)))
    return arr


def _run_separator(input_wav: Path, model_filename: str, out_dir: Path) -> Dict[str, Path]:
    """Run audio-separator on input_wav and return {stem_tag_lower: output_wav_path}."""
    from audio_separator.separator import Separator

    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(get_models_dir()),
        output_dir=str(out_dir),
        output_format="WAV",
    )
    sep.load_model(model_filename=model_filename)
    out_files: List[str] = sep.separate(str(input_wav))

    result: Dict[str, Path] = {}
    for f in out_files:
        p = Path(f)
        if not p.is_absolute():
            p = out_dir / p
        name_l = p.stem.lower()
        # audio-separator appends _(StemName)_model...
        for tag in (
            "vocals",
            "instrumental",
            "bass",
            "drums",
            "other",
            "kick",
            "snare",
            "toms",
            "hh",
            "ride",
            "crash",
            "dry",
            "noreverb",
            "reverb",
            "no reverb",
        ):
            if f"({tag})" in name_l:
                result[tag] = p
                break
        else:
            result[name_l] = p
    return result


def _load_stem(path: Path, target_len: int, target_sr: int) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return _align_audio(data, target_len, sr, target_sr)


def _process_neural(
    audio: np.ndarray,
    sr: int,
    model_id: str,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict[str, np.ndarray]:
    n = len(audio)
    with tempfile.TemporaryDirectory(prefix="photon_sep_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "input.wav"
        sf.write(str(in_wav), np.clip(audio, -1.0, 1.0), sr)

        if progress_cb:
            progress_cb(0.2)

        if model_id == "voice_separator_2":
            out = _run_separator(in_wav, "model_bs_roformer_ep_317_sdr_12.9755.ckpt", tmp_dir)
            return {
                "voice": _load_stem(out["vocals"], n, sr),
                "music": _load_stem(out["instrumental"], n, sr),
            }

        if model_id == "scnet":
            out = _run_separator(in_wav, "htdemucs.yaml", tmp_dir)
            return {
                "vocals": _load_stem(out["vocals"], n, sr),
                "bass": _load_stem(out["bass"], n, sr),
                "drums": _load_stem(out["drums"], n, sr),
                "other": _load_stem(out["other"], n, sr),
            }

        if model_id == "music4_hq":
            out = _run_separator(in_wav, "htdemucs_ft.yaml", tmp_dir)
            return {
                "voice": _load_stem(out["vocals"], n, sr),
                "bass": _load_stem(out["bass"], n, sr),
                "drums": _load_stem(out["drums"], n, sr),
                "other": _load_stem(out["other"], n, sr),
            }

        if model_id == "bs_roformer":
            stage1 = tmp_dir / "s1"
            stage1.mkdir()
            out1 = _run_separator(in_wav, "model_bs_roformer_ep_317_sdr_12.9755.ckpt", stage1)
            vocals = _load_stem(out1["vocals"], n, sr)
            if progress_cb:
                progress_cb(0.55)
            stage2 = tmp_dir / "s2"
            stage2.mkdir()
            out2 = _run_separator(out1["instrumental"], "htdemucs_ft.yaml", stage2)
            return {
                "vocals": vocals,
                "bass": _load_stem(out2["bass"], n, sr),
                "drums": _load_stem(out2["drums"], n, sr),
                "other": _load_stem(out2["other"], n, sr),
            }

        if model_id == "bandit_v2":
            out = _run_separator(in_wav, "htdemucs.yaml", tmp_dir)
            bass = _load_stem(out["bass"], n, sr)
            other = _load_stem(out["other"], n, sr)
            return {
                "voice": _load_stem(out["vocals"], n, sr),
                "music": np.clip(bass + other, -1.0, 1.0),
                "effects": _load_stem(out["drums"], n, sr),
            }

        if model_id == "drumsep":
            out = _run_separator(in_wav, "MDX23C-DrumSep-aufr33-jarredou.ckpt", tmp_dir)
            ride = _load_stem(out["ride"], n, sr) if "ride" in out else np.zeros_like(audio)
            crash = _load_stem(out["crash"], n, sr) if "crash" in out else np.zeros_like(audio)
            return {
                "kick": _load_stem(out["kick"], n, sr),
                "snare": _load_stem(out["snare"], n, sr),
                "toms": _load_stem(out["toms"], n, sr),
                "hihat": _load_stem(out["hh"], n, sr),
                "cymbals": np.clip(ride + crash, -1.0, 1.0),
            }

        if model_id == "voice_enhance":
            out = _run_separator(in_wav, "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", tmp_dir)
            dry = _load_stem(out["dry"], n, sr)
            noise = _load_stem(out["other"], n, sr) if "other" in out else np.clip(audio - dry, -1.0, 1.0)
            return {
                "mic": dry,
                "room": np.zeros_like(audio),
                "noise": noise,
            }

        # voice_enhance_hq / voice_restore_design: Mel-Roformer Denoise -> BS-Roformer DeReverb
        stage1 = tmp_dir / "denoise"
        stage1.mkdir()
        out1 = _run_separator(in_wav, "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", stage1)
        dry_denoised = _load_stem(out1["dry"], n, sr)
        noise = _load_stem(out1["other"], n, sr) if "other" in out1 else np.clip(audio - dry_denoised, -1.0, 1.0)
        if progress_cb:
            progress_cb(0.6)

        stage2 = tmp_dir / "dereverb"
        stage2.mkdir()
        out2 = _run_separator(out1["dry"], "deverb_bs_roformer_8_384dim_10depth.ckpt", stage2)
        mic = _load_stem(out2["noreverb"], n, sr)
        room = _load_stem(out2["reverb"], n, sr) if "reverb" in out2 else np.clip(dry_denoised - mic, -1.0, 1.0)
        return {
            "mic": mic,
            "room": room,
            "noise": noise,
        }


def process_stems(
    audio: np.ndarray,
    sr: int,
    model_id: str,
    source_path: Optional[str] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Dict[str, np.ndarray]:
    """Run neural stem separation or voice restoration with on-disk caching."""
    if model_id not in MODELS_BY_ID:
        raise ValueError(f"Unknown model: {model_id}")

    cache_file = None
    if source_path:
        key = _cache_key(source_path, model_id, sr)
        cache_file = get_cache_dir() / f"{key}.npz"
        if cache_file.exists():
            if progress_cb:
                progress_cb(1.0)
            with np.load(cache_file) as data:
                return {k: data[k] for k in data.files}

    if progress_cb:
        progress_cb(0.1)

    stems = _process_neural(audio, sr, model_id, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(0.95)

    if cache_file is not None:
        np.savez(cache_file, **stems)

    if progress_cb:
        progress_cb(1.0)
    return stems


def render_mixdown(
    original: np.ndarray,
    stems: Dict[str, np.ndarray],
    gains: Dict[str, float],
    mutes: Dict[str, bool],
    solos: Dict[str, bool],
    params: Dict[str, float],
    model_id: str,
    bypass: bool = False,
) -> np.ndarray:
    """Mix stems according to gains, mute/solo, and voice enhancement parameters."""
    if bypass or not stems:
        return original.copy()

    spec = MODELS_BY_ID[model_id]
    any_solo = any(solos.values())

    if spec.family == WorkflowFamily.VOICE_ENHANCE and "mic" in stems:
        strength = params.get("strength", 70.0) / 100.0
        rm_room = params.get("remove-room", 50.0) / 100.0
        rm_noise = params.get("remove-noise", 65.0) / 100.0
        level_db = params.get("level", 0.0)
        mic_tone = params.get("mic-tone", 0.0) / 100.0

        mic_gain = gains.get("mic", 1.0)
        room_gain = gains.get("room", max(0.0, 1.0 - rm_room * strength))
        noise_gain = gains.get("noise", max(0.0, 1.0 - rm_noise * strength))

        effective = {"mic": mic_gain, "room": max(0.0, room_gain), "noise": max(0.0, noise_gain)}
        out = np.zeros_like(original)
        for k, buf in stems.items():
            if mutes.get(k, False):
                continue
            if any_solo and not solos.get(k, False):
                continue
            out += buf * effective.get(k, 1.0)

        if abs(mic_tone) > 0.02:
            diff = np.diff(out, axis=0, prepend=out[:1])
            out = out + diff * (0.25 * mic_tone)

        lin_gain = 10.0 ** (level_db / 20.0)
        return np.clip(out * lin_gain, -1.0, 1.0)

    out = np.zeros_like(original)
    for k, buf in stems.items():
        if mutes.get(k, False):
            continue
        if any_solo and not solos.get(k, False):
            continue
        out += buf * gains.get(k, 1.0)
    return np.clip(out, -1.0, 1.0)
