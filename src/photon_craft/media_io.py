"""Media I/O (audio & video decoding, metadata inspection, and stem/video export)."""

from dataclasses import dataclass
from fractions import Fraction
import math
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import av
import numpy as np
import soundfile as sf


MIN_DURATION_SECONDS = 0.5


@dataclass
class MediaInfo:
    path: str
    file_size_bytes: int
    duration_seconds: float
    sample_rate: int
    channels: int
    bit_depth: str
    audio_codec: str
    has_video: bool
    video_width: Optional[int] = None
    video_height: Optional[int] = None
    video_aspect: Optional[str] = None
    video_codec: Optional[str] = None
    video_fps: Optional[float] = None


def _gcd_aspect(w: int, h: int) -> str:
    if w <= 0 or h <= 0:
        return "N/A"
    g = math.gcd(w, h)
    return f"{w // g}:{h // g}"


def load_media(path: str, target_sr: int = 44100) -> Tuple[np.ndarray, MediaInfo]:
    """Load an audio or video file into float32 stereo/mono array shape (samples, 2) at target_sr."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    file_size = p.stat().st_size

    with av.open(str(p)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("The file format is not supported (no audio stream found).")

        a_stream = audio_streams[0]
        orig_sr = int(a_stream.rate or target_sr)
        orig_ch = int(a_stream.channels or 2)
        a_codec = a_stream.codec_context.name if a_stream.codec_context else "unknown"
        fmt_name = a_stream.format.name if a_stream.format else ""
        bit_depth = "32-bit float" if "flt" in fmt_name else ("24-bit" if "s32" in fmt_name else "16-bit")

        video_streams = [s for s in container.streams if s.type == "video"]
        has_video = len(video_streams) > 0
        v_w = v_h = None
        v_aspect = v_codec = None
        v_fps = None
        if has_video:
            v_stream = video_streams[0]
            v_w = int(v_stream.codec_context.width or 0)
            v_h = int(v_stream.codec_context.height or 0)
            v_aspect = _gcd_aspect(v_w, v_h)
            v_codec = v_stream.codec_context.name
            if v_stream.average_rate:
                v_fps = float(v_stream.average_rate)

        resampler = av.AudioResampler(format="flt", layout="stereo", rate=target_sr)
        chunks = []
        for frame in container.decode(a_stream):
            resampled = resampler.resample(frame)
            for rf in resampled:
                arr = rf.to_ndarray()
                # av flt stereo can be (1, 2*N) or (2, N) depending on planar/packed
                if arr.ndim == 2 and arr.shape[0] == 1:
                    arr = arr.reshape(-1, 2)
                elif arr.ndim == 2 and arr.shape[0] == 2:
                    arr = arr.T
                chunks.append(arr.astype(np.float32, copy=False))

        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            if arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr.reshape(-1, 2)
            elif arr.ndim == 2 and arr.shape[0] == 2:
                arr = arr.T
            chunks.append(arr.astype(np.float32, copy=False))

    if not chunks:
        raise ValueError("The file format is not supported (empty audio).")

    audio = np.concatenate(chunks, axis=0)
    duration = len(audio) / float(target_sr)
    if duration < MIN_DURATION_SECONDS:
        raise ValueError("Photon doesn't support files with length less than 0.5 seconds.")

    info = MediaInfo(
        path=str(p),
        file_size_bytes=file_size,
        duration_seconds=duration,
        sample_rate=orig_sr,
        channels=orig_ch,
        bit_depth=bit_depth,
        audio_codec=a_codec,
        has_video=has_video,
        video_width=v_w,
        video_height=v_h,
        video_aspect=v_aspect,
        video_codec=v_codec,
        video_fps=v_fps,
    )
    return audio, info


def extract_video_frame(path: str, timestamp_sec: float) -> Optional[np.ndarray]:
    """Return an RGB uint8 numpy array (H, W, 3) near timestamp_sec, or None."""
    try:
        with av.open(path) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return None
            v_stream = v_streams[0]
            if v_stream.time_base and timestamp_sec > 0:
                pts = int(timestamp_sec / float(v_stream.time_base))
                container.seek(max(0, pts), stream=v_stream, backward=True, any_frame=False)
            for frame in container.decode(v_stream):
                return frame.to_ndarray(format="rgb24")
    except Exception:
        return None
    return None


def export_audio_file(audio: np.ndarray, sample_rate: int, out_path: str, fmt: str) -> None:
    """Export float32 (N, 2) audio to WAV, FLAC, AIFF, or MP3."""
    fmt_upper = fmt.upper()
    clipped = np.clip(audio, -1.0, 1.0)
    if fmt_upper in ("WAV", "FLAC", "AIFF"):
        sf.write(out_path, clipped, sample_rate, format=fmt_upper)
        return

    # MP3 via PyAV
    with av.open(out_path, mode="w") as container:
        stream = container.add_stream("libmp3lame", rate=sample_rate)
        stream.layout = "stereo"
        stream.bit_rate = 320000
        block = 1152
        for start in range(0, len(clipped), block):
            chunk = clipped[start : start + block]
            if len(chunk) == 0:
                continue
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(chunk.T), format="fltp", layout="stereo"
            )
            frame.sample_rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def export_video_with_audio(
    source_video_path: str,
    audio: np.ndarray,
    sample_rate: int,
    out_path: str,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> None:
    """Remux original video stream with processed audio into out_path."""
    clipped = np.clip(audio, -1.0, 1.0)
    with av.open(source_video_path, mode="r") as in_container, av.open(out_path, mode="w") as out_container:
        in_v = next((s for s in in_container.streams if s.type == "video"), None)
        if in_v is None:
            raise ValueError("Source file has no video stream.")

        out_v = out_container.add_stream(in_v.codec_context.name, rate=in_v.average_rate or Fraction(30, 1))
        out_v.width = in_v.codec_context.width
        out_v.height = in_v.codec_context.height
        out_v.pix_fmt = in_v.codec_context.pix_fmt or "yuv420p"

        out_a = out_container.add_stream("aac", rate=sample_rate)
        out_a.layout = "stereo"
        out_a.bit_rate = 256000

        total_frames = in_v.frames or 0
        for idx, frame in enumerate(in_container.decode(in_v)):
            frame.pts = None
            for packet in out_v.encode(frame):
                out_container.mux(packet)
            if progress_cb and total_frames > 0 and idx % 10 == 0:
                progress_cb(min(0.8, (idx / total_frames) * 0.8))

        for packet in out_v.encode(None):
            out_container.mux(packet)

        block = 1024
        for start in range(0, len(clipped), block):
            chunk = clipped[start : start + block]
            aframe = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(chunk.T), format="fltp", layout="stereo"
            )
            aframe.sample_rate = sample_rate
            for packet in out_a.encode(aframe):
                out_container.mux(packet)
        for packet in out_a.encode(None):
            out_container.mux(packet)

        if progress_cb:
            progress_cb(1.0)


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.2f} MB"
    return f"{num_bytes / (1024 ** 3):.2f} GB"
