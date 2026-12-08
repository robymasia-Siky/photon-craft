"""Real-time audio playback engine using sounddevice."""

import threading
from typing import Callable, List, Optional, Tuple

import numpy as np
import sounddevice as sd


def list_output_devices() -> List[Tuple[int, str]]:
    """Return list of (device_index, display_name) for output-capable devices."""
    devices = sd.query_devices()
    out: List[Tuple[int, str]] = []
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] > 0:
            host_api = sd.query_hostapis(dev["hostapi"])["name"]
            out.append((idx, f"{host_api}:::{dev['name']}"))
    return out


class AudioPlayer:
    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = sample_rate
        self._buffer: Optional[np.ndarray] = None
        self._pos: int = 0
        self._playing: bool = False
        self._device_index: Optional[int] = None
        self._stream: Optional[sd.OutputStream] = None
        self._lock = threading.Lock()
        self._peak_cb: Optional[Callable[[float, float], None]] = None

    def set_buffer(self, audio: np.ndarray, reset_pos: bool = False) -> None:
        with self._lock:
            self._buffer = np.ascontiguousarray(audio, dtype=np.float32)
            if reset_pos:
                self._pos = 0
            elif self._buffer is not None and self._pos >= len(self._buffer):
                self._pos = 0

    def set_device(self, device_index: Optional[int]) -> None:
        was_playing = self._playing
        self.pause()
        self._close_stream()
        self._device_index = device_index
        if was_playing:
            self.play()

    def set_peak_callback(self, cb: Callable[[float, float], None]) -> None:
        self._peak_cb = cb

    def _ensure_stream(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            device=self._device_index,
            callback=self._callback,
            blocksize=1024,
        )
        self._stream.start()

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        with self._lock:
            if not self._playing or self._buffer is None or len(self._buffer) == 0:
                outdata.fill(0.0)
                if self._peak_cb:
                    self._peak_cb(0.0, 0.0)
                return

            end = self._pos + frames
            buf_len = len(self._buffer)
            if end <= buf_len:
                chunk = self._buffer[self._pos : end]
                outdata[:] = chunk
                self._pos = end
            else:
                remain = max(0, buf_len - self._pos)
                if remain > 0:
                    outdata[:remain] = self._buffer[self._pos : buf_len]
                outdata[remain:] = 0.0
                self._pos = 0
                self._playing = False

            if self._peak_cb:
                peak_l = float(np.max(np.abs(outdata[:, 0])))
                peak_r = float(np.max(np.abs(outdata[:, 1])))
                self._peak_cb(peak_l, peak_r)

    def play(self) -> None:
        if self._buffer is None:
            return
        self._ensure_stream()
        with self._lock:
            self._playing = True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pos = 0

    def toggle(self) -> bool:
        if self._playing:
            self.pause()
            return False
        self.play()
        return True

    def seek_seconds(self, sec: float) -> None:
        with self._lock:
            if self._buffer is None:
                return
            idx = int(sec * self.sample_rate)
            self._pos = max(0, min(len(self._buffer) - 1, idx))

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def position_seconds(self) -> float:
        return self._pos / float(self.sample_rate)

    def shutdown(self) -> None:
        self.stop()
        self._close_stream()
