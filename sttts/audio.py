"""Unified sounddevice audio I/O: clean device discovery, stateful resampling, callback capture & playback."""

from __future__ import annotations

import collections
import io
import math
import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.signal
import sounddevice as sd
import soundfile as sf

TARGET_CAPTURE_SR = 16000
CAPTURE_FRAME_SAMPLES = 512  # 32ms @ 16kHz (matches Silero VAD v6)

_HOSTAPI_SHORT = {
    "MME": "MME",
    "Windows DirectSound": "DS",
    "Windows WASAPI": "WASAPI",
    "ASIO": "ASIO",
    "Windows WDM-KS": "WDM-KS",
}

# Preferred host API order on Windows for clean default device lists
_PREFERRED_HOSTAPIS = ("Windows DirectSound", "MME", "Windows WASAPI")

# Serialize PortAudio stream open/close/query operations across threads
_PA_LOCK = threading.RLock()


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    @property
    def label(self) -> str:
        return f"{self.index}: {self.name}"

    @property
    def labeled_with_api(self) -> str:
        short = _HOSTAPI_SHORT.get(self.hostapi, self.hostapi)
        return f"{self.index}: [{short}] {self.name}"


def _query_all_devices() -> tuple[list[dict], list[dict]]:
    with _PA_LOCK:
        return list(sd.query_devices()), list(sd.query_hostapis())


def list_device_objects(kind: str = "input", show_all_hostapis: bool = False) -> list[AudioDevice]:
    """Return filtered AudioDevice list for 'input' or 'output'."""
    try:
        devices, hostapis = _query_all_devices()
    except Exception:
        return []

    ch_key = "max_input_channels" if kind == "input" else "max_output_channels"

    preferred_api_idx: int | None = None
    if not show_all_hostapis:
        name_to_idx = {h["name"]: idx for idx, h in enumerate(hostapis)}
        for pref in _PREFERRED_HOSTAPIS:
            if pref in name_to_idx:
                hi = name_to_idx[pref]
                if any(d["hostapi"] == hi and d[ch_key] > 0 for d in devices):
                    preferred_api_idx = hi
                    break

    result: list[AudioDevice] = []
    for idx, d in enumerate(devices):
        if d[ch_key] <= 0:
            continue
        if preferred_api_idx is not None and d["hostapi"] != preferred_api_idx:
            continue
        ha_name = hostapis[d["hostapi"]]["name"] if d["hostapi"] < len(hostapis) else "Unknown"
        clean_name = " ".join(str(d["name"]).split())
        if not clean_name:
            continue
        result.append(
            AudioDevice(
                index=idx,
                name=clean_name,
                hostapi=ha_name,
                max_input_channels=int(d["max_input_channels"]),
                max_output_channels=int(d["max_output_channels"]),
                default_samplerate=float(d["default_samplerate"]),
            )
        )
    return result


def list_devices(kind: str = "input", show_all_hostapis: bool = False) -> list[str]:
    """Return display labels for audio devices."""
    devs = list_device_objects(kind, show_all_hostapis=show_all_hostapis)
    return [d.labeled_with_api if show_all_hostapis else d.label for d in devs]


def _strip_device_label(device_str: str) -> tuple[int | None, str, str]:
    """Parse 'N: [API] Name' or 'N: Name' -> (index_or_None, api_short_or_'', name)."""
    s = (device_str or "").strip()
    if not s or s.lower() in ("none", "off", "default", "(off)", "(disabled)"):
        return None, "", ""
    idx: int | None = None
    name = s
    pre, sep, tail = s.partition(":")
    if sep:
        try:
            idx = int(pre.strip())
            name = tail.strip()
        except ValueError:
            idx = None
    else:
        try:
            return int(s), "", ""
        except ValueError:
            pass

    api_short = ""
    if name.startswith("[") and "]" in name:
        bracket, _, rest = name[1:].partition("]")
        api_short = bracket.strip()
        name = rest.strip()
    return idx, api_short, name


def resolve_device_index(device_str: str, kind: str = "input", show_all_hostapis: bool = False) -> int | None:
    """Resolve a saved device label to a valid current sounddevice index, or None for system default.

    Robust against shifted device indices and legacy MME 31-char truncated names.
    """
    saved_idx, saved_api, saved_name = _strip_device_label(device_str)
    if saved_idx is None and not saved_name:
        return None

    preferred = list_device_objects(kind, show_all_hostapis=show_all_hostapis)
    all_devs = list_device_objects(kind, show_all_hostapis=True)

    if saved_name:
        saved_lower = saved_name.lower()

        # 1. Exact API + exact name match
        if saved_api:
            for d in all_devs:
                short = _HOSTAPI_SHORT.get(d.hostapi, d.hostapi)
                if short.lower() == saved_api.lower() and d.name.lower() == saved_lower:
                    return d.index

        # 2. Exact name match in preferred hostapi
        for d in preferred:
            if d.name.lower() == saved_lower:
                return d.index

        # 3. Prefix match in preferred hostapi (handles MME 31-char truncation cleanly)
        for d in preferred:
            dl = d.name.lower()
            if len(saved_lower) >= 12 and (dl.startswith(saved_lower) or saved_lower.startswith(dl)):
                return d.index

        # 4. Exact or prefix match across all devices
        for d in all_devs:
            dl = d.name.lower()
            if dl == saved_lower or (len(saved_lower) >= 12 and (dl.startswith(saved_lower) or saved_lower.startswith(dl))):
                return d.index

    # 5. Fallback to saved numeric index only if it is still valid for this direction
    if saved_idx is not None:
        valid_indices = {d.index for d in all_devs}
        if saved_idx in valid_indices:
            return saved_idx
    return None


def match_device_label(
    saved_str: str,
    available_labels: list[str],
    kind: str = "input",
    show_all: bool = False,
    fallback_first: bool = True,
) -> str:
    """Find the best matching current combo label for a saved device string."""
    if not saved_str:
        return (available_labels[0] if available_labels else "") if fallback_first else ""
    if saved_str in available_labels:
        return saved_str
    idx = resolve_device_index(saved_str, kind=kind, show_all_hostapis=show_all)
    if idx is not None:
        prefix = f"{idx}:"
        for lbl in available_labels:
            if lbl.startswith(prefix):
                return lbl
    return (available_labels[0] if available_labels else "") if fallback_first else ""


class StatefulResampler:
    """Click-free, bit-exact overlap-add polyphase FIR streaming resampler.

    Computes the Kaiser lowpass prototype once at construction and maintains
    both fractional-block input remainder and FIR overlap-add tail across chunks.
    """

    def __init__(self, src_sr: int, dst_sr: int) -> None:
        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr)
        g = math.gcd(self.src_sr, self.dst_sr)
        self.up = self.dst_sr // g
        self.down = self.src_sr // g
        self._passthrough = (self.up == self.down)
        if not self._passthrough:
            max_rate = max(self.up, self.down)
            half_len = 10 * max_rate
            h = scipy.signal.firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0)) * self.up
            self._h = h.astype(np.float32)
            # Group delay in output samples (half_len / down)
            self._initial_skip = half_len // self.down
        else:
            self._h = np.empty(0, dtype=np.float32)
            self._initial_skip = 0
        self._skipped = 0
        self._in_rem = np.empty(0, dtype=np.float32)
        self._tail = np.empty(0, dtype=np.float32)

    def reset(self) -> None:
        self._skipped = 0
        self._in_rem = np.empty(0, dtype=np.float32)
        self._tail = np.empty(0, dtype=np.float32)

    def _trim_initial_delay(self, out: np.ndarray) -> np.ndarray:
        if self._skipped >= self._initial_skip or out.size == 0:
            return out
        need = self._initial_skip - self._skipped
        if out.size <= need:
            self._skipped += out.size
            return np.empty(0, dtype=np.float32)
        self._skipped = self._initial_skip
        return out[need:]

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if self._passthrough or x.size == 0:
            return x
        if self._in_rem.size:
            x = np.concatenate([self._in_rem, x])
        n_blocks = x.size // self.down
        if n_blocks == 0:
            self._in_rem = x.copy()
            return np.empty(0, dtype=np.float32)
        use = n_blocks * self.down
        self._in_rem = x[use:].copy()

        y = scipy.signal.upfirdn(self._h, x[:use], up=self.up, down=self.down).astype(np.float32, copy=False)
        out_len = n_blocks * self.up
        if self._tail.size:
            n_ov = min(self._tail.size, y.size)
            y[:n_ov] += self._tail[:n_ov]
            if self._tail.size > y.size:
                new_tail = self._tail[y.size :].copy()
                if y.size > out_len:
                    rem_y = y[out_len:]
                    if rem_y.size > new_tail.size:
                        tmp = rem_y.copy()
                        tmp[: new_tail.size] += new_tail
                        new_tail = tmp
                    else:
                        new_tail[: rem_y.size] += rem_y
                self._tail = new_tail
                return self._trim_initial_delay(y[:out_len])
        self._tail = y[out_len:].copy()
        return self._trim_initial_delay(y[:out_len])

    def flush(self) -> np.ndarray:
        """Flush buffered remainder and FIR tail at end of stream."""
        if self._passthrough:
            return np.empty(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        if self._in_rem.size:
            pad_len = self.down - self._in_rem.size
            expected_out = int(round(self._in_rem.size * self.up / self.down))
            padded = np.concatenate([self._in_rem, np.zeros(pad_len, dtype=np.float32)])
            self._in_rem = np.empty(0, dtype=np.float32)
            y = scipy.signal.upfirdn(self._h, padded, up=self.up, down=self.down).astype(np.float32, copy=False)
            if self._tail.size:
                n_ov = min(self._tail.size, y.size)
                y[:n_ov] += self._tail[:n_ov]
            self._tail = np.empty(0, dtype=np.float32)
            # Emit samples corresponding to the real remainder + filter delay flush
            take = min(y.size, expected_out + self._initial_skip)
            parts.append(self._trim_initial_delay(y[:take]))
        elif self._tail.size:
            take = min(self._tail.size, self._initial_skip)
            tail_out = self._tail[:take].copy()
            self._tail = np.empty(0, dtype=np.float32)
            parts.append(self._trim_initial_delay(tail_out))

        if not parts:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """High-quality polyphase resampling for offline 1D float32 audio."""
    if src_sr == dst_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    out = scipy.signal.resample_poly(np.asarray(audio, dtype=np.float32), up, down)
    return out.astype(np.float32, copy=False)


def pick_supported_stream_params(
    device_idx: int | None,
    desired_sr: int,
    kind: str,
    desired_channels: int = 1,
) -> tuple[int, int]:
    """Negotiate a supported (sample_rate, channels) pair for a sounddevice stream."""
    check_fn = sd.check_input_settings if kind == "input" else sd.check_output_settings
    ch_candidates = [desired_channels] + ([2] if desired_channels == 1 else [1])

    with _PA_LOCK:
        for ch in ch_candidates:
            try:
                check_fn(device=device_idx, channels=ch, samplerate=desired_sr, dtype="float32")
                return desired_sr, ch
            except Exception:
                pass

        sr_candidates: list[int] = []
        try:
            info = sd.query_devices(device_idx, kind=kind)
            def_sr = int(round(info["default_samplerate"]))
            if def_sr > 0:
                sr_candidates.append(def_sr)
        except Exception:
            pass
        for sr in (48000, 44100, 32000, 24000, 16000):
            if sr not in sr_candidates:
                sr_candidates.append(sr)

        for sr in sr_candidates:
            for ch in ch_candidates:
                try:
                    check_fn(device=device_idx, channels=ch, samplerate=sr, dtype="float32")
                    return sr, ch
                except Exception:
                    pass

    return desired_sr, desired_channels


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float32 audio in [-1, 1] to little-endian 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm_to_wav(pcm_data: bytes, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> bytes:
    """Wrap raw PCM bytes in a standard RIFF/WAVE header."""
    data_len = len(pcm_data)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_len,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        sample_rate * channels * sample_width,
        channels * sample_width,
        sample_width * 8,
        b"data",
        data_len,
    )
    return header + pcm_data


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3/OGG/FLAC bytes completely in memory into mono float32 + sample_rate."""
    buf = io.BytesIO(data)
    audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def apply_gain(samples: np.ndarray, gain: float) -> np.ndarray:
    """Apply software gain with smooth soft-clipping to prevent harsh digital distortion."""
    if abs(gain - 1.0) < 1e-4:
        return np.clip(samples, -1.0, 1.0)
    if gain <= 0.0:
        return np.zeros_like(samples, dtype=np.float32)
    scaled = samples * float(gain)
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > 0.95:
        scaled = np.tanh(scaled)
    return scaled.astype(np.float32, copy=False)


class AudioCapture:
    """Callback-driven 16kHz mono float32 microphone capture with live RMS metering.

    PortAudio's real-time callback only copies raw audio into a lock-free queue;
    stateful resampling, 512-sample framing, and UI level callbacks run safely
    on the consumer thread inside read_frame().
    """

    def __init__(
        self,
        device_idx: int | None = None,
        on_level: Callable[[float], None] | None = None,
        max_queued_blocks: int = 200,
    ):
        self.device_idx = device_idx
        self.on_level = on_level
        self._raw_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queued_blocks)
        self._frame_buf: collections.deque[np.ndarray] = collections.deque()
        self._stream: sd.InputStream | None = None
        self._device_sr: int = TARGET_CAPTURE_SR
        self._channels: int = 1
        self._resampler: StatefulResampler | None = None
        self._residual = np.empty(0, dtype=np.float32)
        self._last_level_ts = 0.0
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._device_sr, self._channels = pick_supported_stream_params(
            self.device_idx, TARGET_CAPTURE_SR, kind="input", desired_channels=1
        )
        blocksize = int(round(self._device_sr * CAPTURE_FRAME_SAMPLES / TARGET_CAPTURE_SR))
        self._residual = np.empty(0, dtype=np.float32)
        self._frame_buf.clear()
        self._resampler = (
            StatefulResampler(self._device_sr, TARGET_CAPTURE_SR)
            if self._device_sr != TARGET_CAPTURE_SR
            else None
        )

        with _PA_LOCK:
            self._stream = sd.InputStream(
                device=self.device_idx,
                samplerate=self._device_sr,
                channels=self._channels,
                dtype="float32",
                blocksize=blocksize,
                latency="low",
                callback=self._callback,
            )
            self._stream.start()
        self._running = True

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Minimal real-time PortAudio callback: no DSP, no Qt signals, no blocking."""
        if indata.ndim > 1 and indata.shape[1] > 1:
            mono = indata.mean(axis=1).astype(np.float32, copy=False)
        else:
            mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()

        if self._raw_queue.full():
            try:
                self._raw_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._raw_queue.put_nowait(mono)
        except queue.Full:
            pass

    def _ingest_raw_block(self, mono: np.ndarray) -> None:
        if self._resampler is not None:
            mono = self._resampler.process(mono)
            if mono.size == 0:
                return

        if self.on_level is not None:
            now = time.monotonic()
            if now - self._last_level_ts >= 0.033:  # ~30Hz meter updates
                self._last_level_ts = now
                rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
                try:
                    self.on_level(rms)
                except Exception:
                    pass

        buf = np.concatenate([self._residual, mono]) if self._residual.size else mono
        pos = 0
        total = buf.size
        while pos + CAPTURE_FRAME_SAMPLES <= total:
            self._frame_buf.append(buf[pos : pos + CAPTURE_FRAME_SAMPLES].copy())
            pos += CAPTURE_FRAME_SAMPLES
        self._residual = buf[pos:].copy()

    def read_frame(self, timeout: float = 0.05) -> np.ndarray | None:
        if self._frame_buf:
            return self._frame_buf.popleft()

        deadline = time.monotonic() + max(0.0, timeout)
        while not self._frame_buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                raw = self._raw_queue.get(timeout=remaining)
            except queue.Empty:
                return None
            self._ingest_raw_block(raw)
        return self._frame_buf.popleft()

    def drain(self) -> None:
        self._frame_buf.clear()
        self._residual = np.empty(0, dtype=np.float32)
        if self._resampler is not None:
            self._resampler.reset()
        while True:
            try:
                self._raw_queue.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        self._running = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            with _PA_LOCK:
                try:
                    stream.stop()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
        self.drain()

    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


class _CallbackOutputTarget:
    """Callback-driven OutputStream target with click-free StatefulResampler and safe abort.

    PortAudio's stream is ONLY ever opened and closed by the session owner thread
    under _PA_LOCK; abort() purely clears the audio queue so Pa_CloseStream can
    never race with Pa_WriteStream.
    """

    def __init__(
        self,
        device_idx: int | None,
        src_sr: int,
        gain: float,
        abort_event: threading.Event,
    ):
        self.device_idx = device_idx
        self.src_sr = int(src_sr)
        self.gain = float(gain)
        self._abort = abort_event

        self.dev_sr, self.channels = pick_supported_stream_params(
            device_idx, self.src_sr, kind="output", desired_channels=1
        )
        self._resampler = (
            StatefulResampler(self.src_sr, self.dev_sr) if self.dev_sr != self.src_sr else None
        )

        self._buf_lock = threading.Lock()
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._cur = np.empty(0, dtype=np.float32)
        self._cur_pos = 0
        self._eof = False
        self._drained = threading.Event()
        self._closed = False

        # ~16ms hardware callback blocksize -> snappy <20ms stop/interrupt latency
        blocksize = max(256, int(round(self.dev_sr * 0.016)))

        with _PA_LOCK:
            self.stream = sd.OutputStream(
                device=device_idx,
                samplerate=self.dev_sr,
                channels=self.channels,
                dtype="float32",
                blocksize=blocksize,
                latency="low",
                callback=self._callback,
                finished_callback=self._on_finished,
            )
            self.stream.start()

    def _on_finished(self) -> None:
        self._drained.set()

    def _callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if self._abort.is_set():
            outdata.fill(0.0)
            self._drained.set()
            raise sd.CallbackAbort()

        written = 0
        with self._buf_lock:
            while written < frames:
                if self._cur_pos >= self._cur.size:
                    if not self._chunks:
                        break
                    self._cur = self._chunks.popleft()
                    self._cur_pos = 0
                avail = self._cur.size - self._cur_pos
                take = min(frames - written, avail)
                seg = self._cur[self._cur_pos : self._cur_pos + take]
                self._cur_pos += take
                if self.channels == 1:
                    outdata[written : written + take, 0] = seg
                else:
                    outdata[written : written + take, :] = seg[:, None]
                written += take

            eof_reached = self._eof and written < frames and not self._chunks and self._cur_pos >= self._cur.size

        if written < frames:
            outdata[written:, :].fill(0.0)
            if eof_reached:
                self._drained.set()
                raise sd.CallbackStop()

    def push(self, mono_f32: np.ndarray) -> None:
        if self._abort.is_set() or self._closed or mono_f32.size == 0:
            return
        data = apply_gain(mono_f32, self.gain)
        if self._resampler is not None:
            data = self._resampler.process(data)
        if data.size == 0:
            return
        with self._buf_lock:
            if not self._abort.is_set():
                self._chunks.append(np.ascontiguousarray(data, dtype=np.float32))

    def finish_input(self) -> None:
        tail = self._resampler.flush() if self._resampler is not None else np.empty(0, dtype=np.float32)
        with self._buf_lock:
            if tail.size and not self._abort.is_set():
                self._chunks.append(np.ascontiguousarray(tail, dtype=np.float32))
            self._eof = True
            if not self._chunks and self._cur_pos >= self._cur.size:
                # Nothing left to play; let callback stop on next tick
                pass

    def clear_buffer(self) -> None:
        """Thread-safe instant mute without touching PortAudio stream handle."""
        with self._buf_lock:
            self._chunks.clear()
            self._cur = np.empty(0, dtype=np.float32)
            self._cur_pos = 0
            self._eof = True
        self._drained.set()

    def wait_drained(self, max_wait_s: float = 120.0) -> None:
        deadline = time.monotonic() + max_wait_s
        while not self._abort.is_set() and not self._drained.is_set():
            if not self.stream.active:
                break
            if time.monotonic() >= deadline:
                break
            self._drained.wait(timeout=0.015)

    def close(self, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self.clear_buffer()
        with _PA_LOCK:
            try:
                if abort:
                    self.stream.abort()
                else:
                    self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass


class StreamSession:
    """Thread-safe, crash-free, interruptible playback session (primary + optional monitor)."""

    def __init__(
        self,
        player: "AudioPlayer",
        sample_rate: int,
        output_device: int | None,
        monitor_device: int | None = None,
        gain: float = 1.0,
        monitor_gain: float = 0.8,
        abort_event: threading.Event | None = None,
    ):
        self._player = player
        self._sample_rate = int(sample_rate)
        self._abort = abort_event or threading.Event()
        self._primary: _CallbackOutputTarget | None = None
        self._monitor: _CallbackOutputTarget | None = None
        self._finished_input = False
        self._closed = False
        self._lock = threading.Lock()

        if self._abort.is_set():
            self._closed = True
            return

        # Open primary output
        self._primary = _CallbackOutputTarget(output_device, self._sample_rate, gain, self._abort)

        # Open optional monitor output (skip if same device index as primary)
        if monitor_device is not None and monitor_device != output_device and not self._abort.is_set():
            try:
                self._monitor = _CallbackOutputTarget(
                    monitor_device, self._sample_rate, monitor_gain, self._abort
                )
            except Exception:
                self._monitor = None

    @property
    def aborted(self) -> bool:
        return self._abort.is_set()

    def write(self, samples_f32: np.ndarray) -> bool:
        """Queue mono float32 audio for immediate, click-free callback playback.

        Returns False if playback was aborted.
        """
        if self._abort.is_set() or self._closed:
            return False
        arr = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return True

        primary = self._primary
        monitor = self._monitor
        if primary is not None:
            primary.push(arr)
        if monitor is not None:
            try:
                monitor.push(arr)
            except Exception:
                pass
        return not self._abort.is_set()

    def finish_and_wait(self) -> bool:
        """Signal end-of-stream and wait for hardware playback to drain (or abort immediately)."""
        if self._abort.is_set() or self._closed:
            return False
        if not self._finished_input:
            self._finished_input = True
            if self._primary is not None:
                self._primary.finish_input()
            if self._monitor is not None:
                try:
                    self._monitor.finish_input()
                except Exception:
                    pass
        if self._primary is not None:
            self._primary.wait_drained()
        if self._monitor is not None and not self._abort.is_set():
            # Cap extra wait on secondary device so a stalled monitor can never hang primary
            try:
                self._monitor.wait_drained(max_wait_s=0.5)
            except Exception:
                pass
        return not self._abort.is_set()

    def abort(self) -> None:
        """Immediately silence playback from ANY thread without touching PortAudio handles."""
        self._abort.set()
        primary = self._primary
        monitor = self._monitor
        if primary is not None:
            primary.clear_buffer()
        if monitor is not None:
            monitor.clear_buffer()

    def close(self) -> None:
        """Drain (if not aborted) and close PortAudio streams cleanly on the owner thread."""
        with self._lock:
            if self._closed:
                self._player._clear_session(self)
                return
            aborted = self._abort.is_set()

        if not aborted and not self._finished_input:
            self.finish_and_wait()
            aborted = self._abort.is_set()

        with self._lock:
            if self._closed:
                self._player._clear_session(self)
                return
            self._closed = True
            primary = self._primary
            monitor = self._monitor
            self._primary = None
            self._monitor = None

        if primary is not None:
            primary.close(abort=aborted)
        if monitor is not None:
            monitor.close(abort=aborted)
        self._player._clear_session(self)

    def __enter__(self) -> "StreamSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self._abort.set()
        self.close()


class AudioPlayer:
    """Thread-safe, immediately interruptible audio player with optional dual-output monitoring."""

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._active_session: StreamSession | None = None
        self._current_abort: threading.Event | None = None

    def stop(self) -> None:
        """Immediately silence any active playback without PortAudio thread-safety races."""
        with self._state_lock:
            if self._current_abort is not None:
                self._current_abort.set()
            session = self._active_session
        if session is not None:
            session.abort()

    def _clear_session(self, session: StreamSession) -> None:
        with self._state_lock:
            if self._active_session is session:
                self._active_session = None

    def open_stream(
        self,
        sample_rate: int,
        output_device: int | None = None,
        monitor_device: int | None = None,
        gain: float = 1.0,
        monitor_gain: float = 0.8,
        abort_event: threading.Event | None = None,
    ) -> StreamSession:
        """Open a new StreamSession (safe to interrupt at any point via stop())."""
        ev = abort_event or threading.Event()
        with self._state_lock:
            self._current_abort = ev
        session = StreamSession(
            self,
            sample_rate=sample_rate,
            output_device=output_device,
            monitor_device=monitor_device,
            gain=gain,
            monitor_gain=monitor_gain,
            abort_event=ev,
        )
        with self._state_lock:
            self._active_session = session
            aborted_during_open = ev.is_set()
        if aborted_during_open:
            session.abort()
        return session

    def play_samples(
        self,
        samples_f32: np.ndarray,
        sample_rate: int,
        output_device: int | None = None,
        monitor_device: int | None = None,
        gain: float = 1.0,
        monitor_gain: float = 0.8,
        abort_event: threading.Event | None = None,
    ) -> bool:
        """Play a complete mono float32 array. Returns True if completed without interruption."""
        with self._play_lock:
            with self.open_stream(
                sample_rate=sample_rate,
                output_device=output_device,
                monitor_device=monitor_device,
                gain=gain,
                monitor_gain=monitor_gain,
                abort_event=abort_event,
            ) as sess:
                if not sess.write(samples_f32):
                    return False
                return sess.finish_and_wait()
