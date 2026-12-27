"""TTS engines (streaming GPT-SoVITS, in-memory Edge/Google/MiMo) and playback queue controller."""

from __future__ import annotations

import asyncio
import base64
import collections
import datetime
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from .audio import AudioPlayer, decode_audio_bytes, resolve_device_index
from .config import AppConfig
from .gptsovits import detect_sovits_version, guess_text_language, sanitize_gpt_lang

# ── Voice Presets ────────────────────────────────────────

EDGE_VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-XiaohanNeural",
    "ja-JP-NanamiNeural",
    "ja-JP-KeitaNeural",
    "en-US-JennyNeural",
    "en-US-GuyNeural",
]

GOOGLE_VOICES = [
    "Auto (default)",
    "zh-CN-Neural2-A",
    "zh-CN-Neural2-B",
    "zh-CN-Neural2-C",
    "zh-CN-Neural2-D",
    "zh-CN-Standard-A",
    "zh-CN-Standard-B",
    "zh-CN-Standard-C",
    "zh-CN-Standard-D",
    "zh-CN-Studio-A",
    "zh-CN-Studio-B",
    "ja-JP-Neural2-B",
    "ja-JP-Neural2-C",
    "en-US-Neural2-F",
]

MIMO_VOICES = [
    "mimo_default",
    "冰糖",
    "茉莉",
    "苏打",
    "白桦",
    "Mia",
    "Chloe",
    "Milo",
    "Dean",
]

TEXT_SPLIT_METHODS = [
    ("cut5", "Punctuation (cut5 — fast)"),
    ("cut1", "Every 4 sentences (cut1)"),
    ("cut2", "Every 50 chars (cut2)"),
    ("cut3", "Chinese period 。 (cut3)"),
    ("cut4", "English period . (cut4)"),
    ("cut0", "No split (cut0)"),
]

STREAMING_MODES = [
    (0, "Off (Full WAV — max quality)"),
    (1, "Sentence Stream (high quality)"),
    (2, "Token Stream (balanced low-latency)"),
    (3, "Token Stream Fast (lowest latency)"),
]

_GOOGLE_AUTO_LANG_MAP = {
    "zh": "zh-CN",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "en": "en-US",
}

_HTTP_TLS = threading.local()


def _get_http_session() -> requests.Session:
    """Return a thread-local requests.Session for safe connection pooling across worker threads."""
    sess = getattr(_HTTP_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=6, pool_maxsize=12)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _HTTP_TLS.session = sess
    return sess


@dataclass
class UtteranceRecord:
    id: int
    timestamp: str
    text: str
    engine: str
    samples: np.ndarray
    sample_rate: int
    stt_ms: float = 0.0
    first_chunk_ms: float = 0.0
    total_ms: float = 0.0


def validate_tts_config(cfg: AppConfig) -> tuple[bool, str]:
    """Validate TTS settings before synthesizing or starting pipeline."""
    if cfg.tts_engine == "gpt":
        if not cfg.gpt_ref_audio or not os.path.isfile(cfg.gpt_ref_audio):
            return False, f"Reference audio not found: {cfg.gpt_ref_audio or '(empty)'}"
    elif cfg.tts_engine == "google":
        key = cfg.google_api_key.strip()
        if not key or "YOUR_" in key:
            return False, "Google Cloud API key is required for Google TTS"
    elif cfg.tts_engine == "mimo":
        if not cfg.mimo_api_key.strip():
            return False, "MiMo API key is required for MiMo TTS"
    return True, ""


def set_gptsovits_weights(
    base_url: str,
    t2s_weights_path: str,
    vits_weights_path: str,
    timeout: float = 180.0,
) -> tuple[bool, str]:
    """Hot-swap GPT and SoVITS weights on a running api_v2 server."""
    http = _get_http_session()
    base = base_url.rstrip("/")
    for endpoint, path in (
        ("/set_gpt_weights", t2s_weights_path),
        ("/set_sovits_weights", vits_weights_path),
    ):
        try:
            r = http.get(f"{base}{endpoint}", params={"weights_path": path}, timeout=timeout)
        except requests.RequestException as e:
            return False, f"Weight swap failed at {endpoint}: {e}"
        if r.status_code != 200:
            return False, f"Weight swap failed at {endpoint}: HTTP {r.status_code} {r.text[:160]}"
    return True, f"Weights hot-swapped: {os.path.basename(vits_weights_path)}"


def prewarm_gptsovits_ref(base_url: str, ref_audio_path: str) -> tuple[bool, str]:
    """Pre-compute reference audio features on the GPT-SoVITS server."""
    if not ref_audio_path or not os.path.isfile(ref_audio_path):
        return False, "Reference audio file does not exist"
    try:
        r = _get_http_session().get(
            f"{base_url.rstrip('/')}/set_refer_audio",
            params={"refer_audio_path": ref_audio_path},
            timeout=30,
        )
        if r.status_code == 200:
            return True, f"Reference audio cached: {os.path.basename(ref_audio_path)}"
        return False, f"Prewarm HTTP {r.status_code}: {r.text[:120]}"
    except requests.RequestException as e:
        return False, f"Prewarm failed: {e}"


def _parse_wav_header_sr(header: bytes, default_sr: int = 32000) -> int:
    """Parse sample rate from a RIFF/WAVE header."""
    sr, _ = _parse_wav_stream_header(header, default_sr=default_sr)
    return sr


def _parse_wav_stream_header(buf: bytes, default_sr: int = 32000) -> tuple[int, int | None]:
    """Parse RIFF/WAVE header chunks to find (sample_rate, pcm_data_offset_or_None).

    Handles both standard 44-byte WAV headers and extended headers containing
    LIST/INFO/fact chunks before the 'data' subchunk.
    """
    if len(buf) < 12:
        return default_sr, None
    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        # Non-RIFF raw PCM fallback once enough bytes arrived
        if len(buf) >= 44:
            return default_sr, 0
        return default_sr, None

    sr = default_sr
    pos = 12
    n = len(buf)
    while pos + 8 <= n:
        chunk_id = buf[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", buf, pos + 4)[0]
        if chunk_id == b"fmt ":
            if pos + 8 + 8 > n:
                return sr, None  # Need more header bytes
            cand_sr = struct.unpack_from("<I", buf, pos + 12)[0]
            if 8000 <= cand_sr <= 192000:
                sr = cand_sr
        elif chunk_id == b"data":
            return sr, pos + 8
        # Advance to next subchunk (RIFF chunks are word-aligned)
        step = 8 + chunk_size + (chunk_size & 1)
        if pos + step > n:
            return sr, None  # Wait for remaining bytes of this subchunk
        pos += step
    return sr, None


def _resolve_effective_gpt_version(cfg: AppConfig, server_version: str = "") -> str:
    if server_version:
        return server_version
    if cfg.gpt_version and cfg.gpt_version != "auto":
        return cfg.gpt_version
    if cfg.gpt_pth and os.path.isfile(cfg.gpt_pth):
        return detect_sovits_version(cfg.gpt_pth) or ""
    return ""


def _synthesize_and_play_gptsovits(
    text: str,
    cfg: AppConfig,
    player: AudioPlayer,
    out_dev: int | None,
    mon_dev: int | None,
    cancel_event: threading.Event,
    server_version: str = "",
) -> tuple[np.ndarray, int, float, float]:
    """Synthesize via GPT-SoVITS POST /tts (streaming or full WAV) and play with minimal latency."""
    if not cfg.gpt_ref_audio or not os.path.isfile(cfg.gpt_ref_audio):
        raise FileNotFoundError(f"Reference audio not found: {cfg.gpt_ref_audio}")

    http = _get_http_session()
    url = f"{cfg.gpt_url.rstrip('/')}/tts"
    streaming_mode = int(cfg.gpt_streaming_mode)
    eff_ver = _resolve_effective_gpt_version(cfg, server_version)
    text_lang = sanitize_gpt_lang(cfg.gpt_text_lang or "zh", eff_ver)
    prompt_lang = sanitize_gpt_lang(cfg.gpt_prompt_lang or "zh", eff_ver)

    payload = {
        "text": text,
        "text_lang": text_lang,
        "ref_audio_path": cfg.gpt_ref_audio,
        "prompt_lang": prompt_lang,
        "prompt_text": cfg.gpt_prompt_text or "",
        "text_split_method": cfg.gpt_text_split or "cut5",
        "batch_size": 1,
        "media_type": "wav",
        "streaming_mode": streaming_mode if streaming_mode > 0 else False,
        "parallel_infer": streaming_mode == 0,
        "top_k": int(cfg.gpt_top_k),
        "top_p": float(cfg.gpt_top_p),
        "temperature": float(cfg.gpt_temperature),
        "speed_factor": float(cfg.gpt_speed_factor),
        "repetition_penalty": float(cfg.gpt_repetition_penalty),
        "seed": -1,
    }

    t0 = time.perf_counter()

    # Non-streaming mode: fetch complete WAV into RAM and play
    if streaming_mode == 0:
        resp = http.post(url, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"GPT-SoVITS HTTP {resp.status_code}: {resp.text[:220]}")
        if len(resp.content) < 512:
            raise RuntimeError(f"GPT-SoVITS returned empty audio ({len(resp.content)} bytes)")
        first_ms = (time.perf_counter() - t0) * 1000.0
        samples, sr = decode_audio_bytes(resp.content)
        if not cancel_event.is_set():
            player.play_samples(
                samples,
                sr,
                output_device=out_dev,
                monitor_device=mon_dev,
                gain=cfg.output_gain,
                monitor_gain=cfg.monitor_gain,
                abort_event=cancel_event,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return samples, sr, first_ms, total_ms

    # Streaming mode (1, 2, or 3): stream PCM16 chunks into callback playback queue.
    # HTTP response closes immediately once GPU finishes synthesis (freeing server lock),
    # while callback playback smoothly drains and stays instantly interruptible.
    first_ms: float | None = None
    captured_chunks: list[np.ndarray] = []
    sr = 32000
    header_buf = bytearray()
    header_parsed = False
    odd_byte = b""
    session = None

    try:
        with http.post(url, json=payload, timeout=(10, 90), stream=True) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"GPT-SoVITS HTTP {resp.status_code}: {resp.text[:220]}")

            for chunk in resp.iter_content(chunk_size=4096):
                if cancel_event.is_set():
                    break
                if not chunk:
                    continue

                data = chunk
                if not header_parsed:
                    header_buf.extend(data)
                    parsed_sr, data_offset = _parse_wav_stream_header(bytes(header_buf), default_sr=32000)
                    if data_offset is None:
                        if len(header_buf) > 4096:
                            # Fallback if header is unusually malformed
                            sr = parsed_sr
                            data = bytes(header_buf[44:])
                            header_parsed = True
                        else:
                            continue
                    else:
                        sr = parsed_sr
                        data = bytes(header_buf[data_offset:])
                        header_parsed = True

                    session = player.open_stream(
                        sample_rate=sr,
                        output_device=out_dev,
                        monitor_device=mon_dev,
                        gain=cfg.output_gain,
                        monitor_gain=cfg.monitor_gain,
                        abort_event=cancel_event,
                    )
                    if not data:
                        continue

                if odd_byte:
                    data = odd_byte + data
                    odd_byte = b""
                if len(data) % 2 == 1:
                    odd_byte = data[-1:]
                    data = data[:-1]
                if not data:
                    continue

                pcm16 = np.frombuffer(data, dtype="<i2")
                samples_f32 = pcm16.astype(np.float32) / 32768.0
                captured_chunks.append(samples_f32)

                if first_ms is None:
                    first_ms = (time.perf_counter() - t0) * 1000.0

                assert session is not None
                if not session.write(samples_f32):
                    break

        # HTTP response is now closed -> GPU lock released! Smoothly drain remaining audio.
        if session is not None and not cancel_event.is_set():
            session.finish_and_wait()
    finally:
        if session is not None:
            session.close()

    total_ms = (time.perf_counter() - t0) * 1000.0
    if not captured_chunks:
        if cancel_event.is_set():
            return np.empty(0, dtype=np.float32), sr, first_ms or total_ms, total_ms
        raise RuntimeError("GPT-SoVITS stream returned no audio chunks")

    full_audio = np.concatenate(captured_chunks, axis=0)
    return full_audio, sr, first_ms or total_ms, total_ms


def _synthesize_edge(text: str, voice: str, cancel_event: threading.Event) -> tuple[np.ndarray, int]:
    import edge_tts

    async def _fetch() -> bytes:
        buf = bytearray()
        comm = edge_tts.Communicate(text, voice or "zh-CN-XiaoxiaoNeural")
        async for msg in comm.stream():
            if cancel_event.is_set():
                break
            if msg["type"] == "audio":
                buf.extend(msg["data"])
        return bytes(buf)

    mp3_bytes = asyncio.run(_fetch())
    if cancel_event.is_set():
        return np.empty(0, dtype=np.float32), 24000
    if not mp3_bytes:
        raise RuntimeError("Edge-TTS returned empty audio")
    return decode_audio_bytes(mp3_bytes)


def _synthesize_google(text: str, voice: str, api_key: str) -> tuple[np.ndarray, int]:
    url = f"https://texttospeech.googleapis.com/v1/text:synthesize?key={api_key.strip()}"
    detected = guess_text_language(text)
    lang_code = _GOOGLE_AUTO_LANG_MAP.get(detected, "zh-CN")
    voice_cfg: dict[str, str] = {"languageCode": lang_code}
    if voice and voice != "Auto (default)":
        voice_cfg["name"] = voice
        parts = voice.split("-")
        if len(parts) >= 2:
            voice_cfg["languageCode"] = f"{parts[0]}-{parts[1]}"

    body = {
        "input": {"text": text},
        "voice": voice_cfg,
        "audioConfig": {"audioEncoding": "LINEAR16", "speakingRate": 1.0},
    }
    resp = _get_http_session().post(url, json=body, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"Google TTS HTTP {resp.status_code}: {resp.text[:220]}")
    audio_b64 = resp.json().get("audioContent", "")
    if not audio_b64:
        raise RuntimeError("Google TTS returned empty audioContent")
    return decode_audio_bytes(base64.b64decode(audio_b64))


def _synthesize_mimo(text: str, voice: str, api_key: str) -> tuple[np.ndarray, int]:
    url = "https://api.xiaomimimo.com/v1/chat/completions"
    body = {
        "model": "mimo-v2.5-tts",
        "messages": [{"role": "assistant", "content": text}],
        "audio": {"format": "wav", "voice": voice or "mimo_default"},
    }
    headers = {
        "api-key": api_key.strip(),
        "Content-Type": "application/json",
    }
    resp = _get_http_session().post(url, json=body, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"MiMo TTS HTTP {resp.status_code}: {resp.text[:220]}")
    data = resp.json()
    choices = data.get("choices") if isinstance(data, dict) else None
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    audio_obj = message.get("audio") if isinstance(message.get("audio"), dict) else {}
    audio_b64 = audio_obj.get("data", "") if isinstance(audio_obj.get("data"), str) else ""
    if not audio_b64:
        raise RuntimeError("MiMo TTS returned no audio data")
    return decode_audio_bytes(base64.b64decode(audio_b64))


@dataclass
class _TTSTask:
    kind: str  # "speak" | "replay"
    text: str
    cfg: AppConfig
    generation: int
    cancel_event: threading.Event = field(default_factory=threading.Event)
    stt_ms: float = 0.0
    record: UtteranceRecord | None = None
    server_version: str = ""


class TTSController:
    """Thread-safe TTS synthesis, real-time playback, deterministic interruption, and RAM history."""

    def __init__(
        self,
        on_utterance: Callable[[UtteranceRecord], None],
        on_status: Callable[[str, str], None],
        on_log: Callable[[str], None],
        history_size: int = 50,
    ):
        self._on_utterance = on_utterance
        self._on_status = on_status
        self._on_log = on_log

        self.player = AudioPlayer()
        self._queue: queue.Queue[_TTSTask | None] = queue.Queue()
        self._history: collections.deque[UtteranceRecord] = collections.deque(maxlen=history_size)
        self._history_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._generation = 0
        self._active_cancel = threading.Event()
        self._next_id = 1
        self._shutdown = False

        self._worker = threading.Thread(target=self._worker_loop, name="TTS-Worker", daemon=True)
        self._worker.start()

    def get_history(self) -> list[UtteranceRecord]:
        with self._history_lock:
            return list(self._history)

    def clear_history(self) -> None:
        with self._history_lock:
            self._history.clear()

    def _cancel_all_locked(self) -> None:
        self._generation += 1
        self._active_cancel.set()
        while True:
            try:
                old = self._queue.get_nowait()
                if old is not None:
                    old.cancel_event.set()
            except queue.Empty:
                break

    def stop_playback(self) -> None:
        """Immediately abort active synthesis/playback and drop all queued items (race-free)."""
        with self._cancel_lock:
            self._cancel_all_locked()
        self.player.stop()

    def speak(
        self,
        text: str,
        cfg: AppConfig,
        stt_ms: float = 0.0,
        server_version: str = "",
    ) -> None:
        text = (text or "").strip()
        if not text:
            return
        cfg_copy = AppConfig.from_dict(cfg.to_dict())
        should_stop_player = False
        with self._cancel_lock:
            if cfg_copy.interrupt_on_new_tts:
                self._cancel_all_locked()
                should_stop_player = True
            task = _TTSTask(
                kind="speak",
                text=text,
                cfg=cfg_copy,
                generation=self._generation,
                cancel_event=threading.Event(),
                stt_ms=stt_ms,
                server_version=server_version,
            )
            self._queue.put(task)
        if should_stop_player:
            self.player.stop()

    def replay_latest(self, cfg: AppConfig) -> bool:
        with self._history_lock:
            rec = self._history[-1] if self._history else None
        if rec is None:
            self._on_log("No cached audio to replay")
            return False
        return self.replay_record(rec.id, cfg)

    def replay_record(self, record_id: int, cfg: AppConfig) -> bool:
        with self._history_lock:
            rec = next((r for r in self._history if r.id == record_id), None)
        if rec is None or rec.samples.size == 0:
            self._on_log("Cached audio unavailable")
            return False
        cfg_copy = AppConfig.from_dict(cfg.to_dict())
        with self._cancel_lock:
            self._cancel_all_locked()
            task = _TTSTask(
                kind="replay",
                text=rec.text,
                cfg=cfg_copy,
                generation=self._generation,
                cancel_event=threading.Event(),
                record=rec,
            )
            self._queue.put(task)
        self.player.stop()
        return True

    def shutdown(self) -> None:
        self._shutdown = True
        self.stop_playback()
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _worker_loop(self) -> None:
        while not self._shutdown:
            task = self._queue.get()
            if task is None or self._shutdown:
                break

            with self._cancel_lock:
                if task.generation != self._generation or task.cancel_event.is_set():
                    continue
                cancel_ev = task.cancel_event
                self._active_cancel = cancel_ev

            cfg = task.cfg
            out_dev = resolve_device_index(
                cfg.output_device, kind="output", show_all_hostapis=cfg.show_all_hostapis
            )
            mon_dev = (
                resolve_device_index(
                    cfg.monitor_device, kind="output", show_all_hostapis=cfg.show_all_hostapis
                )
                if cfg.monitor_device
                else None
            )

            if task.kind == "replay" and task.record is not None:
                self._on_status("speaking", f"Replaying: {task.record.text[:32]}")
                try:
                    completed = self.player.play_samples(
                        task.record.samples,
                        task.record.sample_rate,
                        output_device=out_dev,
                        monitor_device=mon_dev,
                        gain=cfg.output_gain,
                        monitor_gain=cfg.monitor_gain,
                        abort_event=cancel_ev,
                    )
                    if completed:
                        self._on_log(f"Replayed: {task.record.text}")
                except Exception as e:
                    self._on_log(f"Replay error: {e}")
                finally:
                    self._on_status("done", "")
                continue

            # Synthesize & play
            ok, err = validate_tts_config(cfg)
            if not ok:
                self._on_log(f"TTS error: {err}")
                continue

            self._on_status("speaking", f"Synthesizing ({cfg.tts_engine})...")
            t0 = time.perf_counter()
            try:
                if cfg.tts_engine == "gpt":
                    samples, sr, first_ms, total_ms = _synthesize_and_play_gptsovits(
                        task.text,
                        cfg,
                        self.player,
                        out_dev,
                        mon_dev,
                        cancel_ev,
                        server_version=task.server_version,
                    )
                else:
                    if cfg.tts_engine == "edge":
                        samples, sr = _synthesize_edge(task.text, cfg.edge_voice, cancel_ev)
                    elif cfg.tts_engine == "google":
                        samples, sr = _synthesize_google(task.text, cfg.google_voice, cfg.google_api_key)
                    elif cfg.tts_engine == "mimo":
                        samples, sr = _synthesize_mimo(task.text, cfg.mimo_voice, cfg.mimo_api_key)
                    else:
                        continue

                    first_ms = (time.perf_counter() - t0) * 1000.0
                    if not cancel_ev.is_set() and samples.size > 0:
                        self.player.play_samples(
                            samples,
                            sr,
                            output_device=out_dev,
                            monitor_device=mon_dev,
                            gain=cfg.output_gain,
                            monitor_gain=cfg.monitor_gain,
                            abort_event=cancel_ev,
                        )
                    total_ms = (time.perf_counter() - t0) * 1000.0

                if cancel_ev.is_set():
                    self._on_log(f"TTS [{cfg.tts_engine}] interrupted")
                elif samples.size > 0:
                    rec = UtteranceRecord(
                        id=self._next_id,
                        timestamp=datetime.datetime.now().strftime("%H:%M:%S"),
                        text=task.text,
                        engine=cfg.tts_engine,
                        samples=samples,
                        sample_rate=sr,
                        stt_ms=task.stt_ms,
                        first_chunk_ms=first_ms,
                        total_ms=total_ms,
                    )
                    self._next_id += 1
                    with self._history_lock:
                        self._history.append(rec)
                    self._on_utterance(rec)
                    dur_s = samples.size / sr
                    self._on_log(
                        f"TTS [{cfg.tts_engine}] OK · {dur_s:.2f}s audio · "
                        f"first={first_ms:.0f}ms total={total_ms:.0f}ms"
                    )
            except Exception as e:
                if not cancel_ev.is_set():
                    self._on_log(f"TTS [{cfg.tts_engine}] error: {e}")
            finally:
                self._on_status("done", "")
