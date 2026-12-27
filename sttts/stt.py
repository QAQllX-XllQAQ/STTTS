"""STT engines and unified low-latency pipeline (Silero VAD v6 + PTT + Whisper/MiMo/Google)."""

from __future__ import annotations

import base64
import collections
import gc
import json
import queue
import threading
import time
from typing import Callable

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from .audio import (
    CAPTURE_FRAME_SAMPLES,
    TARGET_CAPTURE_SR,
    AudioCapture,
    float32_to_pcm16,
    pcm_to_wav,
    resolve_device_index,
)
from .config import AppConfig
from .hotkeys import get_binding_seq, is_binding_active, is_vk_held, resolve_vk
from .vad import FRAME_MS, SileroStreamingVAD, VADConfig, VADSegmenter

# Google Cloud STT language mapping
GOOGLE_LANG_MAP: dict[str, str] = {
    "auto": "zh-CN",
    "zh": "zh-CN",
    "ja": "ja-JP",
    "en": "en-US",
    "yue": "yue-Hant-HK",
    "ko": "ko-KR",
}

# Known Whisper silence/noise hallucinations to suppress
_HALLUCINATION_EXACT = {
    "谢谢观看",
    "谢谢观看。",
    "谢谢收看",
    "谢谢收看。",
    "感谢观看",
    "感谢收看",
    "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
    "字幕由索兰娅提供",
    "字幕由 amara.org 社群提供",
    "优优独播剧场——YoYo Television Series Exclusive",
    "thank you for watching.",
    "thank you for watching",
    "thanks for watching.",
    "thanks for watching",
    "you",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございました。",
    "チャンネル登録よろしくお願いします",
    "おやすみなさい",
    "字幕制作",
}

_HTTP_TLS = threading.local()


def _get_http_session() -> requests.Session:
    """Return a thread-local requests.Session for safe connection pooling across threads."""
    sess = getattr(_HTTP_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        _HTTP_TLS.session = sess
    return sess


def _is_hallucination(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    tl = t.lower()
    if tl in _HALLUCINATION_EXACT:
        return True
    # Punctuation-only output
    if all(ch in ".,!?;:~…。，！？、；：～·…-—()（）[]【】\"' " for ch in t):
        return True
    return False


class WhisperModelCache:
    """Thread-safe cache for faster-whisper models (avoids 2-5s reloads on restart)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, str, str] | None = None
        self._model = None

    @staticmethod
    def resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
        dev = device
        if dev == "auto":
            try:
                import ctranslate2
                dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                dev = "cpu"
        ct = compute_type
        if ct == "auto":
            ct = "float16" if dev == "cuda" else "int8"
        if dev == "cpu" and ct in ("float16", "int8_float16", "bfloat16", "int8_bfloat16"):
            ct = "int8"
        return dev, ct

    def get(
        self,
        model_name: str,
        device: str = "auto",
        compute_type: str = "auto",
        log_fn: Callable[[str], None] | None = None,
    ):
        dev, ct = self.resolve_device_and_compute(device, compute_type)
        key = (model_name, dev, ct)
        with self._lock:
            if self._model is not None and self._key == key:
                return self._model

            # Release previous model before loading a new one to free VRAM cleanly
            if self._model is not None:
                self._model = None
                self._key = None
                gc.collect()

            from faster_whisper import WhisperModel

            if log_fn:
                log_fn(f"Loading Whisper '{model_name}' on {dev} ({ct})...")
            t0 = time.perf_counter()
            try:
                model = WhisperModel(model_name, device=dev, compute_type=ct)
            except Exception as exc:
                if dev != "cpu":
                    if log_fn:
                        log_fn(f"CUDA Whisper load failed ({exc}), falling back to CPU int8...")
                    dev, ct = "cpu", "int8"
                    key = (model_name, dev, ct)
                    model = WhisperModel(model_name, device=dev, compute_type=ct)
                else:
                    raise

            self._model = model
            self._key = key
            if log_fn:
                log_fn(f"Whisper ready ({model_name}, {dev}/{ct}) in {time.perf_counter() - t0:.2f}s")
            return model

    def release(self) -> None:
        with self._lock:
            self._model = None
            self._key = None
            gc.collect()


WHISPER_CACHE = WhisperModelCache()


def validate_stt_config(cfg: AppConfig) -> tuple[bool, str]:
    """Validate STT + PTT configuration before starting the pipeline."""
    if cfg.stt_engine == "mimo" and not cfg.mimo_api_key.strip():
        return False, "MiMo API key is required for Xiaomi MiMo ASR"

    if cfg.stt_engine in ("google_vad", "google_cloud"):
        key = cfg.google_api_key.strip()
        if not key or "YOUR_" in key:
            return False, "Google Cloud API key is required for Google STT"

    if cfg.mode == "ptt":
        for label, key_name in (("Record", cfg.ptt_rec_key), ("Replay", cfg.ptt_play_key)):
            try:
                resolve_vk(key_name)
            except ValueError:
                return False, f"Invalid PTT {label} key: '{key_name}'"
        if resolve_vk(cfg.ptt_rec_key) == resolve_vk(cfg.ptt_play_key):
            return False, "PTT Record key and Replay key cannot be the same"

    return True, ""


def _transcribe_whisper(
    audio_f32: np.ndarray,
    cfg: AppConfig,
    log_fn: Callable[[str], None],
) -> str:
    model = WHISPER_CACHE.get(
        cfg.whisper_model,
        device=cfg.whisper_device,
        compute_type=cfg.whisper_compute_type,
        log_fn=log_fn,
    )
    lang = None if cfg.stt_language in ("", "auto") else cfg.stt_language
    segments, _ = model.transcribe(
        audio_f32,
        language=lang,
        beam_size=cfg.whisper_beam_size,
        condition_on_previous_text=False,
        vad_filter=False,  # Already gated/segmented by Silero VAD v6
        no_speech_threshold=0.65,
        log_prob_threshold=-1.0,
    )
    text = "".join(s.text for s in segments).strip()
    return "" if _is_hallucination(text) else text


def _transcribe_google(
    audio_f32: np.ndarray,
    cfg: AppConfig,
    log_fn: Callable[[str], None],
) -> str:
    pcm = float32_to_pcm16(audio_f32)
    b64 = base64.b64encode(pcm).decode("ascii")
    lang_code = GOOGLE_LANG_MAP.get(cfg.stt_language, "zh-CN")

    rec_cfg: dict = {
        "encoding": "LINEAR16",
        "sampleRateHertz": TARGET_CAPTURE_SR,
        "languageCode": lang_code,
        "enableAutomaticPunctuation": True,
        "useEnhanced": True,
    }
    if cfg.google_model and cfg.google_model != "default":
        rec_cfg["model"] = cfg.google_model

    url = f"https://speech.googleapis.com/v1/speech:recognize?key={cfg.google_api_key.strip()}"
    body = {"config": rec_cfg, "audio": {"content": b64}}

    http = _get_http_session()
    try:
        resp = http.post(url, json=body, timeout=15)
        if (
            resp.status_code == 400
            and "not supported for language" in resp.text
            and "model" in rec_cfg
        ):
            log_fn(f"Google model '{rec_cfg['model']}' unsupported for {lang_code}, retrying default")
            rec_cfg.pop("model", None)
            resp = http.post(url, json={"config": rec_cfg, "audio": body["audio"]}, timeout=15)

        if resp.status_code != 200:
            log_fn(f"Google STT HTTP {resp.status_code}: {resp.text[:200]}")
            return ""
        results = resp.json().get("results") or []
        if not results:
            return ""
        return " ".join(
            r["alternatives"][0]["transcript"]
            for r in results
            if r.get("alternatives")
        ).strip()
    except requests.RequestException as e:
        log_fn(f"Google STT network error: {e}")
        return ""


def _transcribe_mimo(
    audio_f32: np.ndarray,
    cfg: AppConfig,
    stop_event: threading.Event,
    log_fn: Callable[[str], None],
) -> str:
    wav_bytes = pcm_to_wav(float32_to_pcm16(audio_f32), sample_rate=TARGET_CAPTURE_SR)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    raw_lang = (cfg.stt_language or "auto").strip().lower()
    mimo_lang = raw_lang if raw_lang in ("zh", "en", "auto", "ja") else "auto"

    body = {
        "model": "mimo-v2.5-asr",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": f"data:audio/wav;base64,{b64}"},
                    }
                ],
            }
        ],
        "asr_options": {"language": mimo_lang},
        "stream": True,
    }
    headers = {
        "api-key": cfg.mimo_api_key.strip(),
        "Content-Type": "application/json",
    }

    http = _get_http_session()
    langs_to_try = [mimo_lang, "auto"] if mimo_lang != "auto" else ["auto"]
    try:
        for attempt_idx, lang in enumerate(langs_to_try):
            if stop_event.is_set():
                return ""
            req_body = {**body, "asr_options": {"language": lang}}
            with http.post(
                "https://api.xiaomimimo.com/v1/chat/completions",
                json=req_body,
                headers=headers,
                timeout=30,
                stream=True,
            ) as resp:
                if resp.status_code == 400 and attempt_idx == 0 and len(langs_to_try) > 1:
                    log_fn(
                        f"MiMo ASR HTTP 400 for language '{lang}', retrying with 'auto': "
                        f"{resp.text[:160]}"
                    )
                    continue
                if resp.status_code != 200:
                    log_fn(f"MiMo ASR HTTP {resp.status_code}: {resp.text[:200]}")
                    return ""
                parts: list[str] = []
                for raw_line in resp.iter_lines(decode_unicode=False):
                    if stop_event.is_set():
                        break
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace")
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        if not isinstance(chunk, dict):
                            continue
                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        first = choices[0]
                        if not isinstance(first, dict):
                            continue
                        delta = first.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            parts.append(content)
                    except (json.JSONDecodeError, IndexError, KeyError, TypeError, AttributeError):
                        pass
                return "".join(parts).strip()
        return ""
    except requests.RequestException as e:
        log_fn(f"MiMo ASR network error: {e}")
        return ""


class STTPipeline:
    """Unified, non-blocking STT capture + VAD/PTT + async transcription pipeline."""

    def __init__(
        self,
        on_text: Callable[[str, float], None],
        on_status: Callable[[str, str], None],
        on_level: Callable[[float, float], None],
        on_log: Callable[[str], None],
        on_replay: Callable[[], None],
    ):
        self._on_text = on_text
        self._on_status = on_status
        self._on_level = on_level
        self._on_log = on_log
        self._on_replay = on_replay

        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._segment_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4)
        self._vad: SileroStreamingVAD | None = None
        self._segmenter: VADSegmenter | None = None
        self._cfg: AppConfig | None = None
        self._cfg_lock = threading.Lock()
        self._running = False
        self._is_actively_recording = False
        self._lock = threading.Lock()
        self._last_rms = 0.0
        self._last_prob = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    def _get_cfg(self) -> AppConfig:
        with self._cfg_lock:
            assert self._cfg is not None
            return self._cfg

    def _ensure_vad(self) -> SileroStreamingVAD | None:
        if self._vad is None:
            try:
                self._vad = SileroStreamingVAD()
            except Exception as e:
                self._on_log(f"Silero VAD unavailable ({e}); using energy fallback")
                self._vad = None
        return self._vad

    def update_config(self, cfg: AppConfig) -> None:
        """Hot-update live STT/PTT/VAD parameters while the pipeline is running."""
        snap = AppConfig.from_dict(cfg.to_dict())
        with self._cfg_lock:
            if self._cfg is None:
                return
            self._cfg = snap
        self.update_vad_config(snap)

    def update_vad_config(self, cfg: AppConfig) -> None:
        """Hot-update VAD sensitivity/timing sliders while running."""
        seg = self._segmenter
        if seg is not None:
            seg.update_config(
                VADConfig(
                    threshold=cfg.vad_threshold,
                    silence_ms=cfg.vad_silence_ms,
                    min_speech_ms=cfg.vad_min_speech_ms,
                    max_speech_s=cfg.vad_max_speech_s,
                    preroll_ms=cfg.vad_preroll_ms,
                )
            )

    def _wake_worker(self) -> None:
        """Ensure transcription worker wakes up immediately on stop/error."""
        try:
            self._segment_queue.put_nowait(None)
        except queue.Full:
            try:
                self._segment_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._segment_queue.put_nowait(None)
            except queue.Full:
                pass

    def _abort_with_error(self, message: str) -> None:
        """Atomically stop both threads and mark pipeline not running BEFORE emitting error status."""
        with self._lock:
            self._stop_event.set()
            self._running = False
            self._is_actively_recording = False
        self._wake_worker()
        self._on_status("error", message)

    def start(self, cfg: AppConfig) -> tuple[bool, str]:
        with self._lock:
            if self._running:
                return False, "STT pipeline is already running"

            ok, err = validate_stt_config(cfg)
            if not ok:
                return False, err

            with self._cfg_lock:
                self._cfg = AppConfig.from_dict(cfg.to_dict())
            self._stop_event.clear()
            self._is_actively_recording = False
            while not self._segment_queue.empty():
                try:
                    self._segment_queue.get_nowait()
                except queue.Empty:
                    break

            self._running = True
            self._worker_thread = threading.Thread(
                target=self._transcription_worker, name="STT-Worker", daemon=True
            )
            self._capture_thread = threading.Thread(
                target=self._capture_loop, name="STT-Capture", daemon=True
            )
            self._worker_thread.start()
            self._capture_thread.start()
            return True, "STT pipeline started"

    def stop(self) -> None:
        with self._lock:
            cap = self._capture_thread
            wrk = self._worker_thread
            was_running = self._running or (cap is not None and cap.is_alive()) or (wrk is not None and wrk.is_alive())
            self._stop_event.set()
            self._is_actively_recording = False
            self._wake_worker()

        if cap is not None and cap.is_alive():
            cap.join(timeout=2.0)
        if wrk is not None and wrk.is_alive():
            wrk.join(timeout=2.0)

        with self._lock:
            self._running = False
            self._capture_thread = None
            self._worker_thread = None
        if was_running:
            self._on_level(0.0, 0.0)
            self._on_status("idle", "Stopped")

    def _enqueue_segment(self, audio_f32: np.ndarray) -> None:
        if self._stop_event.is_set() or audio_f32.size == 0:
            return
        if self._segment_queue.full():
            try:
                self._segment_queue.get_nowait()
                self._on_log("STT queue full — dropped oldest pending utterance")
            except queue.Empty:
                pass
        try:
            self._segment_queue.put_nowait(audio_f32)
        except queue.Full:
            pass

    @staticmethod
    def _idle_label(cfg: AppConfig) -> str:
        return (
            f"PTT Ready [{cfg.ptt_rec_key}]"
            if cfg.mode == "ptt"
            else f"Listening (Silero VAD · {cfg.stt_engine})"
        )

    def _transcription_worker(self) -> None:
        cfg = self._get_cfg()

        # Pre-load Whisper in worker so first utterance has zero model-load delay
        if cfg.stt_engine == "whisper":
            self._on_status("loading", f"Loading Whisper ({cfg.whisper_model})...")
            try:
                WHISPER_CACHE.get(
                    cfg.whisper_model,
                    device=cfg.whisper_device,
                    compute_type=cfg.whisper_compute_type,
                    log_fn=self._on_log,
                )
            except Exception as e:
                self._on_log(f"Whisper model failed to load: {e}")
                self._abort_with_error(f"Whisper load failed: {e}")
                return

        if not self._stop_event.is_set() and not self._is_actively_recording:
            self._on_status("listening", self._idle_label(self._get_cfg()))

        while not self._stop_event.is_set():
            try:
                segment = self._segment_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if segment is None or self._stop_event.is_set():
                break

            cur_cfg = self._get_cfg()
            t0 = time.perf_counter()
            if not self._is_actively_recording:
                self._on_status("transcribing", "Transcribing...")
            try:
                if cur_cfg.stt_engine == "whisper":
                    text = _transcribe_whisper(segment, cur_cfg, self._on_log)
                elif cur_cfg.stt_engine in ("google_vad", "google_cloud"):
                    text = _transcribe_google(segment, cur_cfg, self._on_log)
                elif cur_cfg.stt_engine == "mimo":
                    text = _transcribe_mimo(segment, cur_cfg, self._stop_event, self._on_log)
                else:
                    text = ""
            except Exception as e:
                self._on_log(f"STT error: {e}")
                text = ""

            stt_ms = (time.perf_counter() - t0) * 1000.0
            if text and not self._stop_event.is_set():
                self._on_text(text, stt_ms)
            elif not self._stop_event.is_set():
                self._on_log(f"STT returned empty ({stt_ms:.0f}ms)")

            if not self._stop_event.is_set() and not self._is_actively_recording:
                self._on_status("listening", self._idle_label(self._get_cfg()))

    def _capture_loop(self) -> None:
        cfg = self._get_cfg()

        dev_idx = resolve_device_index(
            cfg.input_device, kind="input", show_all_hostapis=cfg.show_all_hostapis
        )
        vad = self._ensure_vad()
        if self._stop_event.is_set():
            self._running = False
            return

        def _level_cb(rms: float) -> None:
            self._last_rms = rms
            self._on_level(rms, self._last_prob)

        capture = AudioCapture(device_idx=dev_idx, on_level=_level_cb)
        try:
            capture.start()
        except Exception as e:
            self._on_log(f"Failed to open microphone (device={cfg.input_device!r}): {e}")
            self._abort_with_error(f"Mic error: {e}")
            return

        try:
            if cfg.mode == "ptt":
                self._run_ptt_capture(capture, vad)
            elif cfg.stt_engine == "google_cloud":
                self._run_fixed_chunk_capture(capture)
            else:
                self._run_vad_capture(capture, vad)
        except Exception as e:
            self._on_log(f"Audio capture crashed: {e}")
            self._abort_with_error(f"Capture error: {e}")
        finally:
            capture.stop()
            self._segmenter = None
            self._is_actively_recording = False
            self._last_prob = 0.0
            self._on_level(0.0, 0.0)
            self._stop_event.set()
            self._wake_worker()
            with self._lock:
                self._running = False

    @staticmethod
    def _peak_frame_rms(clip: np.ndarray) -> float:
        """Compute max frame RMS across 512-sample windows so brief words aren't diluted by silence."""
        if clip.size < CAPTURE_FRAME_SAMPLES:
            return float(np.sqrt(np.mean(clip * clip))) if clip.size else 0.0
        n_frames = clip.size // CAPTURE_FRAME_SAMPLES
        framed = clip[: n_frames * CAPTURE_FRAME_SAMPLES].reshape(n_frames, CAPTURE_FRAME_SAMPLES)
        rms_per_frame = np.sqrt(np.mean(framed * framed, axis=1))
        return float(np.max(rms_per_frame))

    def _run_ptt_capture(
        self,
        capture: AudioCapture,
        vad: SileroStreamingVAD | None,
    ) -> None:
        cfg = self._get_cfg()
        rec_vk = resolve_vk(cfg.ptt_rec_key)
        play_vk = resolve_vk(cfg.ptt_play_key)
        last_rec_name = cfg.ptt_rec_key
        last_play_name = cfg.ptt_play_key

        preroll_frames = max(1, int(round(cfg.ptt_preroll_ms / FRAME_MS)))
        preroll: collections.deque[np.ndarray] = collections.deque(maxlen=preroll_frames)
        recorded: list[np.ndarray] = []
        held_frames = 0
        recording = False
        play_was_down = is_vk_held(play_vk)
        rec_wait_release = is_vk_held(rec_vk)
        was_binding = False
        last_binding_seq = get_binding_seq()
        max_ptt_frames = int(round(45.0 * TARGET_CAPTURE_SR / CAPTURE_FRAME_SAMPLES))

        self._on_log(
            f"PTT listening — hold [{cfg.ptt_rec_key}] to talk, press [{cfg.ptt_play_key}] to replay"
        )

        def _submit_clip(cur_cfg: AppConfig, frames_list: list[np.ndarray], n_held: int) -> None:
            if not frames_list:
                self._on_status("listening", self._idle_label(cur_cfg))
                return
            clip = np.concatenate(frames_list, axis=0)
            held_ms = n_held * FRAME_MS
            dur_ms = (clip.size / TARGET_CAPTURE_SR) * 1000.0
            peak_rms = self._peak_frame_rms(clip)

            if held_ms < 90.0 or peak_rms < 0.0025:
                self._on_log(f"Ignored too short/silent PTT clip (held={held_ms:.0f}ms, peak={peak_rms:.4f})")
                self._on_status("listening", self._idle_label(cur_cfg))
            elif (
                vad is not None
                and peak_rms < 0.04
                and not vad.has_speech(clip, threshold=0.18, min_frames=1)
            ):
                self._on_log(f"Ignored non-speech PTT clip ({dur_ms:.0f}ms)")
                self._on_status("listening", self._idle_label(cur_cfg))
            else:
                self._on_log(f"Captured {dur_ms / 1000.0:.2f}s audio -> transcribing")
                self._enqueue_segment(clip)

        while not self._stop_event.is_set():
            frame = capture.read_frame(timeout=0.015)

            cur_binding_seq = get_binding_seq()
            if is_binding_active():
                if recording:
                    recording = False
                    self._is_actively_recording = False
                    self._last_prob = 0.0
                    recorded.clear()
                    held_frames = 0
                    self._on_log("Recording cancelled (key rebinding)")
                    self._on_status("listening", self._idle_label(self._get_cfg()))
                was_binding = True
                last_binding_seq = cur_binding_seq
                if frame is not None:
                    preroll.append(frame)
                continue

            binding_finished = was_binding or (cur_binding_seq != last_binding_seq)
            last_binding_seq = cur_binding_seq
            if binding_finished and recording:
                recording = False
                self._is_actively_recording = False
                self._last_prob = 0.0
                recorded.clear()
                held_frames = 0
                self._on_log("Recording cancelled (key rebinding)")
                self._on_status("listening", self._idle_label(self._get_cfg()))

            cur_cfg = self._get_cfg()
            rec_key_changed = False
            play_key_changed = False
            # Hot-reload PTT keys or preroll buffer if user changed them live
            if cur_cfg.ptt_rec_key != last_rec_name:
                try:
                    rec_vk = resolve_vk(cur_cfg.ptt_rec_key)
                    last_rec_name = cur_cfg.ptt_rec_key
                    rec_key_changed = True
                except ValueError:
                    pass
            if cur_cfg.ptt_play_key != last_play_name:
                try:
                    play_vk = resolve_vk(cur_cfg.ptt_play_key)
                    last_play_name = cur_cfg.ptt_play_key
                    play_key_changed = True
                except ValueError:
                    pass
            desired_preroll = max(1, int(round(cur_cfg.ptt_preroll_ms / FRAME_MS)))
            if preroll.maxlen != desired_preroll:
                preroll = collections.deque(preroll, maxlen=desired_preroll)

            held = is_vk_held(rec_vk)
            play_down = is_vk_held(play_vk)

            if binding_finished:
                was_binding = False
                play_was_down = play_down
                if held:
                    rec_wait_release = True

            if rec_key_changed:
                if recording:
                    recording = False
                    self._is_actively_recording = False
                    self._last_prob = 0.0
                    recorded.clear()
                    held_frames = 0
                if held:
                    rec_wait_release = True
                self._on_status("listening", self._idle_label(cur_cfg))

            if play_key_changed:
                play_was_down = play_down

            if rec_wait_release:
                if not held:
                    rec_wait_release = False
                else:
                    held = False

            if play_down and not play_was_down and not recording:
                self._on_replay()
            play_was_down = play_down

            if held and not recording:
                recording = True
                self._is_actively_recording = True
                recorded = list(preroll)
                held_frames = 0
                self._last_prob = 1.0
                self._on_status("recording", f"Recording [{last_rec_name}]...")
                self._on_log("Recording started")

            if recording:
                if frame is not None:
                    recorded.append(frame)
                    held_frames += 1
                if not held or len(recorded) >= max_ptt_frames:
                    if len(recorded) >= max_ptt_frames and held:
                        self._on_log("Max PTT duration (45s) reached — splitting utterance")
                    recording = False
                    self._is_actively_recording = False
                    self._last_prob = 0.0
                    clip_frames = list(recorded)
                    n_held = held_frames
                    recorded.clear()
                    held_frames = 0
                    _submit_clip(cur_cfg, clip_frames, n_held)
            else:
                if frame is not None:
                    preroll.append(frame)

    def _run_vad_capture(
        self,
        capture: AudioCapture,
        vad: SileroStreamingVAD | None,
    ) -> None:
        cfg = self._get_cfg()
        vad_fn: Callable[[np.ndarray], float]
        if vad is not None:
            vad.reset()
            vad_fn = vad
        else:
            vad_fn = lambda f: min(1.0, float(np.sqrt(np.mean(f * f))) * 20.0)

        seg = VADSegmenter(
            vad_fn,
            VADConfig(
                threshold=cfg.vad_threshold,
                silence_ms=cfg.vad_silence_ms,
                min_speech_ms=cfg.vad_min_speech_ms,
                max_speech_s=cfg.vad_max_speech_s,
                preroll_ms=cfg.vad_preroll_ms,
            ),
        )
        self._segmenter = seg
        was_speaking = False
        self._on_log(
            f"Continuous VAD active (Silero v6 ONNX, threshold={cfg.vad_threshold:.2f}, "
            f"silence={cfg.vad_silence_ms}ms)"
        )

        while not self._stop_event.is_set():
            frame = capture.read_frame(timeout=0.05)
            if frame is None:
                continue
            segment, prob = seg.process_frame(frame)
            self._last_prob = prob

            if seg.is_speaking and not was_speaking:
                was_speaking = True
                self._is_actively_recording = True
                self._on_status("recording", "Speech detected...")
            elif not seg.is_speaking and was_speaking:
                was_speaking = False
                self._is_actively_recording = False
                if segment is None:
                    self._on_status("listening", self._idle_label(self._get_cfg()))

            if segment is not None:
                dur_s = segment.size / TARGET_CAPTURE_SR
                self._on_log(f"VAD utterance captured ({dur_s:.2f}s)")
                self._enqueue_segment(segment)

    def _run_fixed_chunk_capture(self, capture: AudioCapture) -> None:
        """2-second fixed chunking for Google Cloud full-cloud VAD mode."""
        frames_per_chunk = int(round(2.0 * TARGET_CAPTURE_SR / CAPTURE_FRAME_SAMPLES))
        buf: list[np.ndarray] = []
        self._on_log("Google Cloud VAD active (2.0s streaming chunks)")
        while not self._stop_event.is_set():
            frame = capture.read_frame(timeout=0.05)
            if frame is None:
                continue
            buf.append(frame)
            if len(buf) >= frames_per_chunk:
                clip = np.concatenate(buf, axis=0)
                buf.clear()
                if self._peak_frame_rms(clip) >= 0.003:
                    self._enqueue_segment(clip)
