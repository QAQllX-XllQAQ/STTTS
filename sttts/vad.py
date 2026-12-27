"""Low-latency streaming Silero VAD v6 (ONNX) speech segmenter."""

from __future__ import annotations

import collections
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32ms @ 16kHz — native Silero VAD v6 frame size
CONTEXT_SAMPLES = 64
FRAME_MS = FRAME_SAMPLES * 1000.0 / SAMPLE_RATE  # 32.0 ms


class SileroStreamingVAD:
    """Stateful streaming Silero VAD v6 using the ONNX model bundled in faster-whisper.

    Processes 512-sample (32ms) mono float32 frames at 16kHz in ~0.13ms on CPU
    with zero GPU VRAM overhead.
    """

    def __init__(self, model_path: str | None = None):
        import importlib.util
        import onnxruntime

        if model_path is None:
            spec = importlib.util.find_spec("faster_whisper")
            if spec and spec.origin:
                model_path = os.path.join(os.path.dirname(spec.origin), "assets", "silero_vad_v6.onnx")
            else:
                from faster_whisper.utils import get_assets_path
                model_path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {model_path}")

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4

        self._session = onnxruntime.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def __call__(self, frame: np.ndarray) -> float:
        """Compute speech probability in [0.0, 1.0] for one 512-sample float32 frame."""
        arr = np.asarray(frame, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != FRAME_SAMPLES:
            if arr.shape[1] < FRAME_SAMPLES:
                arr = np.pad(arr, ((0, 0), (0, FRAME_SAMPLES - arr.shape[1])))
            else:
                arr = arr[:, :FRAME_SAMPLES]

        inp = np.concatenate([self._context, arr], axis=1)
        out, self._h, self._c = self._session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        self._context = arr[:, -CONTEXT_SAMPLES:].copy()
        return float(np.ravel(out)[0])

    def has_speech(self, audio: np.ndarray, threshold: float = 0.35, min_frames: int = 2) -> bool:
        """Check whether an offline 16kHz float32 clip contains speech (used to gate PTT)."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size < FRAME_SAMPLES:
            return False
        # Preserve streaming state across offline checks by using fresh zero states
        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = np.zeros((1, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        hits = 0
        n_frames = arr.size // FRAME_SAMPLES
        for i in range(n_frames):
            chunk = arr[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES].reshape(1, FRAME_SAMPLES)
            inp = np.concatenate([ctx, chunk], axis=1)
            out, h, c = self._session.run(None, {"input": inp, "h": h, "c": c})
            ctx = chunk[:, -CONTEXT_SAMPLES:]
            if float(np.ravel(out)[0]) >= threshold:
                hits += 1
                if hits >= min_frames:
                    return True
        return False


@dataclass
class VADConfig:
    threshold: float = 0.50
    silence_ms: int = 500
    min_speech_ms: int = 250
    max_speech_s: float = 15.0
    preroll_ms: int = 300
    onset_frames: int = 2  # require N consecutive speech frames to reject clicks


class VADSegmenter:
    """Streaming speech utterance segmenter driven by SileroStreamingVAD."""

    def __init__(self, vad: SileroStreamingVAD | Callable[[np.ndarray], float], cfg: VADConfig | None = None):
        self._vad = vad
        self.cfg = cfg or VADConfig()
        self._preroll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, int(round(self.cfg.preroll_ms / FRAME_MS)))
        )
        self._speech_frames: list[np.ndarray] = []
        self._in_speech = False
        self._onset_count = 0
        self._silence_count = 0
        self._active_speech_frames = 0
        self.last_prob: float = 0.0

    def update_config(self, cfg: VADConfig) -> None:
        self.cfg = cfg
        new_max = max(1, int(round(cfg.preroll_ms / FRAME_MS)))
        if self._preroll.maxlen != new_max:
            self._preroll = collections.deque(self._preroll, maxlen=new_max)

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._preroll.clear()
        self._speech_frames.clear()
        self._in_speech = False
        self._onset_count = 0
        self._silence_count = 0
        self._active_speech_frames = 0
        self.last_prob = 0.0
        if hasattr(self._vad, "reset"):
            self._vad.reset()

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray | None, float]:
        """Feed one 512-sample 16kHz float32 frame.

        Returns (completed_segment_or_None, speech_probability).
        """
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        prob = float(self._vad(frame))
        self.last_prob = prob

        # Hysteresis: once triggered, use slightly lower release threshold to avoid mid-word chops
        release_thresh = max(0.15, self.cfg.threshold * 0.72)
        is_speech = prob >= (release_thresh if self._in_speech else self.cfg.threshold)

        max_frames = max(10, int(round(self.cfg.max_speech_s * 1000.0 / FRAME_MS)))
        silence_limit = max(3, int(round(self.cfg.silence_ms / FRAME_MS)))
        min_speech_frames = max(2, int(round(self.cfg.min_speech_ms / FRAME_MS)))

        if not self._in_speech:
            self._preroll.append(frame)
            if is_speech:
                self._onset_count += 1
                if self._onset_count >= self.cfg.onset_frames:
                    self._in_speech = True
                    self._speech_frames = list(self._preroll)
                    self._active_speech_frames = self._onset_count
                    self._silence_count = 0
                    self._onset_count = 0
            else:
                self._onset_count = 0
            return None, prob

        # Currently inside an utterance
        self._speech_frames.append(frame)
        if is_speech:
            self._active_speech_frames += 1
            self._silence_count = 0
        else:
            self._silence_count += 1

        reached_silence = self._silence_count >= silence_limit
        reached_max = len(self._speech_frames) >= max_frames

        if reached_silence or reached_max:
            segment = None
            if self._active_speech_frames >= min_speech_frames:
                segment = np.concatenate(self._speech_frames, axis=0)
            self._speech_frames.clear()
            self._preroll.clear()
            self._in_speech = False
            self._silence_count = 0
            self._active_speech_frames = 0
            self._onset_count = 0
            if hasattr(self._vad, "reset"):
                self._vad.reset()
            return segment, prob

        return None, prob

    def flush(self) -> np.ndarray | None:
        """Flush any in-progress utterance (e.g., on shutdown if long enough)."""
        min_speech_frames = max(2, int(round(self.cfg.min_speech_ms / FRAME_MS)))
        segment = None
        if self._in_speech and self._active_speech_frames >= min_speech_frames and self._speech_frames:
            segment = np.concatenate(self._speech_frames, axis=0)
        self.reset()
        return segment
