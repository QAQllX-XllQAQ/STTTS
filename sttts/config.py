"""Typed configuration management with atomic JSON persistence and legacy migration."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"


@dataclass
class AppConfig:
    """Application settings persisted in config.json."""

    # ── Pipeline Mode ──
    mode: str = "ptt"  # "ptt" | "continuous"
    auto_start_ptt: bool = False
    auto_start_gptsovits: bool = False
    minimize_to_tray: bool = False

    # ── STT Engine ──
    stt_engine: str = "whisper"  # "whisper" | "mimo" | "google_vad" | "google_cloud"
    stt_language: str = "zh"  # "auto" | "zh" | "ja" | "en" | "yue" | "ko"
    whisper_model: str = "small"
    whisper_device: str = "auto"  # "auto" | "cuda" | "cpu"
    whisper_compute_type: str = "auto"  # "auto" | "float16" | "int8_float16" | "int8"
    whisper_beam_size: int = 1
    google_api_key: str = ""
    google_model: str = "default"
    mimo_api_key: str = ""

    # ── Push-to-Talk ──
    ptt_rec_key: str = "numlock"
    ptt_play_key: str = "`"
    ptt_preroll_ms: int = 150

    # ── Continuous VAD (Silero v6 ONNX) ──
    vad_threshold: float = 0.50
    vad_silence_ms: int = 500
    vad_min_speech_ms: int = 250
    vad_max_speech_s: float = 15.0
    vad_preroll_ms: int = 300

    # ── TTS Engine ──
    tts_engine: str = "gpt"  # "gpt" | "edge" | "google" | "mimo"
    edge_voice: str = "zh-CN-XiaoxiaoNeural"
    google_voice: str = "Auto (default)"
    mimo_voice: str = "mimo_default"

    # ── GPT-SoVITS ──
    gpt_url: str = "http://127.0.0.1:9880"
    gpt_model: str = ""  # discovered model name, preset, or "custom"
    gpt_ckpt: str = ""
    gpt_pth: str = ""
    gpt_version: str = "auto"  # "auto" | "v1" | "v2" | "v2Pro" | "v2ProPlus" | "v3" | "v4"
    gpt_device: str = "cuda"  # "cuda" | "cpu"
    gpt_is_half: bool = True
    gpt_ref_audio: str = ""
    gpt_prompt_text: str = ""
    gpt_prompt_lang: str = "zh"
    gpt_text_lang: str = "zh"
    gpt_top_k: int = 10
    gpt_top_p: float = 0.6
    gpt_temperature: float = 0.5
    gpt_speed_factor: float = 1.0
    gpt_repetition_penalty: float = 1.35
    gpt_text_split: str = "cut5"
    gpt_streaming_mode: int = 2  # 0=Off, 1=Sentence, 2=Token(balanced), 3=Token(fast)

    # ── Audio I/O ──
    input_device: str = ""
    output_device: str = ""
    monitor_device: str = ""  # optional secondary output (e.g. headphones)
    output_gain: float = 1.0
    monitor_gain: float = 0.8
    interrupt_on_new_tts: bool = True
    show_all_hostapis: bool = False

    def active_voice(self) -> str:
        """Return the configured voice for the currently selected non-GPT TTS engine."""
        if self.tts_engine == "edge":
            return self.edge_voice
        if self.tts_engine == "google":
            return self.google_voice
        if self.tts_engine == "mimo":
            return self.mimo_voice
        return ""

    def set_active_voice(self, voice: str) -> None:
        if self.tts_engine == "edge":
            self.edge_voice = voice
        elif self.tts_engine == "google":
            self.google_voice = voice
        elif self.tts_engine == "mimo":
            self.mimo_voice = voice

    def clamp(self) -> "AppConfig":
        """Clamp numeric fields into safe operating ranges."""
        self.whisper_beam_size = max(1, min(5, int(self.whisper_beam_size)))
        self.ptt_preroll_ms = max(0, min(1000, int(self.ptt_preroll_ms)))
        self.vad_threshold = max(0.05, min(0.95, float(self.vad_threshold)))
        self.vad_silence_ms = max(150, min(3000, int(self.vad_silence_ms)))
        self.vad_min_speech_ms = max(100, min(2000, int(self.vad_min_speech_ms)))
        self.vad_max_speech_s = max(3.0, min(60.0, float(self.vad_max_speech_s)))
        self.vad_preroll_ms = max(0, min(1000, int(self.vad_preroll_ms)))
        self.gpt_top_k = max(1, min(100, int(self.gpt_top_k)))
        self.gpt_top_p = max(0.05, min(1.0, float(self.gpt_top_p)))
        self.gpt_temperature = max(0.05, min(2.0, float(self.gpt_temperature)))
        self.gpt_speed_factor = max(0.3, min(2.5, float(self.gpt_speed_factor)))
        self.gpt_repetition_penalty = max(1.0, min(3.0, float(self.gpt_repetition_penalty)))
        self.gpt_streaming_mode = max(0, min(3, int(self.gpt_streaming_mode)))
        self.output_gain = max(0.0, min(2.5, float(self.output_gain)))
        self.monitor_gain = max(0.0, min(2.5, float(self.monitor_gain)))
        if self.mode not in ("ptt", "continuous"):
            self.mode = "ptt"
        if self.stt_engine not in ("whisper", "mimo", "google_vad", "google_cloud"):
            self.stt_engine = "whisper"
        if self.tts_engine not in ("gpt", "edge", "google", "mimo"):
            self.tts_engine = "gpt"
        if self.gpt_device not in ("cuda", "cpu"):
            self.gpt_device = "cuda"
        if self.gpt_device == "cpu":
            self.gpt_is_half = False
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        """Construct AppConfig from a v3 dict or migrate from a legacy PySimpleGUI dict."""
        if _looks_like_legacy(data):
            data = _migrate_legacy(data)
        cfg = cls()
        valid_fields = {f.name: f for f in fields(cls)}
        for key, value in data.items():
            if key not in valid_fields or value is None:
                continue
            default_val = getattr(cfg, key)
            try:
                if isinstance(default_val, bool):
                    coerced = value if isinstance(value, bool) else str(value).lower() in ("true", "1", "yes")
                elif isinstance(default_val, int):
                    coerced = int(float(value))
                elif isinstance(default_val, float):
                    coerced = float(value)
                else:
                    coerced = str(value)
                setattr(cfg, key, coerced)
            except (ValueError, TypeError):
                pass
        return cfg.clamp()


def _looks_like_legacy(data: dict[str, Any]) -> bool:
    legacy_markers = {"STT_W", "STT_G", "STT_MIMO", "TTS_GPT", "MODE_PTT", "DEV_IN", "REF"}
    return any(k in data for k in legacy_markers) and "stt_engine" not in data


def _migrate_legacy(old: dict[str, Any]) -> dict[str, Any]:
    """One-time migration from legacy uppercase PySimpleGUI config.json."""
    out: dict[str, Any] = {}

    if old.get("STT_MIMO"):
        out["stt_engine"] = "mimo"
    elif old.get("STT_G"):
        out["stt_engine"] = "google_cloud" if old.get("GM_CLOUD") else "google_vad"
    else:
        out["stt_engine"] = "whisper"

    out["mode"] = "ptt" if old.get("MODE_PTT", True) else "continuous"

    if old.get("TTS_EDGE"):
        out["tts_engine"] = "edge"
    elif old.get("TTS_GOOGLE"):
        out["tts_engine"] = "google"
    elif old.get("TTS_MIMO"):
        out["tts_engine"] = "mimo"
    else:
        out["tts_engine"] = "gpt"

    mapping = {
        "MIMO_KEY": "mimo_api_key",
        "MIMO_LANG": "stt_language",
        "GKEY": "google_api_key",
        "GOOGLE_MODEL": "google_model",
        "WHISPER_MODEL": "whisper_model",
        "PTT_REC": "ptt_rec_key",
        "PTT_PLAY": "ptt_play_key",
        "REF": "gpt_ref_audio",
        "PROMPT_TEXT": "gpt_prompt_text",
        "PROMPT_LANG": "gpt_prompt_lang",
        "TEXT_LANG": "gpt_text_lang",
        "GPT_CKPT": "gpt_ckpt",
        "GPT_PTH": "gpt_pth",
        "GPT_URL": "gpt_url",
        "TOP_K": "gpt_top_k",
        "TOP_P": "gpt_top_p",
        "TEMPERATURE": "gpt_temperature",
        "SPEED_FACTOR": "gpt_speed_factor",
        "REPETITION_PENALTY": "gpt_repetition_penalty",
        "TEXT_SPLIT": "gpt_text_split",
        "DEV_IN": "input_device",
        "DEV_OUT": "output_device",
    }
    for old_k, new_k in mapping.items():
        if old_k in old and old[old_k] not in (None, ""):
            out[new_k] = old[old_k]

    # Prefer auto version detection instead of stale legacy 'v1' overrides
    out["gpt_version"] = "auto"

    voice = old.get("VOICE", "")
    if voice:
        if out["tts_engine"] == "google":
            out["google_voice"] = voice
        elif out["tts_engine"] == "mimo":
            out["mimo_voice"] = voice
        else:
            out["edge_voice"] = voice

    return out


def load_config(path: Path | str = CONFIG_PATH) -> AppConfig:
    """Load AppConfig from disk (migrating legacy config if encountered)."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return AppConfig()
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return AppConfig()
        was_legacy = _looks_like_legacy(raw)
        cfg = AppConfig.from_dict(raw)
        if was_legacy:
            save_config(cfg, cfg_path)
        return cfg
    except (json.JSONDecodeError, OSError):
        return AppConfig()


def save_config(cfg: AppConfig, path: Path | str = CONFIG_PATH) -> None:
    """Atomically persist AppConfig to JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".json", dir=str(cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, cfg_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def reset_config(path: Path | str = CONFIG_PATH) -> AppConfig:
    """Reset config file to clean defaults and return the new AppConfig."""
    cfg = AppConfig()
    save_config(cfg, path)
    return cfg


def get_default_ref_audio() -> str:
    """Return a default reference audio path if one exists in the project."""
    for candidate in (
        PROJECT_ROOT / "GPT-SoVITS" / "ref_audio.wav",
        PROJECT_ROOT / "ref_audio.wav",
    ):
        if candidate.is_file():
            return str(candidate)
    return ""
