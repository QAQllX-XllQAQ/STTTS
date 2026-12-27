"""GPT-SoVITS process lifecycle (Windows Job Object), model discovery, and config management."""

from __future__ import annotations

import collections
import ctypes
import ctypes.wintypes
import hashlib
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import requests
import yaml

from .config import PROJECT_ROOT

GPTSOVITS_DIR = PROJECT_ROOT / "GPT-SoVITS"
GPTSOVITS_API_PATH = GPTSOVITS_DIR / "api_v2.py"
GPTSOVITS_CONFIG_PATH = GPTSOVITS_DIR / "GPT_SoVITS" / "configs" / "tts_infer.yaml"

# Exact port of GPT-SoVITS/GPT_SoVITS/process_ckpt.py binary SoVITS version detection
_HEAD2VERSION = {
    b"00": "v1",
    b"01": "v2",
    b"02": "v3",
    b"03": "v3",
    b"04": "v4",
    b"05": "v2Pro",
    b"06": "v2ProPlus",
}

_HASH_PRETRAINED = {
    "dc3c97e17592963677a4a1681f30c653": "v1",
    "43797be674a37c1c83ee81081941ed0f": "v3",
    "6642b37f3dbb1f76882b69937c95a5f3": "v2",
    "4f26b9476d0c5033e04162c486074374": "v4",
    "c7e9fce2223f3db685cdfa1e6368728a": "v2Pro",
    "66b313e39455b57ab1b0bc0b239c9d0a": "v2ProPlus",
}

_MODEL_SCAN_SKIP = {
    ".git",
    "__pycache__",
    "GPT-SoVITS",
    "GPT_SoVITS",
    "pretrained_models",
    "RealtimeSTT",
    "sttts",
    "tests",
    "venv",
    ".venv",
    "runtime",
}

_WAV_RE = re.compile(r"\.(wav|flac|ogg)$", re.IGNORECASE)
_TQDM_RE = re.compile(r"\d+%\|[^|]*\|")
V1_SUPPORTED_LANGS = frozenset({"auto", "en", "zh", "ja", "all_zh", "all_ja"})


def sanitize_gpt_lang(lang: str, version: str = "") -> str:
    """Ensure language code is supported by the active GPT-SoVITS model version."""
    code = (lang or "zh").strip().lower()
    if version == "v1" and code not in V1_SUPPORTED_LANGS:
        if code in ("yue", "all_yue"):
            return "zh"
        return "auto"
    return code


def is_local_host(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in ("127.0.0.1", "localhost", "0.0.0.0", "::1", "")


@dataclass
class RefAudioSuggestion:
    path: str
    prompt_text: str
    lang: str


@dataclass
class ModelInfo:
    name: str
    ckpt: str
    pth: str
    version: str
    is_preset: bool = False
    ref_audios: list[RefAudioSuggestion] = field(default_factory=list)


@dataclass
class ServerHealth:
    running: bool
    version: str = ""
    device: str = ""
    is_half: bool = False
    t2s_weights: str = ""
    vits_weights: str = ""
    label: str = "Offline"


def guess_text_language(text: str) -> str:
    """Heuristically guess prompt language ('ja', 'ko', 'zh', or 'en') from filename/text."""
    if not text:
        return "zh"
    # Hiragana / Katakana (fullwidth & halfwidth) strongly indicate Japanese
    if re.search(r"[\u3040-\u30ff\uff66-\uff9f]", text):
        return "ja"
    # Hangul syllables & Jamo (precomposed NFC, decomposed NFD, compatibility Jamo) indicate Korean
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def detect_sovits_version(pth_path: str) -> str:
    """Accurately detect GPT-SoVITS version from a .pth file in <1ms without PyTorch.

    Mirrors GPT-SoVITS/GPT_SoVITS/process_ckpt.py:get_sovits_version_from_path_fast(),
    with filename and sibling Readme.txt fallback.
    """
    if not pth_path or not os.path.isfile(pth_path):
        return ""

    # 1. Binary inspection (pretrained MD5, custom 2-byte header, or zip file size)
    try:
        with open(pth_path, "rb") as f:
            head8k = f.read(8192)
        if len(head8k) >= 2:
            digest = hashlib.md5(head8k).hexdigest()
            if digest in _HASH_PRETRAINED:
                return _HASH_PRETRAINED[digest]
            magic = head8k[:2]
            if magic != b"PK" and magic in _HEAD2VERSION:
                return _HEAD2VERSION[magic]
            if magic == b"PK":
                size = os.path.getsize(pth_path)
                if size < 82978 * 1024:
                    return "v1"
                if size < 700 * 1024 * 1024:
                    return "v2"
                return "v3"
    except OSError:
        pass

    # 2. Filename token fallback
    fname_lower = os.path.basename(pth_path).lower()
    for token, ver in (
        ("v2proplus", "v2ProPlus"),
        ("v2pro", "v2Pro"),
        ("v4", "v4"),
        ("v3", "v3"),
        ("v2", "v2"),
        ("v1", "v1"),
    ):
        if token in fname_lower:
            return ver

    # 3. Sibling Readme fallback
    try:
        parent = os.path.dirname(pth_path)
        for fname in os.listdir(parent):
            if not fname.lower().endswith((".txt", ".md")):
                continue
            with open(os.path.join(parent, fname), "r", encoding="utf-8", errors="replace") as f:
                m = re.search(r"GPT-SoVITS\s*v\s*([1-4])", f.read(), re.IGNORECASE)
            if m:
                return "v" + m.group(1)
    except OSError:
        pass

    return ""


def _scan_companion_refs(model_dir: str) -> list[RefAudioSuggestion]:
    """Find companion reference audio WAV files near a voice model."""
    refs: list[RefAudioSuggestion] = []
    seen: set[str] = set()
    search_dirs = [model_dir]

    # Also check GPT-SoVITS/audio/<model_folder_name> and sibling ref folders
    folder_name = os.path.basename(model_dir)
    audio_dir = GPTSOVITS_DIR / "audio" / folder_name
    if audio_dir.is_dir():
        search_dirs.append(str(audio_dir))

    parent = os.path.dirname(model_dir)
    grandparent = os.path.dirname(parent)
    for extra in (parent, grandparent):
        if extra and os.path.isdir(extra):
            try:
                for sub in os.listdir(extra):
                    sub_path = os.path.join(extra, sub)
                    if os.path.isdir(sub_path) and ("参考" in sub or "ref" in sub.lower()):
                        search_dirs.append(sub_path)
            except OSError:
                pass

    for d in search_dirs:
        try:
            for fname in sorted(os.listdir(d)):
                if not _WAV_RE.search(fname):
                    continue
                full = os.path.normpath(os.path.join(d, fname)).replace("\\", "/")
                key = os.path.normcase(full)
                if key in seen:
                    continue
                seen.add(key)
                stem = os.path.splitext(fname)[0].strip()
                refs.append(
                    RefAudioSuggestion(
                        path=full,
                        prompt_text=stem,
                        lang=guess_text_language(stem),
                    )
                )
        except OSError:
            pass
    return refs


def discover_models(root: Path = PROJECT_ROOT) -> list[ModelInfo]:
    """Scan local directories + tts_infer.yaml presets for GPT-SoVITS models."""
    models: list[ModelInfo] = []
    seen_pairs: set[tuple[str, str]] = set()
    used_names: set[str] = set()

    # Scan GPT-SoVITS/models, then root voice pack folders, then GPT_weights+SoVITS_weights
    scan_dirs: list[Path] = []
    models_dir = root / "GPT-SoVITS" / "models"
    if models_dir.is_dir():
        scan_dirs.append(models_dir)
    try:
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and entry.name not in _MODEL_SCAN_SKIP and not entry.name.startswith("."):
                scan_dirs.append(entry)
    except OSError:
        pass

    for scan in scan_dirs:
        for dirpath, dirnames, filenames in os.walk(scan):
            dirnames[:] = [d for d in dirnames if d not in _MODEL_SCAN_SKIP and not d.startswith(".")]
            ckpts = sorted(f for f in filenames if f.lower().endswith(".ckpt"))
            pths = sorted(f for f in filenames if f.lower().endswith(".pth"))
            if not ckpts or not pths:
                continue

            pairs: list[tuple[str, str]] = []
            used_pths: set[str] = set()
            for c in ckpts:
                stem = os.path.splitext(c)[0]
                hit = next((p for p in pths if p not in used_pths and os.path.splitext(p)[0] == stem), None)
                if hit:
                    used_pths.add(hit)
                    pairs.append((c, hit))
            rem_c = [c for c in ckpts if c not in {p[0] for p in pairs}]
            rem_p = [p for p in pths if p not in used_pths]
            pairs.extend(zip(rem_c, rem_p))

            for c, p in pairs:
                pair_sig = (c.lower(), p.lower())
                if pair_sig in seen_pairs:
                    continue
                seen_pairs.add(pair_sig)

                ckpt_full = os.path.normpath(os.path.join(dirpath, c)).replace("\\", "/")
                pth_full = os.path.normpath(os.path.join(dirpath, p)).replace("\\", "/")
                name = os.path.splitext(c)[0]
                if name in used_names:
                    name = f"{name} ({os.path.basename(dirpath)})"
                used_names.add(name)

                models.append(
                    ModelInfo(
                        name=name,
                        ckpt=ckpt_full,
                        pth=pth_full,
                        version=detect_sovits_version(pth_full) or "v2",
                        is_preset=False,
                        ref_audios=_scan_companion_refs(dirpath),
                    )
                )

    # Also check paired GPT_weights / SoVITS_weights folders (skip duplicates already found)
    gpt_w = root / "GPT-SoVITS" / "GPT_weights"
    sov_w = root / "GPT-SoVITS" / "SoVITS_weights"
    if gpt_w.is_dir() and sov_w.is_dir():
        ckpts = sorted(f for f in os.listdir(gpt_w) if f.lower().endswith(".ckpt"))
        pths = sorted(f for f in os.listdir(sov_w) if f.lower().endswith(".pth"))
        for c, p in zip(ckpts, pths):
            pair_sig = (c.lower(), p.lower())
            if pair_sig in seen_pairs:
                continue
            seen_pairs.add(pair_sig)
            ckpt_full = str((gpt_w / c).resolve()).replace("\\", "/")
            pth_full = str((sov_w / p).resolve()).replace("\\", "/")
            name = os.path.splitext(c)[0]
            if name not in used_names:
                used_names.add(name)
                models.append(
                    ModelInfo(
                        name=name,
                        ckpt=ckpt_full,
                        pth=pth_full,
                        version=detect_sovits_version(pth_full) or "v1",
                        is_preset=False,
                        ref_audios=[],
                    )
                )

    # Append official presets from tts_infer.yaml whose weights exist (or keep standard presets listed)
    try:
        if GPTSOVITS_CONFIG_PATH.is_file():
            with GPTSOVITS_CONFIG_PATH.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            for key, sec in cfg.items():
                if key == "custom" or not isinstance(sec, dict) or key in used_names:
                    continue
                ckpt_rel = sec.get("t2s_weights_path", "")
                pth_rel = sec.get("vits_weights_path", "")
                # Only expose presets whose files exist on disk so user doesn't pick missing models
                ckpt_abs = GPTSOVITS_DIR / ckpt_rel if ckpt_rel and not os.path.isabs(ckpt_rel) else Path(ckpt_rel)
                pth_abs = GPTSOVITS_DIR / pth_rel if pth_rel and not os.path.isabs(pth_rel) else Path(pth_rel)
                if ckpt_rel and pth_rel and ckpt_abs.is_file() and pth_abs.is_file():
                    used_names.add(key)
                    models.append(
                        ModelInfo(
                            name=key,
                            ckpt=ckpt_rel,
                            pth=pth_rel,
                            version=str(sec.get("version", key)),
                            is_preset=True,
                        )
                    )
    except Exception:
        pass

    return models


def read_custom_yaml_cfg(config_path: Path = GPTSOVITS_CONFIG_PATH) -> dict:
    try:
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            return cfg.get("custom") or {}
    except Exception:
        pass
    return {}


def write_tts_infer_config(
    ckpt_path: str,
    pth_path: str,
    version: str = "auto",
    device: str = "cuda",
    is_half: bool = True,
    config_path: Path = GPTSOVITS_CONFIG_PATH,
) -> tuple[bool, str, str]:
    """Update the 'custom' section of tts_infer.yaml (UTF-8, CUDA-first).

    Returns (ok, message, resolved_version).
    """
    if not ckpt_path or not pth_path:
        return False, "Both .ckpt and .pth paths are required", ""

    # Resolve relative paths against GPT-SoVITS dir when checking existence
    ckpt_check = Path(ckpt_path) if os.path.isabs(ckpt_path) else GPTSOVITS_DIR / ckpt_path
    pth_check = Path(pth_path) if os.path.isabs(pth_path) else GPTSOVITS_DIR / pth_path
    if not ckpt_check.is_file():
        return False, f"CKPT not found: {ckpt_path}", ""
    if not pth_check.is_file():
        return False, f"PTH not found: {pth_path}", ""

    resolved_ver = version
    if not resolved_ver or resolved_ver == "auto":
        resolved_ver = detect_sovits_version(str(pth_check)) or "v2"

    effective_half = bool(is_half) and device != "cpu"

    try:
        cfg: dict = {}
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}

        cfg["custom"] = {
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "device": device,
            "is_half": effective_half,
            "t2s_weights_path": ckpt_path.replace("\\", "/"),
            "version": resolved_ver,
            "vits_weights_path": pth_path.replace("\\", "/"),
        }

        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

        mode_str = f"{device}/{'fp16' if effective_half else 'fp32'}"
        return True, f"Model config updated: {os.path.basename(pth_path)} ({resolved_ver}, {mode_str})", resolved_ver
    except Exception as e:
        return False, f"Failed to write tts_infer.yaml: {e}", resolved_ver


def resolve_gptsovits_env(env_name: str = "GPTSoVits") -> tuple[str | None, str | None]:
    """Locate the GPTSoVits conda environment python.exe without requiring conda on PATH."""
    user = os.environ.get("USERPROFILE", "")
    # Fast direct filesystem probe first (avoids slow `conda env list` subprocess)
    for root in (
        os.path.join(user, ".conda", "envs"),
        os.path.join(user, "miniconda3", "envs"),
        os.path.join(user, "anaconda3", "envs"),
        r"C:\ProgramData\miniconda3\envs",
        r"C:\ProgramData\anaconda3\envs",
    ):
        prefix = os.path.join(root, env_name)
        py = os.path.join(prefix, "python.exe")
        if os.path.isfile(py):
            return py, prefix

    conda = shutil.which("conda")
    if conda:
        try:
            out = subprocess.run(
                [conda, "env", "list"],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            for line in out.stdout.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if parts and parts[0] == env_name:
                    prefix = parts[-1]
                    py = os.path.join(prefix, "python.exe")
                    if os.path.isfile(py):
                        return py, prefix
        except Exception:
            pass

    return None, None


# ── Windows Job Object helper (auto-kills child tree even if GUI crashes) ──

class _WindowsJobObject:
    """Wraps a Win32 Job Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE."""

    def __init__(self) -> None:
        self._handle = None
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = ctypes.wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = ctypes.wintypes.BOOL
            kernel32.OpenProcess.argtypes = [
                ctypes.wintypes.DWORD,
                ctypes.wintypes.BOOL,
                ctypes.wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
            kernel32.AssignProcessToJobObject.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.wintypes.HANDLE,
            ]
            kernel32.AssignProcessToJobObject.restype = ctypes.wintypes.BOOL
            kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
            kernel32.CloseHandle.restype = ctypes.wintypes.BOOL

            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.wintypes.DWORD),
                    ("SchedulingClass", ctypes.wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            JobObjectExtendedLimitInformation = 9
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = job
            else:
                kernel32.CloseHandle(job)
        except Exception:
            self._handle = None

    def assign(self, pid: int) -> None:
        if not self._handle or os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            hproc = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if hproc:
                try:
                    kernel32.AssignProcessToJobObject(self._handle, hproc)
                finally:
                    kernel32.CloseHandle(hproc)
        except Exception:
            pass

    def close(self) -> None:
        if self._handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def parse_url_host_port(base_url: str) -> tuple[str, int]:
    """Extract (host, port) from a GPT-SoVITS base URL."""
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 9880
    return host, port


def find_listener_pid(port: int) -> int | None:
    """Return PID actively LISTENING on exact TCP port, or None."""
    try:
        out = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        port_suffix = f":{port}"
        for line in out.stdout.splitlines():
            parts = line.split()
            # TCP  127.0.0.1:9880  0.0.0.0:0  LISTENING  12345
            if (
                len(parts) >= 5
                and parts[0].upper() == "TCP"
                and parts[3].upper() in ("LISTENING", "监听")
            ):
                local_addr = parts[1]
                if local_addr.endswith(port_suffix):
                    try:
                        return int(parts[4])
                    except ValueError:
                        pass
    except Exception:
        pass
    return None


def check_gptsovits_health(base_url: str = "http://127.0.0.1:9880", session: requests.Session | None = None) -> ServerHealth:
    """Query GPT-SoVITS /health (fallback /docs ONLY on 404/405) with fast loopback timeout."""
    http = session or requests
    base = base_url.rstrip("/")
    host, _ = parse_url_host_port(base)
    timeout = (0.25, 1.5) if is_local_host(host) else (1.0, 2.0)

    try:
        r = http.get(f"{base}/health", timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            ver = data.get("version", "")
            dev = data.get("device", "")
            is_half = bool(data.get("is_half", False))
            prec = "FP16" if is_half and "cuda" in dev else "FP32"
            dev_short = "GPU" if "cuda" in dev else "CPU"
            label = f"Online · {ver} · {dev_short} {prec}".strip(" ·")
            return ServerHealth(
                running=True,
                version=ver,
                device=dev,
                is_half=is_half,
                t2s_weights=data.get("t2s_weights_path", ""),
                vits_weights=data.get("vits_weights_path", ""),
                label=label,
            )
        # Fallback for unmodified upstream servers that do not expose /health
        if r.status_code in (404, 405):
            r2 = http.get(f"{base}/docs", timeout=timeout)
            if r2.status_code == 200:
                return ServerHealth(running=True, label="Online")
    except Exception:
        pass

    return ServerHealth(running=False, label="Offline")


class GPTSoVITSManager:
    """Manages the local GPT-SoVITS FastAPI server with Job Object supervision and live logs."""

    def __init__(self, on_log: Callable[[str], None] | None = None):
        self._python_exe, self._env_prefix = resolve_gptsovits_env()
        self._on_log = on_log
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._job = _WindowsJobObject()
        self._log_ring: collections.deque[str] = collections.deque(maxlen=600)
        self._current_port: int = 9880

    @property
    def is_env_available(self) -> bool:
        return self._python_exe is not None and GPTSOVITS_API_PATH.is_file()

    def is_process_alive(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def get_recent_logs(self) -> list[str]:
        return list(self._log_ring)

    def _emit_log(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        self._log_ring.append(line)
        if self._on_log is not None:
            try:
                self._on_log(line)
            except Exception:
                pass

    def _child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if self._env_prefix:
            prepend = os.pathsep.join(
                [
                    self._env_prefix,
                    os.path.join(self._env_prefix, "Scripts"),
                    os.path.join(self._env_prefix, "Library", "bin"),
                    os.path.join(self._env_prefix, "bin"),
                ]
            )
            env["PATH"] = prepend + os.pathsep + env.get("PATH", "")
            env["CONDA_PREFIX"] = self._env_prefix
        return env

    def _reader_loop(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                if not raw_line:
                    break
                # Skip noisy tqdm progress bars (including prefixed ones like "Loading weights: 0%|...|")
                cleaned = raw_line.strip()
                if cleaned and not _TQDM_RE.search(cleaned):
                    self._emit_log(cleaned)
        except Exception:
            pass
        code = proc.poll()
        if code is not None:
            self._emit_log(f"[GPT-SoVITS exited with code {code}]")

    def start(self, base_url: str = "http://127.0.0.1:9880") -> tuple[bool, str]:
        """Start the GPT-SoVITS API server subprocess."""
        if not self._python_exe:
            return False, "GPTSoVits conda environment not found — run auto_install.bat"
        if not GPTSOVITS_API_PATH.is_file():
            return False, f"GPT-SoVITS api_v2.py not found at {GPTSOVITS_API_PATH}"

        host, port = parse_url_host_port(base_url)
        if not is_local_host(host):
            return False, f"Cannot start local server for remote URL ({host}:{port})"

        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return False, f"GPT-SoVITS is already running (PID {self._process.pid})"

        if check_gptsovits_health(base_url).running:
            return False, f"GPT-SoVITS is already serving on {host}:{port}"

        # Clear any stale listener holding the port
        stale_pid = find_listener_pid(port)
        if stale_pid:
            self._kill_pid(stale_pid)
            time.sleep(0.3)

        cmd = [
            self._python_exe,
            "-u",
            str(GPTSOVITS_API_PATH),
            "-a",
            host,
            "-p",
            str(port),
            "-c",
            "GPT_SoVITS/configs/tts_infer.yaml",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(GPTSOVITS_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self._child_env(),
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self._job.assign(proc.pid)
            with self._lock:
                self._process = proc
                self._current_port = port
            threading.Thread(target=self._reader_loop, args=(proc,), daemon=True).start()
            return True, f"GPT-SoVITS starting on {host}:{port} (PID {proc.pid})..."
        except Exception as e:
            return False, f"Failed to launch GPT-SoVITS: {e}"

    @staticmethod
    def _kill_pid(pid: int) -> None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except Exception:
            pass

    def stop(self, base_url: str | None = None) -> str:
        """Terminate the managed GPT-SoVITS process tree (or any listener on its port)."""
        host, port = parse_url_host_port(base_url) if base_url else ("127.0.0.1", self._current_port)
        with self._lock:
            proc = self._process
            self._process = None

        if proc is not None and proc.poll() is None:
            pid = proc.pid
            self._kill_pid(pid)
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            return f"GPT-SoVITS stopped (PID {pid})"

        if is_local_host(host):
            pid = find_listener_pid(port)
            if pid:
                self._kill_pid(pid)
                return f"GPT-SoVITS stopped (external PID {pid})"
        return "GPT-SoVITS not running"

    def restart(self, base_url: str = "http://127.0.0.1:9880") -> tuple[bool, str]:
        self.stop(base_url)
        time.sleep(0.4)
        return self.start(base_url)

    def cleanup(self) -> None:
        self.stop()
        self._job.close()
