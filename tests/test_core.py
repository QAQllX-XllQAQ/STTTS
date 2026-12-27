"""Comprehensive unit & integration tests for STTTS core modules."""

from __future__ import annotations

import base64
import json
import struct
import threading
import time
import unicodedata
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from sttts.audio import (
    AudioPlayer,
    StatefulResampler,
    apply_gain,
    decode_audio_bytes,
    float32_to_pcm16,
    list_devices,
    match_device_label,
    pcm_to_wav,
    resample_audio,
    resolve_device_index,
)
from sttts.config import PROJECT_ROOT, AppConfig, load_config, reset_config, save_config
from sttts.gptsovits import (
    check_gptsovits_health,
    detect_sovits_version,
    discover_models,
    guess_text_language,
    is_local_host,
    parse_url_host_port,
    sanitize_gpt_lang,
    write_tts_infer_config,
)
from sttts.hotkeys import (
    get_binding_seq,
    is_binding_active,
    resolve_vk,
    set_binding_active,
    vk_to_name,
)
from sttts.stt import STTPipeline, _is_hallucination, _transcribe_mimo, validate_stt_config
from sttts.tts import (
    TTSController,
    _parse_wav_header_sr,
    _parse_wav_stream_header,
    _synthesize_and_play_gptsovits,
    _synthesize_google,
    _synthesize_mimo,
    validate_tts_config,
)
from sttts.vad import FRAME_SAMPLES, SileroStreamingVAD, VADConfig, VADSegmenter


# ── Config Tests ─────────────────────────────────────────


def test_config_roundtrip_and_clamping(tmp_path: Path):
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        mode="continuous",
        stt_engine="whisper",
        tts_engine="gpt",
        vad_threshold=5.0,  # out of range -> should clamp
        gpt_top_k=-10,
        gpt_streaming_mode=99,
        output_gain=9.0,
        edge_voice="ja-JP-NanamiNeural",
        mimo_voice="Chloe",
    ).clamp()

    assert cfg.vad_threshold == 0.95
    assert cfg.gpt_top_k == 1
    assert cfg.gpt_streaming_mode == 3
    assert cfg.output_gain == 2.5

    # CPU runtime must force gpt_is_half=False so config & UI checkbox never diverge
    cpu_cfg = AppConfig(gpt_device="cpu", gpt_is_half=True).clamp()
    assert cpu_cfg.gpt_is_half is False

    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.mode == "continuous"
    assert loaded.edge_voice == "ja-JP-NanamiNeural"
    assert loaded.mimo_voice == "Chloe"
    assert loaded.gpt_top_k == 1


def test_legacy_config_migration(tmp_path: Path):
    legacy = {
        "STT_W": False,
        "STT_G": False,
        "STT_MIMO": True,
        "MIMO_KEY": "sk-test-secret",
        "MIMO_LANG": "ja",
        "MODE_CONT": False,
        "MODE_PTT": True,
        "PTT_REC": "numlock",
        "PTT_PLAY": "`",
        "TTS_GPT": True,
        "REF": "C:/ref/sample.wav",
        "PROMPT_TEXT": "テスト",
        "PROMPT_LANG": "ja",
        "TEXT_LANG": "ja",
        "TOP_K": "10",
        "SPEED_FACTOR": "0.85",
        "DEV_IN": "3: Microphone (Chu2 DSP)",
        "DEV_OUT": "11: VoiceMeeter Aux Input (VB-Audio",
    }
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

    cfg = load_config(p)
    assert cfg.stt_engine == "mimo"
    assert cfg.mode == "ptt"
    assert cfg.tts_engine == "gpt"
    assert cfg.mimo_api_key == "sk-test-secret"
    assert cfg.stt_language == "ja"
    assert cfg.ptt_rec_key == "numlock"
    assert cfg.ptt_play_key == "`"
    assert cfg.gpt_top_k == 10
    assert abs(cfg.gpt_speed_factor - 0.85) < 1e-6
    assert cfg.gpt_version == "auto"

    # File should have been migrated to clean v3 schema on disk
    reloaded_raw = json.loads(p.read_text(encoding="utf-8"))
    assert "stt_engine" in reloaded_raw
    assert "STT_MIMO" not in reloaded_raw


def test_corrupt_config_falls_back_to_defaults(tmp_path: Path):
    p = tmp_path / "broken.json"
    p.write_text("{not valid json", encoding="utf-8")
    cfg = load_config(p)
    assert isinstance(cfg, AppConfig)
    assert cfg.mode == "ptt"


def test_reset_config(tmp_path: Path):
    p = tmp_path / "cfg.json"
    save_config(AppConfig(mimo_api_key="secret"), p)
    cfg = reset_config(p)
    assert cfg.mimo_api_key == ""
    assert load_config(p).mimo_api_key == ""


# ── Hotkeys Tests ────────────────────────────────────────


def test_hotkey_resolution_including_oem_and_mouse():
    assert resolve_vk("numlock") == 0x90
    assert resolve_vk("capslock") == 0x14
    assert resolve_vk("`") == 0xC0
    assert resolve_vk("f8") == 0x77
    assert resolve_vk("f24") == 0x87
    assert resolve_vk("mouse4") == 0x05
    assert resolve_vk("mouse5") == 0x06
    # Verify OEM minus is NOT wrongly mapped to VK_INSERT (0x2D == ord('-'))
    assert resolve_vk("-") == 0xBD
    assert resolve_vk("insert") == 0x2D
    assert vk_to_name(0x90) == "numlock"
    assert vk_to_name(0x05) == "mouse4"

    with pytest.raises(ValueError):
        resolve_vk("")
    with pytest.raises(ValueError):
        resolve_vk("nonexistent_key_xyz")

    set_binding_active(True)
    assert is_binding_active()
    set_binding_active(False)
    assert not is_binding_active()


# ── Validation Tests ─────────────────────────────────────


def test_stt_and_tts_validation_catches_ptt_and_cloud_keys():
    # Previously PTT mode bypassed MiMo/Google key validation!
    cfg = AppConfig(mode="ptt", stt_engine="mimo", mimo_api_key="")
    ok, msg = validate_stt_config(cfg)
    assert not ok and "MiMo" in msg

    cfg = AppConfig(mode="ptt", stt_engine="google_vad", google_api_key="YOUR_API_KEY")
    ok, msg = validate_stt_config(cfg)
    assert not ok and "Google" in msg

    # Same key for record & replay must be rejected
    cfg = AppConfig(mode="ptt", stt_engine="whisper", ptt_rec_key="f8", ptt_play_key="f8")
    ok, msg = validate_stt_config(cfg)
    assert not ok and "same" in msg.lower()

    # Invalid PTT key rejected
    cfg = AppConfig(mode="ptt", stt_engine="whisper", ptt_rec_key="badkey_999")
    ok, msg = validate_stt_config(cfg)
    assert not ok

    # TTS validation
    ok, msg = validate_tts_config(AppConfig(tts_engine="mimo", mimo_api_key=""))
    assert not ok and "MiMo" in msg
    ok, msg = validate_tts_config(AppConfig(tts_engine="google", google_api_key=""))
    assert not ok and "Google" in msg
    ok, msg = validate_tts_config(AppConfig(tts_engine="gpt", gpt_ref_audio="Z:/does/not/exist.wav"))
    assert not ok


def test_whisper_hallucination_filter():
    assert _is_hallucination("")
    assert _is_hallucination("   ... 。！？ ")
    assert _is_hallucination("谢谢观看。")
    assert _is_hallucination("Thank you for watching.")
    assert not _is_hallucination("你好世界")
    assert not _is_hallucination("こんにちは")


# ── Audio Tests ──────────────────────────────────────────


def test_audio_helpers_and_resampling():
    sr = 16000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    pcm = float32_to_pcm16(sine)
    assert len(pcm) == sine.size * 2
    wav = pcm_to_wav(pcm, sample_rate=sr)
    decoded, dec_sr = decode_audio_bytes(wav)
    assert dec_sr == sr
    assert decoded.shape == sine.shape
    assert np.allclose(decoded, sine, atol=1e-3)

    # Resample 48k -> 16k
    up = resample_audio(sine, 16000, 48000)
    assert abs(up.size - sine.size * 3) <= 2

    # Gain + soft clipping safety
    loud = apply_gain(np.array([0.8, -0.8], dtype=np.float32), 2.0)
    assert np.max(np.abs(loud)) <= 1.0
    muted = apply_gain(sine, 0.0)
    assert np.all(muted == 0.0)


def test_device_enumeration_and_truncated_name_resolution():
    in_devs = list_devices("input", show_all_hostapis=False)
    out_devs = list_devices("output", show_all_hostapis=False)
    assert isinstance(in_devs, list)
    assert isinstance(out_devs, list)
    if out_devs:
        # Exact round-trip
        idx = resolve_device_index(out_devs[0], kind="output")
        assert idx is not None
        assert match_device_label(out_devs[0], out_devs, kind="output") == out_devs[0]

    # Empty / off resolves to None
    assert resolve_device_index("", kind="output") is None
    assert resolve_device_index("(Off)", kind="output") is None

    # Unplugged monitor device with fallback_first=False must return "" (not out_devs[0])
    assert match_device_label("99: Nonexistent Headphones", out_devs, kind="output", fallback_first=False) == ""


def test_stateful_resampler_click_free_across_arbitrary_chunks():
    """Verify StatefulResampler produces continuous bit-exact output with zero boundary clicks."""
    for src_sr, dst_sr in ((32000, 48000), (48000, 16000), (44100, 16000), (24000, 48000)):
        t = np.arange(src_sr, dtype=np.float32) / src_sr
        # Non-zero-crossing frequency (445 Hz) exposes naive chunk-edge clicks immediately
        sig = (0.5 * np.sin(2.0 * np.pi * 445.0 * t)).astype(np.float32)

        r_whole = StatefulResampler(src_sr, dst_sr)
        whole = np.concatenate([r_whole.process(sig), r_whole.flush()])

        r_stream = StatefulResampler(src_sr, dst_sr)
        parts = [r_stream.process(sig[i : i + 777]) for i in range(0, sig.size, 777)]
        parts.append(r_stream.flush())
        stitched = np.concatenate(parts)

        n = min(whole.size, stitched.size)
        assert n > dst_sr * 0.98
        assert float(np.max(np.abs(whole[:n] - stitched[:n]))) < 1e-5


def test_audio_player_concurrent_abort_stress():
    """Regression test for PortAudio access violation on concurrent write() + stop()."""
    player = AudioPlayer()
    audio = (0.002 * np.sin(np.linspace(0, 80, 32000))).astype(np.float32)
    errors = []

    for i in range(8):
        ev = threading.Event()

        def _writer():
            try:
                with player.open_stream(32000, output_device=None, abort_event=ev) as sess:
                    for pos in range(0, audio.size, 3200):
                        if not sess.write(audio[pos : pos + 3200]):
                            break
                        time.sleep(0.008)
            except Exception as exc:
                errors.append(exc)

        th = threading.Thread(target=_writer)
        th.start()
        time.sleep(0.02 + (i % 4) * 0.01)
        player.stop()
        th.join(timeout=3.0)
        assert not th.is_alive()
    assert errors == []


# ── Silero VAD v6 Tests ──────────────────────────────────


def test_silero_vad_segmenter_real_speech_and_silence():
    vad = SileroStreamingVAD()

    # Pure silence -> near-zero probability and no segment emitted
    seg = VADSegmenter(vad, VADConfig(threshold=0.5, silence_ms=200, min_speech_ms=150))
    silence_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    for _ in range(30):
        out, prob = seg.process_frame(silence_frame)
        assert out is None
        assert prob < 0.2

    # Real speech file (dingzhen wav) -> must detect speech and emit a clean segment!
    sample_wav = PROJECT_ROOT / "GPT-SoVITS" / "audio" / "dingzhen" / "今年二十岁我来自四川省甘孜州理塘县然日卡村。.wav"
    if sample_wav.is_file():
        audio, sr = sf.read(str(sample_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = resample_audio(audio, sr, 16000)

        assert vad.has_speech(audio, threshold=0.35, min_frames=2)
        assert not vad.has_speech(np.zeros(16000, dtype=np.float32), threshold=0.35, min_frames=1)

        # Feed speech followed by 1.0s silence -> segmenter must emit segment cleanly
        padded = np.concatenate([audio, np.zeros(16000, dtype=np.float32)])
        seg.reset()
        emitted = []
        for pos in range(0, padded.size - FRAME_SAMPLES, FRAME_SAMPLES):
            chunk = padded[pos : pos + FRAME_SAMPLES]
            s, _ = seg.process_frame(chunk)
            if s is not None:
                emitted.append(s)
        assert len(emitted) >= 1
        assert sum(x.size for x in emitted) > 16000


def test_vad_segmenter_max_duration_split():
    # Synthetic deterministic VAD function always returning 0.9
    seg = VADSegmenter(
        lambda _f: 0.9,
        VADConfig(threshold=0.5, silence_ms=400, min_speech_ms=100, max_speech_s=1.0, preroll_ms=64),
    )
    frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    emitted = []
    for _ in range(80):
        out, _ = seg.process_frame(frame)
        if out is not None:
            emitted.append(out)
    assert len(emitted) >= 2  # Must split long continuous speech cleanly


# ── GPT-SoVITS Model & Config Tests ──────────────────────


def test_gptsovits_version_detection_and_model_discovery(tmp_path: Path):
    assert parse_url_host_port("http://127.0.0.1:9880") == ("127.0.0.1", 9880)
    assert parse_url_host_port("127.0.0.1:9999") == ("127.0.0.1", 9999)
    assert guess_text_language("サキ、ムシカが壊れたらサキも") == "ja"
    assert guess_text_language("今年二十岁我来自四川省") == "zh"
    assert guess_text_language("Hello world") == "en"

    models = discover_models()
    by_name = {m.name: m for m in models}
    # Verify real local voice packs are discovered with accurate binary versions & companion refs
    if "Mutsumi-beta-0103" in by_name:
        assert by_name["Mutsumi-beta-0103"].version == "v2"
        assert len(by_name["Mutsumi-beta-0103"].ref_audios) >= 1
    if "Mortis_0104_fix_dpo" in by_name:
        assert by_name["Mortis_0104_fix_dpo"].version == "v2"
        assert len(by_name["Mortis_0104_fix_dpo"].ref_audios) >= 1
    if "dingzhen-e15" in by_name:
        assert by_name["dingzhen-e15"].version == "v1"
        assert len(by_name["dingzhen-e15"].ref_audios) >= 1

    # Test write_tts_infer_config with UTF-8 paths and CUDA defaults
    fake_ckpt = tmp_path / "中文模型.ckpt"
    fake_pth = tmp_path / "中文模型.pth"
    fake_ckpt.write_bytes(b"fake")
    fake_pth.write_bytes(b"01" + b"\x00" * 100)  # '01' header == v2
    assert detect_sovits_version(str(fake_pth)) == "v2"

    yaml_out = tmp_path / "tts_infer.yaml"
    ok, msg, ver = write_tts_infer_config(
        str(fake_ckpt), str(fake_pth), version="auto", device="cuda", is_half=True, config_path=yaml_out
    )
    assert ok and ver == "v2"
    txt = yaml_out.read_text(encoding="utf-8")
    assert "中文模型.ckpt" in txt
    assert "device: cuda" in txt
    assert "is_half: true" in txt


# ── TTS Streaming & Odd-Byte Boundary Tests ──────────────


def test_gptsovits_streaming_handles_odd_chunk_boundaries(tmp_path: Path):
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(pcm_to_wav(b"\x00\x00" * 1600, sample_rate=16000))

    # Build a synthetic 32kHz WAV stream split into odd-sized HTTP chunks (e.g. 13, 37, 51 bytes!)
    samples_in = (np.sin(np.linspace(0, 20, 3200)) * 0.5).astype(np.float32)
    full_wav = pcm_to_wav(float32_to_pcm16(samples_in), sample_rate=32000)

    assert _parse_wav_header_sr(full_wav[:44]) == 32000

    odd_chunks = []
    pos = 0
    sizes = [11, 20, 17, 53, 101, 255]
    si = 0
    while pos < len(full_wav):
        sz = sizes[si % len(sizes)]
        odd_chunks.append(full_wav[pos : pos + sz])
        pos += sz
        si += 1

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.iter_content.return_value = iter(odd_chunks)
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    written = []
    mock_sess = MagicMock()
    mock_sess.write.side_effect = lambda arr: (written.append(arr.copy()), True)[1]
    mock_player = MagicMock(spec=AudioPlayer)
    mock_player.open_stream.return_value = mock_sess

    mock_http = MagicMock()
    mock_http.post.return_value = mock_resp

    cfg = AppConfig(gpt_ref_audio=str(ref_wav), gpt_streaming_mode=2)
    with patch("sttts.tts._get_http_session", return_value=mock_http):
        audio, sr, first_ms, total_ms = _synthesize_and_play_gptsovits(
            "hello", cfg, mock_player, None, None, threading.Event()
        )

    assert sr == 32000
    assert audio.size == samples_in.size
    assert np.allclose(audio, samples_in, atol=1e-3)
    assert first_ms >= 0 and total_ms >= first_ms
    mock_sess.finish_and_wait.assert_called_once()
    mock_sess.close.assert_called_once()


def test_wav_stream_header_handles_extended_metadata_chunks():
    """WAV headers with LIST/INFO chunks before 'data' must be parsed cleanly."""
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 24000, 48000, 2, 16)
    list_payload = b"INFOINAM\x04\x00\x00\x00test"
    list_chunk = struct.pack("<4sI", b"LIST", len(list_payload)) + list_payload
    data_hdr = struct.pack("<4sI", b"data", 100)
    riff_hdr = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(list_chunk) + len(data_hdr) + 100, b"WAVE")
    full_hdr = riff_hdr + fmt_chunk + list_chunk + data_hdr
    sr, offset = _parse_wav_stream_header(full_hdr)
    assert sr == 24000
    assert offset == len(full_hdr)


def test_gptsovits_v1_lang_sanitization_and_fast_health_check():
    assert sanitize_gpt_lang("ko", "v1") == "auto"
    assert sanitize_gpt_lang("yue", "v1") == "zh"
    assert sanitize_gpt_lang("ja", "v1") == "ja"
    assert sanitize_gpt_lang("ko", "v2") == "ko"
    assert is_local_host("127.0.0.1") and is_local_host("localhost")
    assert not is_local_host("192.168.1.50")

    # Offline health check must NOT double-timeout via /docs fallback (must finish well under 1.0s)
    t0 = time.perf_counter()
    h = check_gptsovits_health("http://127.0.0.1:19881")
    elapsed = time.perf_counter() - t0
    assert not h.running
    assert elapsed < 1.0

    # /docs fallback must only happen on HTTP 404/405
    mock_sess = MagicMock()
    r404 = MagicMock(status_code=404)
    r200 = MagicMock(status_code=200)
    mock_sess.get.side_effect = [r404, r200]
    h2 = check_gptsovits_health("http://127.0.0.1:9880", session=mock_sess)
    assert h2.running and h2.label == "Online"


def test_tts_google_returns_decoded_audio():
    wav_bytes = pcm_to_wav(float32_to_pcm16(np.zeros(1600, dtype=np.float32)), sample_rate=24000)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"audioContent": base64.b64encode(wav_bytes).decode()}
    mock_http = MagicMock()
    mock_http.post.return_value = mock_resp

    with patch("sttts.tts._get_http_session", return_value=mock_http):
        samples, sr = _synthesize_google("こんにちは", "Auto (default)", "fake-key")
    assert sr == 24000
    assert samples.size == 1600
    sent_body = mock_http.post.call_args.kwargs["json"]
    assert sent_body["voice"]["languageCode"] == "ja-JP"


def test_tts_controller_history_cancel_and_shutdown(tmp_path: Path):
    records = []
    logs = []
    ctrl = TTSController(
        on_utterance=records.append,
        on_status=lambda s, m: None,
        on_log=logs.append,
    )
    try:
        # Empty replay should cleanly log and return False
        assert not ctrl.replay_latest(AppConfig())
        assert any("No cached audio" in m for m in logs)

        # Cancelled TTS utterance must NOT be saved as a partial clip in history
        started = threading.Event()

        def _slow_edge(text, voice, cancel_ev):
            started.set()
            cancel_ev.wait(timeout=2.0)
            return np.zeros(1600, dtype=np.float32), 24000

        with patch("sttts.tts._synthesize_edge", side_effect=_slow_edge):
            ctrl.speak("将被打断的句子", AppConfig(tts_engine="edge"))
            assert started.wait(timeout=2.0)
            ctrl.stop_playback()
            time.sleep(0.15)
        assert len(records) == 0
        assert len(ctrl.get_history()) == 0
    finally:
        ctrl.shutdown()


def test_stt_pipeline_capture_crash_leaves_no_zombie_worker():
    """Regression test: capture loop crash must stop worker thread and clear is_running."""
    statuses = []
    pipe = STTPipeline(
        on_text=lambda t, ms: None,
        on_status=lambda st, m: statuses.append((st, m, pipe.is_running)),
        on_level=lambda r, p: None,
        on_log=lambda s: None,
        on_replay=lambda: None,
    )
    cfg = AppConfig(mode="ptt", stt_engine="mimo", mimo_api_key="sk-test")
    with patch("sttts.stt.AudioCapture.start"), patch("sttts.stt.AudioCapture.stop"), patch.object(
        STTPipeline, "_run_ptt_capture", side_effect=RuntimeError("Mic unplugged")
    ):
        ok, _ = pipe.start(cfg)
        assert ok
        time.sleep(0.3)

    assert not pipe.is_running
    assert any(st == "error" and running is False for st, _, running in statuses)
    workers = [t for t in threading.enumerate() if t.name == "STT-Worker" and t.is_alive()]
    assert workers == []


def test_ptt_hot_rebind_no_false_trigger_for_rec_and_play():
    """Regression: finishing PTT rebind while still holding the new key must not trigger rec/replay."""
    statuses: list[tuple[str, str]] = []
    replays: list[int] = []
    pipe = STTPipeline(
        on_text=lambda t, ms: None,
        on_status=lambda st, m: statuses.append((st, m)),
        on_level=lambda r, p: None,
        on_log=lambda s: None,
        on_replay=lambda: replays.append(1),
    )
    cfg = AppConfig(mode="ptt", stt_engine="mimo", mimo_api_key="sk-test", ptt_rec_key="numlock", ptt_play_key="`")
    pipe._cfg = cfg

    vk_f8 = resolve_vk("f8")
    vk_f9 = resolve_vk("f9")
    vk_f10 = resolve_vk("f10")
    vk_f11 = resolve_vk("f11")
    loud_frame = np.full(FRAME_SAMPLES, 0.2, dtype=np.float32)

    state = {"tick": 0, "binding": False, "held": set()}

    class _FakeCapture:
        def read_frame(self, timeout: float = 0.015):
            t = state["tick"]
            state["tick"] += 1
            if t == 0:
                state["binding"] = False
                state["held"] = set()
            elif t == 1:
                # User starts rebinding rec key
                state["binding"] = True
                state["held"] = set()
            elif t == 2:
                # Rebind finishes to f8 while user's finger is still holding f8
                state["binding"] = False
                cfg.ptt_rec_key = "f8"
                pipe.update_config(cfg)
                state["held"] = {vk_f8}
            elif t == 3:
                # Still holding f8 -> must NOT trigger recording
                state["held"] = {vk_f8}
            elif t == 4:
                # User releases f8 -> PTT is now armed
                state["held"] = set()
            elif 5 <= t <= 9:
                # User intentionally presses f8 -> should record
                state["held"] = {vk_f8}
            elif t == 10:
                # Release f8 -> submits clip
                state["held"] = set()
            elif t == 11:
                # User starts rebinding play key
                state["binding"] = True
                state["held"] = set()
            elif t == 12:
                # Rebind finishes to f9 while finger still holds f9
                state["binding"] = False
                cfg.ptt_play_key = "f9"
                pipe.update_config(cfg)
                state["held"] = {vk_f9}
            elif t == 13:
                # Still holding f9 -> must NOT trigger replay
                state["held"] = {vk_f9}
            elif t == 14:
                # Release f9
                state["held"] = set()
            elif t == 15:
                # Intentionally press f9 -> triggers replay once
                state["held"] = {vk_f9}
            elif t == 16:
                # Fast rebind without observed binding_active tick (key changes while held)
                cfg.ptt_rec_key = "f10"
                cfg.ptt_play_key = "f11"
                pipe.update_config(cfg)
                state["held"] = {vk_f10, vk_f11}
            elif t == 17:
                state["held"] = {vk_f10, vk_f11}
            else:
                pipe._stop_event.set()
            return loud_frame

    with patch("sttts.stt.is_binding_active", side_effect=lambda: state["binding"]), patch(
        "sttts.stt.is_vk_held", side_effect=lambda vk: vk in state["held"]
    ):
        pipe._run_ptt_capture(_FakeCapture(), vad=None)

    rec_events = [m for st, m in statuses if st == "recording"]
    assert len(rec_events) == 1
    assert "f8" in rec_events[0]
    assert len(replays) == 1
    assert pipe._segment_queue.qsize() == 1


def test_ptt_binding_during_recording_aborts_cleanly():
    """Regression: starting key capture mid-recording must abort cleanly without submitting audio."""
    statuses: list[tuple[str, str]] = []
    pipe = STTPipeline(
        on_text=lambda t, ms: None,
        on_status=lambda st, m: statuses.append((st, m)),
        on_level=lambda r, p: None,
        on_log=lambda s: None,
        on_replay=lambda: None,
    )
    cfg = AppConfig(mode="ptt", stt_engine="mimo", mimo_api_key="sk-test", ptt_rec_key="numlock", ptt_play_key="`")
    pipe._cfg = cfg
    vk_num = resolve_vk("numlock")
    loud_frame = np.full(FRAME_SAMPLES, 0.2, dtype=np.float32)

    state = {"tick": 0, "binding": False, "held": set()}
    saw_recording_flag = False
    flag_after_binding = None

    class _FakeCapture:
        def read_frame(self, timeout: float = 0.015):
            nonlocal saw_recording_flag, flag_after_binding
            t = state["tick"]
            state["tick"] += 1
            if 0 <= t <= 3:
                state["binding"] = False
                state["held"] = {vk_num}
            elif t == 4:
                saw_recording_flag = pipe._is_actively_recording
                # Key capture activates while user is mid-recording
                state["binding"] = True
                state["held"] = {vk_num}
            elif t == 5:
                flag_after_binding = (pipe._is_actively_recording, pipe._last_prob)
                # Binding cancelled while numlock is still held -> must NOT restart recording
                state["binding"] = False
                state["held"] = {vk_num}
            elif t == 6:
                state["held"] = {vk_num}
            else:
                pipe._stop_event.set()
            return loud_frame

    with patch("sttts.stt.is_binding_active", side_effect=lambda: state["binding"]), patch(
        "sttts.stt.is_vk_held", side_effect=lambda vk: vk in state["held"]
    ):
        pipe._run_ptt_capture(_FakeCapture(), vad=None)

    assert saw_recording_flag is True
    assert flag_after_binding == (False, 0.0)
    assert pipe._segment_queue.empty()
    assert sum(1 for st, _ in statuses if st == "recording") == 1
    assert any(st == "listening" for st, _ in statuses)


def test_mimo_asr_http_400_retries_with_auto():
    """MiMo ASR should retry once with language='auto' on HTTP 400 when a specific language was sent."""
    audio = np.zeros(1600, dtype=np.float32)
    stop_ev = threading.Event()
    logs: list[str] = []

    resp_400 = MagicMock(status_code=400, text="language ja not supported")
    resp_400.__enter__.return_value = resp_400
    resp_400.__exit__.return_value = False

    resp_200 = MagicMock(status_code=200)
    resp_200.iter_lines.return_value = iter(
        [
            b'data: {"choices":[{"delta":{"content":"\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf"}}]}',
            b"data: [DONE]",
        ]
    )
    resp_200.__enter__.return_value = resp_200
    resp_200.__exit__.return_value = False

    mock_http = MagicMock()
    mock_http.post.side_effect = [resp_400, resp_200]

    cfg = AppConfig(stt_engine="mimo", stt_language="ja", mimo_api_key="sk-test")
    with patch("sttts.stt._get_http_session", return_value=mock_http):
        result = _transcribe_mimo(audio, cfg, stop_ev, logs.append)

    assert result == "こんにちは"
    assert mock_http.post.call_count == 2
    assert mock_http.post.call_args_list[0].kwargs["json"]["asr_options"]["language"] == "ja"
    assert mock_http.post.call_args_list[1].kwargs["json"]["asr_options"]["language"] == "auto"
    assert any("retrying with 'auto'" in m for m in logs)

    # When already 'auto', HTTP 400 must NOT retry
    mock_http_auto = MagicMock()
    mock_http_auto.post.return_value = resp_400
    cfg_auto = AppConfig(stt_engine="mimo", stt_language="auto", mimo_api_key="sk-test")
    with patch("sttts.stt._get_http_session", return_value=mock_http_auto):
        assert _transcribe_mimo(audio, cfg_auto, stop_ev, logs.append) == ""
    assert mock_http_auto.post.call_count == 1


def test_ptt_sub_poll_binding_pulse_and_initial_held_key_guarded():
    """Sub-15ms binding transitions (missed by level polling) and startup-held rec key must not false-trigger."""
    statuses: list[tuple[str, str]] = []
    replays: list[int] = []
    pipe = STTPipeline(
        on_text=lambda t, ms: None,
        on_status=lambda st, m: statuses.append((st, m)),
        on_level=lambda r, p: None,
        on_log=lambda s: None,
        on_replay=lambda: replays.append(1),
    )
    cfg = AppConfig(
        mode="ptt", stt_engine="mimo", mimo_api_key="sk-test", ptt_rec_key="numlock", ptt_play_key="f8"
    )
    pipe._cfg = cfg
    vk_num = resolve_vk("numlock")
    vk_f8 = resolve_vk("f8")
    loud = np.full(FRAME_SAMPLES, 0.2, dtype=np.float32)

    # Hold rec_vk before startup -> must wait for release before arming
    state = {"tick": 0, "held": {vk_num}}
    seq_before = get_binding_seq()

    class _FakeCapture:
        def read_frame(self, timeout: float = 0.015):
            t = state["tick"]
            state["tick"] += 1
            if t == 0:
                # Still held from before start -> must NOT record
                state["held"] = {vk_num}
            elif t == 1:
                # Release rec_vk -> now armed
                state["held"] = set()
            elif t in (2, 3):
                # Intentionally press rec_vk -> starts recording
                state["held"] = {vk_num}
            elif t == 4:
                # Sub-15ms key capture pulse while recording & holding both rec_vk and play_vk
                # (e.g. fast Escape/conflict completed between two read_frame ticks)
                set_binding_active(True)
                set_binding_active(False)
                state["held"] = {vk_num, vk_f8}
            elif t == 5:
                state["held"] = {vk_num, vk_f8}
            else:
                pipe._stop_event.set()
            return loud

    with patch("sttts.stt.is_vk_held", side_effect=lambda vk: vk in state["held"]):
        pipe._run_ptt_capture(_FakeCapture(), vad=None)

    assert get_binding_seq() >= seq_before + 2
    assert replays == []
    assert pipe._segment_queue.empty()
    assert sum(1 for st, _ in statuses if st == "recording") == 1
    assert statuses[-1][0] == "listening"


def test_vad_short_non_speech_restores_listening_status():
    """Continuous VAD must return to 'listening' if short noise triggers onset but fails min_speech_ms."""
    statuses: list[tuple[str, str]] = []
    pipe = STTPipeline(
        on_text=lambda t, ms: None,
        on_status=lambda st, m: statuses.append((st, m)),
        on_level=lambda r, p: None,
        on_log=lambda s: None,
        on_replay=lambda: None,
    )
    pipe._cfg = AppConfig(
        mode="continuous",
        stt_engine="whisper",
        vad_threshold=0.5,
        vad_silence_ms=150,
        vad_min_speech_ms=400,
    )
    probs = [0.9, 0.9, 0.9] + [0.0] * 12
    idx = [0]

    class _FakeCapture:
        def read_frame(self, timeout: float = 0.05):
            if idx[0] >= len(probs):
                pipe._stop_event.set()
                return None
            idx[0] += 1
            return np.zeros(FRAME_SAMPLES, dtype=np.float32)

    class _FakeVAD:
        def __init__(self, vals):
            self._it = iter(vals)

        def reset(self):
            pass

        def __call__(self, _frame):
            return next(self._it, 0.0)

    pipe._run_vad_capture(_FakeCapture(), vad=_FakeVAD(probs))
    assert pipe._segment_queue.empty()
    assert [st for st, _ in statuses] == ["recording", "listening"]


def test_mimo_asr_and_tts_malformed_json_and_sse_resilience():
    """MiMo ASR/TTS must tolerate null/empty choices, missing delta, and 'data:' without space."""
    audio = np.zeros(1600, dtype=np.float32)
    resp = MagicMock(status_code=200)
    resp.iter_lines.return_value = iter(
        [
            b'data: {"choices":null}',
            b'data: {"choices":[]}',
            b'data: {"choices":[{"delta":null}]}',
            b'data:{"choices":[{"delta":{"content":"hello"}}]}',
            b"data:[DONE]",
        ]
    )
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    mock_http = MagicMock()
    mock_http.post.return_value = resp

    cfg = AppConfig(stt_engine="mimo", stt_language=" JA ", mimo_api_key="sk-test")
    with patch("sttts.stt._get_http_session", return_value=mock_http):
        assert _transcribe_mimo(audio, cfg, threading.Event(), lambda _s: None) == "hello"
    assert mock_http.post.call_args.kwargs["json"]["asr_options"]["language"] == "ja"

    # MiMo TTS malformed JSON should raise clean RuntimeError instead of IndexError/AttributeError
    for payload in ({"choices": []}, {"choices": [{"message": {"audio": None}}]}):
        tts_resp = MagicMock(status_code=200)
        tts_resp.json.return_value = payload
        mock_tts_http = MagicMock()
        mock_tts_http.post.return_value = tts_resp
        with patch("sttts.tts._get_http_session", return_value=mock_tts_http):
            with pytest.raises(RuntimeError, match="no audio data"):
                _synthesize_mimo("hi", "mimo_default", "sk-test")


def test_korean_language_detection_and_google_tts_mapping():
    """Korean Hangul (NFC, NFD Jamo, compat Jamo, Hanja mix) -> 'ko' -> 'ko-KR' for Google TTS."""
    assert guess_text_language("안녕하세요 반갑습니다") == "ko"
    assert guess_text_language(unicodedata.normalize("NFD", "안녕하세요")) == "ko"
    assert guess_text_language("ㅋㅋㅋ") == "ko"
    assert guess_text_language("한국어 漢字") == "ko"
    assert guess_text_language("サキ、ムシカが壊れたら") == "ja"
    assert guess_text_language("ﾃｽﾄ") == "ja"
    assert guess_text_language("你好世界") == "zh"
    assert guess_text_language("Hello world") == "en"

    wav_bytes = pcm_to_wav(float32_to_pcm16(np.zeros(1600, dtype=np.float32)), sample_rate=24000)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"audioContent": base64.b64encode(wav_bytes).decode()}
    mock_http = MagicMock()
    mock_http.post.return_value = mock_resp

    with patch("sttts.tts._get_http_session", return_value=mock_http):
        samples, sr = _synthesize_google("안녕하세요", "Auto (default)", "fake-key")
    assert sr == 24000
    assert samples.size == 1600
    assert mock_http.post.call_args.kwargs["json"]["voice"]["languageCode"] == "ko-KR"
