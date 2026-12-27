"""PySide6 UI smoke & interaction tests (runs headlessly via Qt offscreen platform)."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QFrame

from sttts.gptsovits import ServerHealth
from sttts.hotkeys import is_binding_active
from sttts.tts import UtteranceRecord
from sttts.ui.main_window import MainWindow
from sttts.ui.widgets import AudioMeterWidget, KeyCaptureButton, StatusPill


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_custom_widgets_render_and_update(qapp):
    pill = StatusPill("Idle", "idle")
    pill.set_state("recording", "Recording...")
    assert pill.text() == "Recording..."

    meter = AudioMeterWidget()
    meter.resize(200, 26)
    meter.set_threshold(0.6)
    meter.update_levels(0.25, 0.85)
    meter.repaint()

    kb = KeyCaptureButton("numlock")
    assert kb.key_name() == "numlock"
    kb.set_key_name("mouse4")
    assert kb.key_name() == "mouse4"
    assert "MOUSE4" in kb.text()


def test_key_capture_button_space_enter_exclusivity_and_hide_cleanup(qapp):
    b1 = KeyCaptureButton("numlock")
    b2 = KeyCaptureButton("`")
    b1.show()
    b2.show()
    qapp.processEvents()

    # Binding Space & Enter must succeed, and binding lock must stay active during keyChanged emission
    binding_active_during_signal: list[bool] = []
    b1.keyChanged.connect(lambda _k: binding_active_during_signal.append(is_binding_active()))
    b1.click()
    qapp.processEvents()
    assert b1._capturing and is_binding_active()
    QTest.keyClick(b1, Qt.Key.Key_Space)
    qapp.processEvents()
    assert not b1._capturing and not is_binding_active()
    assert b1.key_name() == "space"
    assert binding_active_during_signal == [True]

    b1.click()
    qapp.processEvents()
    QTest.keyClick(b1, Qt.Key.Key_Return)
    qapp.processEvents()
    assert b1.key_name() == "enter"

    # Clicking b2 while b1 is capturing must cleanly cancel b1
    b1.click()
    qapp.processEvents()
    b2.click()
    qapp.processEvents()
    assert not b1._capturing and b2._capturing and is_binding_active()

    # Hiding capturing widget (e.g. tab switch) must cancel capture and release binding lock
    b2.hide()
    qapp.processEvents()
    assert not b2._capturing and not is_binding_active()

    b1.close()
    b2.close()


def test_main_window_lifecycle_and_interactions(qapp, tmp_path, monkeypatch):
    # Isolate config.json to a temp path so tests never touch user's real config.json
    import sttts.config as cfg_mod
    import sttts.ui.main_window as mw_mod

    tmp_cfg = tmp_path / "test_config.json"
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", tmp_cfg)
    monkeypatch.setattr(mw_mod, "load_config", lambda: cfg_mod.load_config(tmp_cfg))
    monkeypatch.setattr(mw_mod, "save_config", lambda c: cfg_mod.save_config(c, tmp_cfg))

    win = MainWindow()
    try:
        qapp.processEvents()

        # Toggle mode PTT <-> Continuous
        win._cmb_mode.setCurrentIndex(1)
        qapp.processEvents()
        assert win._cfg.mode == "continuous"
        assert win._pnl_vad.isVisibleTo(win)
        assert not win._pnl_ptt.isVisibleTo(win)

        win._cmb_mode.setCurrentIndex(0)
        qapp.processEvents()
        assert win._cfg.mode == "ptt"

        # Toggle TTS engines and verify voice memory persists per engine
        idx_edge = win._cmb_tts_engine.findData("edge")
        win._cmb_tts_engine.setCurrentIndex(idx_edge)
        qapp.processEvents()
        win._cmb_voice.setCurrentText("ja-JP-NanamiNeural")
        qapp.processEvents()
        assert win._cfg.edge_voice == "ja-JP-NanamiNeural"

        idx_mimo = win._cmb_tts_engine.findData("mimo")
        win._cmb_tts_engine.setCurrentIndex(idx_mimo)
        qapp.processEvents()
        assert win._cmb_voice.currentText() == "mimo_default"

        win._cmb_tts_engine.setCurrentIndex(idx_edge)
        qapp.processEvents()
        assert win._cmb_voice.currentText() == "ja-JP-NanamiNeural"

        # Simulate utterance arrival -> history widget populated & telemetry updated
        rec = UtteranceRecord(
            id=1,
            timestamp="12:00:00",
            text="テスト音声",
            engine="gpt",
            samples=np.zeros(3200, dtype=np.float32),
            sample_rate=32000,
            stt_ms=280.0,
            first_chunk_ms=350.0,
            total_ms=600.0,
        )
        win._on_tts_utterance(rec)
        qapp.processEvents()
        assert win._lst_history.count() == 1
        assert "280ms" in win._lbl_telemetry.text()
        assert "350ms" in win._lbl_telemetry.text()

        # Verify audio meter update via signal
        win._sig.audio_level.emit(0.15, 0.72)
        qapp.processEvents()

        # Regression: TopBar must fit cleanly within minimum window width (1020px) even with long labels
        win.resize(1020, 660)
        win._pill_server.set_state("online", "GPT-SoVITS: Online · v2ProPlus · GPU FP16")
        win._lbl_telemetry.setText("STT 350ms · 1st 709ms · E2E 1059ms")
        win._pill_pipeline.set_state("listening", "Listening (Silero VAD · google_cloud)")
        qapp.processEvents()
        top = win.findChild(QFrame, "TopBar")
        assert top is not None
        assert top.minimumSizeHint().width() <= 1020

        # Regression: Whisper load failure must reset Start/Stop button back to Start (no stuck Stop)
        with patch("sttts.stt.WHISPER_CACHE.get", side_effect=RuntimeError("Simulated OOM")):
            win._cfg.stt_engine = "whisper"
            win._cfg.mode = "ptt"
            win._start_pipeline()
            for _ in range(40):
                qapp.processEvents()
                if not win._stt.is_running and "Start" in win._btn_start_stop.text():
                    break
                time.sleep(0.02)
        assert not win._stt.is_running
        assert "Start" in win._btn_start_stop.text()
    finally:
        win._force_quit = True
        win.close()
        qapp.processEvents()


def _make_isolated_window(tmp_path, monkeypatch):
    import sttts.config as cfg_mod
    import sttts.ui.main_window as mw_mod

    tmp_cfg = tmp_path / "test_config.json"
    monkeypatch.setattr(cfg_mod, "CONFIG_PATH", tmp_cfg)
    monkeypatch.setattr(mw_mod, "load_config", lambda: cfg_mod.load_config(tmp_cfg))
    monkeypatch.setattr(mw_mod, "save_config", lambda c: cfg_mod.save_config(c, tmp_cfg))
    return MainWindow()


def test_duplicate_ptt_key_rejected_and_reverted(qapp, tmp_path, monkeypatch):
    """Binding Record and Replay to the same VK must be rejected, reverted, and logged."""
    win = _make_isolated_window(tmp_path, monkeypatch)
    try:
        qapp.processEvents()
        assert win._cfg.ptt_rec_key == "numlock"
        assert win._cfg.ptt_play_key == "`"

        # Attempt to bind Record key to current Replay key ('`')
        win._btn_ptt_rec._key_name = "`"
        win._btn_ptt_rec.keyChanged.emit("`")
        qapp.processEvents()
        assert win._cfg.ptt_rec_key == "numlock"
        assert win._btn_ptt_rec.key_name() == "numlock"
        assert "NUMLOCK" in win._btn_ptt_rec.text()
        assert "conflict" in win._txt_app_log.toPlainText().lower()

        # Bind Record key to a distinct key ('enter') -> allowed
        win._btn_ptt_rec._key_name = "enter"
        win._btn_ptt_rec.keyChanged.emit("enter")
        qapp.processEvents()
        assert win._cfg.ptt_rec_key == "enter"

        # Attempt to bind Replay key to an alias with identical VK ('return' == 'enter') -> rejected
        win._btn_ptt_play._key_name = "return"
        win._btn_ptt_play.keyChanged.emit("return")
        qapp.processEvents()
        assert win._cfg.ptt_play_key == "`"
        assert win._btn_ptt_play.key_name() == "`"
    finally:
        win._force_quit = True
        win.close()
        qapp.processEvents()


def test_status_pill_no_flicker_between_listening_and_speaking(qapp, tmp_path, monkeypatch):
    """STT 'listening' must not overwrite active TTS 'speaking', while recording/error/idle do."""
    win = _make_isolated_window(tmp_path, monkeypatch)
    try:
        qapp.processEvents()

        win._on_stt_status("listening", "PTT Ready [numlock]")
        assert "PTT Ready [numlock]" in win._pill_pipeline.text()

        # TTS starts speaking
        win._on_tts_status("speaking", "Synthesizing (gpt)...")
        assert win._tts_speaking is True
        assert "Synthesizing (gpt)..." in win._pill_pipeline.text()

        # STT immediately emits 'listening' -> must NOT clobber 'speaking' pill, only update stored state
        win._on_stt_status("listening", "PTT Ready [f8]")
        assert "Synthesizing (gpt)..." in win._pill_pipeline.text()
        assert win._last_stt_status == ("listening", "PTT Ready [f8]")

        # Recording during TTS takes immediate priority
        win._on_stt_status("recording", "Recording [f8]...")
        assert "Recording [f8]..." in win._pill_pipeline.text()

        # Ignored short clip emits 'listening' while TTS still speaking -> returns to 'speaking'
        win._on_stt_status("listening", "PTT Ready [f8]")
        assert "Synthesizing (gpt)..." in win._pill_pipeline.text()

        # TTS finishes -> restores latest stored STT 'listening' status
        win._on_tts_status("done", "")
        assert win._tts_speaking is False
        assert "PTT Ready [f8]" in win._pill_pipeline.text()

        # Error and idle also take immediate priority over speaking
        win._on_tts_status("speaking", "Speaking...")
        win._on_stt_status("error", "Mic error")
        assert "Mic error" in win._pill_pipeline.text()
        # Subsequent TTS speaking must not clobber active error or recording states
        win._on_tts_status("speaking", "Background TTS...")
        assert "Mic error" in win._pill_pipeline.text()

        win._on_stt_status("recording", "Recording [f8]...")
        win._on_tts_status("speaking", "Queued TTS...")
        assert "Recording [f8]..." in win._pill_pipeline.text()
        # Releasing short clip ('listening') while queued TTS is active transitions smoothly to 'speaking'
        win._on_stt_status("listening", "PTT Ready [f8]")
        assert "Queued TTS..." in win._pill_pipeline.text()
        win._on_tts_status("done", "")
        assert "PTT Ready [f8]" in win._pill_pipeline.text()

        # Idle Quick Speak warning flash restores 'speaking' while TTS is still active
        win._on_stt_status("idle", "Stopped")
        assert "Stopped" in win._pill_pipeline.text()
        win._on_tts_status("speaking", "Quick Speak...")
        assert "Quick Speak..." in win._pill_pipeline.text()
        win._flash_pipeline_warning("Key [F8] already used", duration_ms=10000)
        assert "Key [F8] already used" in win._pill_pipeline.text()
        win._restore_pipeline_pill(win._pill_seq)
        assert "Quick Speak..." in win._pill_pipeline.text()
        win._on_tts_status("done", "")
        assert "Stopped" in win._pill_pipeline.text()
    finally:
        win._force_quit = True
        win.close()
        qapp.processEvents()


def test_gptsovits_midboot_switch_hw_toggle_and_browse_prewarm(qapp, tmp_path, monkeypatch):
    """Verify mid-boot weight switch restarts process, HW toggle syncs FP16 checkbox, and browse prewarms."""
    win = _make_isolated_window(tmp_path, monkeypatch)
    try:
        qapp.processEvents()

        # 1. Mid-boot model switch must restart booting process and clear _prewarmed_ref on main thread
        win._last_health = ServerHealth(running=False)
        win._prewarmed_ref = "old.wav"
        with patch.object(win._gpt_mgr, "is_process_alive", return_value=True), patch.object(
            win._gpt_mgr, "restart", return_value=(True, "Restarted with new model")
        ) as mock_restart, patch(
            "sttts.ui.main_window.write_tts_infer_config",
            return_value=(True, "Config written", "v2"),
        ):
            win._apply_gptsovits_weights_async("new.ckpt", "new.pth", "v2")
            for _ in range(50):
                qapp.processEvents()
                if not win._busy_server_op:
                    break
                time.sleep(0.02)
            assert not win._busy_server_op
            mock_restart.assert_called_once()
            assert win._prewarmed_ref == ""

        # 1b. Online runtime-change switch (v1 -> v2) must also restart and clear _prewarmed_ref on main thread
        win._last_health = ServerHealth(running=True, version="v1", device="cuda", is_half=True)
        win._prewarmed_ref = "old_v1.wav"
        with patch.object(win._gpt_mgr, "is_process_alive", return_value=True), patch.object(
            win._gpt_mgr, "restart", return_value=(True, "Restarted v2")
        ) as mock_restart2, patch(
            "sttts.ui.main_window.write_tts_infer_config",
            return_value=(True, "Config written", "v2"),
        ):
            win._apply_gptsovits_weights_async("v2.ckpt", "v2.pth", "v2")
            for _ in range(50):
                qapp.processEvents()
                if not win._busy_server_op:
                    break
                time.sleep(0.02)
            assert not win._busy_server_op
            mock_restart2.assert_called_once()
            assert win._prewarmed_ref == ""
            assert not win._last_health.running

        # 2. Switching CUDA -> CPU while online must uncheck & disable FP16 checkbox and log Restart hint
        win._last_health = ServerHealth(running=True, version="v2", device="cuda", is_half=True)
        idx_cpu = win._cmb_gpt_dev.findData("cpu")
        win._cmb_gpt_dev.setCurrentIndex(idx_cpu)
        qapp.processEvents()
        assert win._cfg.gpt_device == "cpu"
        assert win._cfg.gpt_is_half is False
        assert not win._chk_gpt_half.isEnabled()
        assert not win._chk_gpt_half.isChecked()
        assert "click Restart to apply" in win._txt_app_log.toPlainText()

        # 3. Browsing a reference audio while server is online must trigger prewarm
        wav = tmp_path / "안녕하세요.wav"
        wav.write_bytes(b"RIFF")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(wav), "")), patch.object(
            win, "_prewarm_ref_async"
        ) as mock_prewarm:
            win._edt_prompt.clear()
            win._browse_ref_audio()
            qapp.processEvents()
        mock_prewarm.assert_called_once_with(str(wav))
        assert win._cmb_prompt_lang.currentText() == "ko"

        # 4. Stale background health polls during _busy_server_op must be ignored (no pill clobber or bogus prewarm)
        win._busy_server_op = True
        win._last_health = ServerHealth(running=False)
        win._prewarmed_ref = ""
        win._cfg.gpt_ref_audio = str(wav)
        win._pill_server.set_state("loading", "GPT-SoVITS: Restarting...")
        with patch.object(win, "_prewarm_ref_async") as mock_bogus_pw:
            win._on_srv_health(ServerHealth(running=True, version="v1", label="Online · v1"))
        assert "Restarting" in win._pill_server.text()
        assert not win._last_health.running
        mock_bogus_pw.assert_not_called()
        win._busy_server_op = False

        # 5. Hot-swap succeeding without prewarm must clear stale _prewarmed_ref on main thread
        win._last_health = ServerHealth(running=True, version="v2", device="cuda", is_half=True)
        win._cfg.gpt_device = "cuda"
        win._cfg.gpt_is_half = True
        win._prewarmed_ref = "stale_old_model.wav"
        win._cfg.gpt_ref_audio = ""
        with patch(
            "sttts.ui.main_window.write_tts_infer_config",
            return_value=(True, "Config written", "v2"),
        ), patch(
            "sttts.ui.main_window.set_gptsovits_weights",
            return_value=(True, "Weights hot-swapped"),
        ):
            win._apply_gptsovits_weights_async("b.ckpt", "b.pth", "v2")
            for _ in range(50):
                qapp.processEvents()
                if not win._busy_server_op:
                    break
                time.sleep(0.02)
        assert not win._busy_server_op
        assert win._prewarmed_ref == ""
        assert win._last_health.running

        # 6. _stop_gptsovits must mark server offline cleanly via server_action_done('stopped')
        with patch.object(win._gpt_mgr, "stop", return_value="Stopped"), patch.object(
            win._gpt_mgr, "is_process_alive", return_value=False
        ):
            win._stop_gptsovits()
            for _ in range(50):
                qapp.processEvents()
                if not win._busy_server_op:
                    break
                time.sleep(0.02)
        assert not win._busy_server_op
        assert not win._last_health.running
        assert "Offline" in win._pill_server.text()
    finally:
        win._force_quit = True
        win.close()
        qapp.processEvents()
