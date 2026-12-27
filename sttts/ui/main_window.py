"""Modern PySide6 (Qt 6) real-time studio main window for STTTS."""

from __future__ import annotations

import datetime
import os
import sys
import threading

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..audio import list_devices, match_device_label
from ..config import AppConfig, get_default_ref_audio, load_config, reset_config, save_config
from ..gptsovits import (
    GPTSoVITSManager,
    ModelInfo,
    ServerHealth,
    check_gptsovits_health,
    detect_sovits_version,
    discover_models,
    guess_text_language,
    is_local_host,
    parse_url_host_port,
    read_custom_yaml_cfg,
    write_tts_infer_config,
)
from ..hotkeys import resolve_vk
from ..stt import STTPipeline, WHISPER_CACHE, validate_stt_config
from ..tts import (
    EDGE_VOICES,
    GOOGLE_VOICES,
    MIMO_VOICES,
    STREAMING_MODES,
    TEXT_SPLIT_METHODS,
    TTSController,
    UtteranceRecord,
    prewarm_gptsovits_ref,
    set_gptsovits_weights,
    validate_tts_config,
)
from .theme import DARK_QSS, build_app_icon
from .widgets import AudioMeterWidget, KeyCaptureButton, StatusPill

_MAX_LOG_BLOCKS = 600
_WHISPER_MODELS = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v2",
    "large-v3",
    "distil-large-v3",
]
_STT_ENGINES = [
    ("whisper", "Whisper (Local GPU / CPU)"),
    ("mimo", "Xiaomi MiMo ASR (Cloud)"),
    ("google_vad", "Google Cloud STT (Local Silero VAD)"),
    ("google_cloud", "Google Cloud STT (2s Cloud Chunks)"),
]
_TTS_ENGINES = [
    ("gpt", "GPT-SoVITS (Local Voice Clone)"),
    ("edge", "Microsoft Edge-TTS (Free Online)"),
    ("google", "Google Cloud TTS"),
    ("mimo", "Xiaomi MiMo TTS"),
]
_STT_LANGS = [
    ("auto", "Auto Detect"),
    ("zh", "Chinese (zh)"),
    ("ja", "Japanese (ja)"),
    ("en", "English (en)"),
    ("yue", "Cantonese (yue)"),
    ("ko", "Korean (ko)"),
]
_GPT_LANGS = ["zh", "ja", "en", "yue", "ko", "auto", "all_zh", "all_ja"]
_GPT_VERSIONS = ["auto", "v1", "v2", "v2Pro", "v2ProPlus", "v3", "v4"]


class _SignalBridge(QObject):
    """Thread-safe signal bridge connecting background audio/network threads to Qt main thread."""

    stt_text = Signal(str, float)
    stt_status = Signal(str, str)
    audio_level = Signal(float, float)
    tts_utterance = Signal(object)
    tts_status = Signal(str, str)
    app_log = Signal(str)
    gpt_log = Signal(str)
    srv_health = Signal(object)
    replay_requested = Signal()
    server_action_done = Signal(str)


class MainWindow(QWidget):
    """STTTS Studio desktop window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("STTTS Studio — Real-Time Speech-to-Text → Voice Synthesis")
        self.resize(1240, 790)
        self.setMinimumSize(1020, 660)
        self._app_icon = build_app_icon()
        self.setWindowIcon(self._app_icon)

        self._cfg: AppConfig = load_config()
        if not self._cfg.gpt_ref_audio:
            self._cfg.gpt_ref_audio = get_default_ref_audio()

        self._loading_ui = True
        self._force_quit = False
        self._closing = False
        self._models: list[ModelInfo] = []
        self._models_by_name: dict[str, ModelInfo] = {}
        self._last_health = ServerHealth(running=False)
        self._last_stt_status = ("idle", "Idle")
        self._tts_speaking = False
        self._last_tts_msg = ""
        self._pill_state = "idle"
        self._pill_seq = 0
        self._health_stop = threading.Event()
        self._busy_server_op = False
        self._prewarmed_ref: str = ""

        # Debounced config persistence
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(350)
        self._save_timer.timeout.connect(self._persist_config)

        # Signal bridge + core controllers
        self._sig = _SignalBridge()
        self._sig.stt_text.connect(self._on_stt_text)
        self._sig.stt_status.connect(self._on_stt_status)
        self._sig.audio_level.connect(self._on_audio_level)
        self._sig.tts_utterance.connect(self._on_tts_utterance)
        self._sig.tts_status.connect(self._on_tts_status)
        self._sig.app_log.connect(self._append_app_log)
        self._sig.gpt_log.connect(self._append_gpt_log)
        self._sig.srv_health.connect(self._on_srv_health)
        self._sig.replay_requested.connect(self._on_replay_hotkey)
        self._sig.server_action_done.connect(self._on_server_action_done)

        self._gpt_mgr = GPTSoVITSManager(on_log=lambda s: self._emit_safe(self._sig.gpt_log, s))
        self._tts = TTSController(
            on_utterance=lambda r: self._emit_safe(self._sig.tts_utterance, r),
            on_status=lambda st, m: self._emit_safe(self._sig.tts_status, st, m),
            on_log=lambda s: self._emit_safe(self._sig.app_log, s),
        )
        self._stt = STTPipeline(
            on_text=lambda t, ms: self._emit_safe(self._sig.stt_text, t, ms),
            on_status=lambda st, m: self._emit_safe(self._sig.stt_status, st, m),
            on_level=lambda rms, p: self._emit_safe(self._sig.audio_level, rms, p),
            on_log=lambda s: self._emit_safe(self._sig.app_log, s),
            on_replay=lambda: self._emit_safe(self._sig.replay_requested),
        )

        self._build_ui()
        self._setup_tray()
        self._refresh_audio_devices()
        self._refresh_models()
        self._apply_config_to_ui()
        self._loading_ui = False

        # Start non-blocking background server health monitor
        self._health_thread = threading.Thread(
            target=self._health_poll_loop, name="GPT-HealthPoll", daemon=True
        )
        self._health_thread.start()

        # Optional auto-start actions after window appears
        QTimer.singleShot(250, self._run_startup_automations)

    # ── UI Construction ──────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_bar())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_panel = self._build_settings_panel()
        right_panel = self._build_workspace_panel()

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([500, 740])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(10, 10, 10, 10)
        body_lay.addWidget(splitter)
        root.addWidget(body, 1)

    def _emit_safe(self, sig, *args) -> None:
        if self._closing:
            return
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(14, 8, 14, 8)
        outer.setSpacing(6)

        # Row 1: Branding, compact status badges, and primary controls
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        title = QLabel("STTTS Studio")
        title.setObjectName("SectionTitle")
        row1.addWidget(title)

        self._pill_pipeline = StatusPill("Idle", "idle", max_chars=28)
        self._pill_pipeline.setMinimumWidth(108)
        self._pill_pipeline.setMaximumWidth(250)
        row1.addWidget(self._pill_pipeline)

        self._pill_server = StatusPill("GPT-SoVITS: Offline", "offline", max_chars=28)
        self._pill_server.setMaximumWidth(250)
        row1.addWidget(self._pill_server)

        row1.addStretch(1)

        self._btn_srv_quick = QPushButton("▶ Server")
        self._btn_srv_quick.setToolTip("Start or Stop local GPT-SoVITS server")
        self._btn_srv_quick.clicked.connect(self._toggle_gptsovits)
        row1.addWidget(self._btn_srv_quick)

        self._btn_stop_audio = QPushButton("⏹ Mute")
        self._btn_stop_audio.setToolTip("Immediately interrupt current TTS playback")
        self._btn_stop_audio.clicked.connect(self._on_stop_audio)
        row1.addWidget(self._btn_stop_audio)

        self._btn_start_stop = QPushButton("▶ Start")
        self._btn_start_stop.setObjectName("SuccessBtn")
        self._btn_start_stop.setMinimumWidth(100)
        self._btn_start_stop.clicked.connect(self._toggle_pipeline)
        row1.addWidget(self._btn_start_stop)

        outer.addLayout(row1)

        # Row 2: Full-width real-time Mic VU / Silero VAD meter + Latency telemetry
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        lbl_meter = QLabel("MIC / VAD")
        lbl_meter.setObjectName("Muted")
        row2.addWidget(lbl_meter)

        self._meter = AudioMeterWidget()
        self._meter.setToolTip("Top bar: Microphone dB level · Bottom bar: Silero VAD speech probability")
        row2.addWidget(self._meter, 1)

        self._lbl_telemetry = QLabel("STT — ms · 1st — ms")
        self._lbl_telemetry.setObjectName("Telemetry")
        row2.addWidget(self._lbl_telemetry)

        outer.addLayout(row2)
        return bar

    def _build_settings_panel(self) -> QWidget:
        tabs = QTabWidget()
        tabs.setMinimumWidth(450)
        tabs.addTab(self._wrap_scroll(self._build_tab_pipeline_audio()), "Pipeline & Audio")
        tabs.addTab(self._wrap_scroll(self._build_tab_stt()), "STT Engine")
        tabs.addTab(self._wrap_scroll(self._build_tab_tts()), "TTS & GPT-SoVITS")
        return tabs

    @staticmethod
    def _wrap_scroll(content: QWidget) -> QScrollArea:
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(content)
        return sc

    def _build_tab_pipeline_audio(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # ── Mode Card ──
        gb_mode = QGroupBox("Capture Mode")
        mlay = QVBoxLayout(gb_mode)
        mlay.setSpacing(8)

        self._cmb_mode = QComboBox()
        self._cmb_mode.addItem("Push-to-Talk (Hold key to talk)", "ptt")
        self._cmb_mode.addItem("Continuous (Silero VAD v6 ONNX)", "continuous")
        self._cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        mlay.addWidget(self._cmb_mode)

        # PTT panel
        self._pnl_ptt = QWidget()
        ptt_form = QFormLayout(self._pnl_ptt)
        ptt_form.setContentsMargins(0, 4, 0, 0)
        ptt_form.setSpacing(8)

        self._btn_ptt_rec = KeyCaptureButton(self._cfg.ptt_rec_key)
        self._btn_ptt_rec.keyChanged.connect(lambda k: self._on_ptt_key_changed("rec", k))
        self._btn_ptt_play = KeyCaptureButton(self._cfg.ptt_play_key)
        self._btn_ptt_play.keyChanged.connect(lambda k: self._on_ptt_key_changed("play", k))

        self._spn_ptt_preroll = QSpinBox()
        self._spn_ptt_preroll.setRange(0, 1000)
        self._spn_ptt_preroll.setSingleStep(25)
        self._spn_ptt_preroll.setSuffix(" ms")
        self._spn_ptt_preroll.setToolTip(
            "Captures audio right before pressing PTT so the first syllable is never clipped"
        )
        self._spn_ptt_preroll.valueChanged.connect(lambda v: self._update_cfg(ptt_preroll_ms=v))

        ptt_form.addRow("Record Key (hold):", self._btn_ptt_rec)
        ptt_form.addRow("Replay Key (press):", self._btn_ptt_play)
        ptt_form.addRow("Pre-roll Buffer:", self._spn_ptt_preroll)
        mlay.addWidget(self._pnl_ptt)

        # Continuous Silero VAD panel
        self._pnl_vad = QWidget()
        vad_form = QFormLayout(self._pnl_vad)
        vad_form.setContentsMargins(0, 4, 0, 0)
        vad_form.setSpacing(8)

        thresh_row = QHBoxLayout()
        self._sld_vad_thresh = QSlider(Qt.Orientation.Horizontal)
        self._sld_vad_thresh.setRange(10, 90)
        self._lbl_vad_thresh = QLabel("0.50")
        self._lbl_vad_thresh.setMinimumWidth(38)
        self._sld_vad_thresh.valueChanged.connect(self._on_vad_param_changed)
        thresh_row.addWidget(self._sld_vad_thresh, 1)
        thresh_row.addWidget(self._lbl_vad_thresh)
        vad_form.addRow("VAD Threshold:", thresh_row)

        self._spn_vad_silence = QSpinBox()
        self._spn_vad_silence.setRange(150, 3000)
        self._spn_vad_silence.setSingleStep(50)
        self._spn_vad_silence.setSuffix(" ms")
        self._spn_vad_silence.valueChanged.connect(self._on_vad_param_changed)
        vad_form.addRow("End Silence:", self._spn_vad_silence)

        self._spn_vad_min = QSpinBox()
        self._spn_vad_min.setRange(100, 1500)
        self._spn_vad_min.setSingleStep(50)
        self._spn_vad_min.setSuffix(" ms")
        self._spn_vad_min.valueChanged.connect(self._on_vad_param_changed)
        vad_form.addRow("Min Speech:", self._spn_vad_min)

        self._spn_vad_max = QDoubleSpinBox()
        self._spn_vad_max.setRange(3.0, 60.0)
        self._spn_vad_max.setSingleStep(1.0)
        self._spn_vad_max.setSuffix(" s")
        self._spn_vad_max.valueChanged.connect(self._on_vad_param_changed)
        vad_form.addRow("Max Utterance:", self._spn_vad_max)

        self._spn_vad_preroll = QSpinBox()
        self._spn_vad_preroll.setRange(0, 1000)
        self._spn_vad_preroll.setSingleStep(50)
        self._spn_vad_preroll.setSuffix(" ms")
        self._spn_vad_preroll.valueChanged.connect(self._on_vad_param_changed)
        vad_form.addRow("Pre-roll Buffer:", self._spn_vad_preroll)

        mlay.addWidget(self._pnl_vad)
        lay.addWidget(gb_mode)

        # ── Audio Devices Card ──
        gb_audio = QGroupBox("Audio Routing & Monitoring")
        alay = QFormLayout(gb_audio)
        alay.setSpacing(8)

        self._cmb_dev_in = QComboBox()
        self._cmb_dev_in.currentTextChanged.connect(self._on_input_device_changed)
        alay.addRow("Microphone:", self._cmb_dev_in)

        self._cmb_dev_out = QComboBox()
        self._cmb_dev_out.currentTextChanged.connect(lambda t: self._update_cfg(output_device=t))
        alay.addRow("Main Output:", self._cmb_dev_out)

        self._cmb_dev_mon = QComboBox()
        self._cmb_dev_mon.setToolTip(
            "Optional secondary output (e.g. Headphones) so you hear your synthesized "
            "voice while Main Output feeds VoiceMeeter"
        )
        self._cmb_dev_mon.currentIndexChanged.connect(self._on_monitor_changed)
        alay.addRow("Monitor Output:", self._cmb_dev_mon)

        # Output Gain slider
        g_row = QHBoxLayout()
        self._sld_out_gain = QSlider(Qt.Orientation.Horizontal)
        self._sld_out_gain.setRange(0, 200)
        self._lbl_out_gain = QLabel("100%")
        self._lbl_out_gain.setMinimumWidth(42)
        self._sld_out_gain.valueChanged.connect(self._on_gain_changed)
        g_row.addWidget(self._sld_out_gain, 1)
        g_row.addWidget(self._lbl_out_gain)
        alay.addRow("Output Volume:", g_row)

        # Monitor Gain slider
        mg_row = QHBoxLayout()
        self._sld_mon_gain = QSlider(Qt.Orientation.Horizontal)
        self._sld_mon_gain.setRange(0, 200)
        self._lbl_mon_gain = QLabel("80%")
        self._lbl_mon_gain.setMinimumWidth(42)
        self._sld_mon_gain.valueChanged.connect(self._on_gain_changed)
        mg_row.addWidget(self._sld_mon_gain, 1)
        mg_row.addWidget(self._lbl_mon_gain)
        alay.addRow("Monitor Volume:", mg_row)

        dev_btns = QHBoxLayout()
        btn_refresh_devs = QPushButton("↻ Refresh Devices")
        btn_refresh_devs.clicked.connect(self._refresh_audio_devices)
        self._chk_all_apis = QCheckBox("Show all Host APIs")
        self._chk_all_apis.setToolTip("Include MME, WASAPI, ASIO, WDM-KS alongside DirectSound")
        self._chk_all_apis.toggled.connect(self._on_all_apis_toggled)
        dev_btns.addWidget(btn_refresh_devs)
        dev_btns.addWidget(self._chk_all_apis)
        dev_btns.addStretch(1)
        alay.addRow("", dev_btns)

        self._chk_interrupt = QCheckBox("Interrupt previous TTS when new speech arrives")
        self._chk_interrupt.toggled.connect(lambda v: self._update_cfg(interrupt_on_new_tts=v))
        alay.addRow("", self._chk_interrupt)

        lay.addWidget(gb_audio)

        # ── App Preferences Card ──
        gb_pref = QGroupBox("Preferences")
        play = QVBoxLayout(gb_pref)
        play.setSpacing(6)

        self._chk_auto_ptt = QCheckBox("Auto-start PTT listening on launch")
        self._chk_auto_ptt.toggled.connect(lambda v: self._update_cfg(auto_start_ptt=v))
        self._chk_auto_srv = QCheckBox("Auto-start GPT-SoVITS server on launch")
        self._chk_auto_srv.toggled.connect(lambda v: self._update_cfg(auto_start_gptsovits=v))
        self._chk_tray = QCheckBox("Minimize to system tray on close")
        self._chk_tray.toggled.connect(lambda v: self._update_cfg(minimize_to_tray=v))
        play.addWidget(self._chk_auto_ptt)
        play.addWidget(self._chk_auto_srv)
        play.addWidget(self._chk_tray)

        reset_row = QHBoxLayout()
        btn_reset = QPushButton("Reset Config to Defaults")
        btn_reset.clicked.connect(self._on_reset_config)
        reset_row.addWidget(btn_reset)
        reset_row.addStretch(1)
        play.addLayout(reset_row)

        lay.addWidget(gb_pref)
        lay.addStretch(1)
        return w

    def _build_tab_stt(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # ── Engine Selection ──
        gb_eng = QGroupBox("Speech Recognition (STT)")
        ef = QFormLayout(gb_eng)
        ef.setSpacing(8)

        self._cmb_stt_engine = QComboBox()
        for val, lbl in _STT_ENGINES:
            self._cmb_stt_engine.addItem(lbl, val)
        self._cmb_stt_engine.currentIndexChanged.connect(self._on_stt_engine_changed)
        ef.addRow("STT Engine:", self._cmb_stt_engine)

        self._cmb_stt_lang = QComboBox()
        for val, lbl in _STT_LANGS:
            self._cmb_stt_lang.addItem(lbl, val)
        self._cmb_stt_lang.currentIndexChanged.connect(
            lambda: self._update_cfg(stt_language=self._cmb_stt_lang.currentData())
        )
        ef.addRow("Language:", self._cmb_stt_lang)
        lay.addWidget(gb_eng)

        # ── Whisper Options ──
        self._gb_whisper = QGroupBox("Whisper Local Settings (faster-whisper)")
        wf = QFormLayout(self._gb_whisper)
        wf.setSpacing(8)

        self._cmb_whisper_model = QComboBox()
        self._cmb_whisper_model.addItems(_WHISPER_MODELS)
        self._cmb_whisper_model.currentTextChanged.connect(self._on_whisper_runtime_changed)
        wf.addRow("Model Size:", self._cmb_whisper_model)

        self._cmb_whisper_dev = QComboBox()
        self._cmb_whisper_dev.addItem("Auto (GPU if available)", "auto")
        self._cmb_whisper_dev.addItem("CUDA GPU", "cuda")
        self._cmb_whisper_dev.addItem("CPU", "cpu")
        self._cmb_whisper_dev.currentIndexChanged.connect(self._on_whisper_runtime_changed)
        wf.addRow("Device:", self._cmb_whisper_dev)

        self._cmb_whisper_ct = QComboBox()
        self._cmb_whisper_ct.addItem("Auto (float16 GPU / int8 CPU)", "auto")
        self._cmb_whisper_ct.addItem("float16 (fastest on RTX)", "float16")
        self._cmb_whisper_ct.addItem("int8_float16 (low VRAM)", "int8_float16")
        self._cmb_whisper_ct.addItem("int8 (CPU / min VRAM)", "int8")
        self._cmb_whisper_ct.currentIndexChanged.connect(self._on_whisper_runtime_changed)
        wf.addRow("Precision:", self._cmb_whisper_ct)

        self._spn_beam = QSpinBox()
        self._spn_beam.setRange(1, 5)
        self._spn_beam.setToolTip("1 = lowest latency (recommended for real-time), 3-5 = slightly higher accuracy")
        self._spn_beam.valueChanged.connect(lambda v: self._update_cfg(whisper_beam_size=v))
        wf.addRow("Beam Size:", self._spn_beam)

        lay.addWidget(self._gb_whisper)

        # ── Google STT Options ──
        self._gb_google_stt = QGroupBox("Google Cloud STT Options")
        gf = QFormLayout(self._gb_google_stt)
        self._cmb_google_model = QComboBox()
        self._cmb_google_model.addItems(["default", "command_and_search", "phone_call", "video"])
        self._cmb_google_model.currentTextChanged.connect(lambda t: self._update_cfg(google_model=t))
        gf.addRow("Recognition Model:", self._cmb_google_model)
        lay.addWidget(self._gb_google_stt)

        # ── Cloud API Keys (always visible for both STT and TTS!) ──
        gb_keys = QGroupBox("Cloud API Keys (shared across STT & TTS)")
        kf = QFormLayout(gb_keys)
        kf.setSpacing(8)

        mimo_row = QHBoxLayout()
        self._edt_mimo_key = QLineEdit()
        self._edt_mimo_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edt_mimo_key.setPlaceholderText("Xiaomi MiMo API key (sk-...)")
        self._edt_mimo_key.textChanged.connect(lambda t: self._update_cfg(mimo_api_key=t.strip()))
        btn_show_mimo = QPushButton("👁")
        btn_show_mimo.setCheckable(True)
        btn_show_mimo.setMaximumWidth(36)
        btn_show_mimo.toggled.connect(
            lambda on: self._edt_mimo_key.setEchoMode(
                QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
            )
        )
        mimo_row.addWidget(self._edt_mimo_key, 1)
        mimo_row.addWidget(btn_show_mimo)
        kf.addRow("MiMo API Key:", mimo_row)

        google_row = QHBoxLayout()
        self._edt_google_key = QLineEdit()
        self._edt_google_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edt_google_key.setPlaceholderText("Google Cloud API key")
        self._edt_google_key.textChanged.connect(lambda t: self._update_cfg(google_api_key=t.strip()))
        btn_show_google = QPushButton("👁")
        btn_show_google.setCheckable(True)
        btn_show_google.setMaximumWidth(36)
        btn_show_google.toggled.connect(
            lambda on: self._edt_google_key.setEchoMode(
                QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
            )
        )
        google_row.addWidget(self._edt_google_key, 1)
        google_row.addWidget(btn_show_google)
        kf.addRow("Google API Key:", google_row)

        lay.addWidget(gb_keys)
        lay.addStretch(1)
        return w

    def _build_tab_tts(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # ── TTS Engine Card ──
        gb_tts = QGroupBox("Voice Synthesis (TTS)")
        tf = QFormLayout(gb_tts)
        tf.setSpacing(8)

        self._cmb_tts_engine = QComboBox()
        for val, lbl in _TTS_ENGINES:
            self._cmb_tts_engine.addItem(lbl, val)
        self._cmb_tts_engine.currentIndexChanged.connect(self._on_tts_engine_changed)
        tf.addRow("TTS Engine:", self._cmb_tts_engine)

        self._lbl_voice = QLabel("Voice:")
        self._cmb_voice = QComboBox()
        self._cmb_voice.setEditable(True)
        self._cmb_voice.currentTextChanged.connect(self._on_voice_changed)
        tf.addRow(self._lbl_voice, self._cmb_voice)

        lay.addWidget(gb_tts)

        # ── GPT-SoVITS Container ──
        self._pnl_gpt = QWidget()
        glay = QVBoxLayout(self._pnl_gpt)
        glay.setContentsMargins(0, 0, 0, 0)
        glay.setSpacing(10)

        # Model & Runtime Card
        gb_model = QGroupBox("GPT-SoVITS Model & GPU Server")
        mf = QFormLayout(gb_model)
        mf.setSpacing(8)

        mrow = QHBoxLayout()
        self._cmb_gpt_model = QComboBox()
        self._cmb_gpt_model.currentIndexChanged.connect(self._on_gpt_model_selected)
        btn_refresh_models = QPushButton("↻")
        btn_refresh_models.setMaximumWidth(34)
        btn_refresh_models.setToolTip("Rescan local GPT-SoVITS models")
        btn_refresh_models.clicked.connect(self._refresh_models)
        mrow.addWidget(self._cmb_gpt_model, 1)
        mrow.addWidget(btn_refresh_models)
        mf.addRow("Voice Model:", mrow)

        # Custom file pickers (shown when 'custom' selected)
        self._pnl_custom_model = QWidget()
        cf = QFormLayout(self._pnl_custom_model)
        cf.setContentsMargins(0, 2, 0, 2)
        cf.setSpacing(6)

        ckpt_row = QHBoxLayout()
        self._edt_ckpt = QLineEdit()
        self._edt_ckpt.setPlaceholderText("Path to GPT .ckpt file")
        btn_ckpt = QPushButton("Browse")
        btn_ckpt.clicked.connect(self._browse_ckpt)
        ckpt_row.addWidget(self._edt_ckpt, 1)
        ckpt_row.addWidget(btn_ckpt)
        cf.addRow("GPT .ckpt:", ckpt_row)

        pth_row = QHBoxLayout()
        self._edt_pth = QLineEdit()
        self._edt_pth.setPlaceholderText("Path to SoVITS .pth file")
        btn_pth = QPushButton("Browse")
        btn_pth.clicked.connect(self._browse_pth)
        pth_row.addWidget(self._edt_pth, 1)
        pth_row.addWidget(btn_pth)
        cf.addRow("SoVITS .pth:", pth_row)

        self._btn_apply_custom = QPushButton("Apply Custom Weights")
        self._btn_apply_custom.setObjectName("PrimaryBtn")
        self._btn_apply_custom.clicked.connect(self._apply_custom_model)
        cf.addRow("", self._btn_apply_custom)
        mf.addRow(self._pnl_custom_model)

        # Version + Device + FP16 row
        hw_row = QHBoxLayout()
        self._cmb_gpt_ver = QComboBox()
        self._cmb_gpt_ver.addItems(_GPT_VERSIONS)
        self._cmb_gpt_ver.currentTextChanged.connect(lambda t: self._update_cfg(gpt_version=t))

        self._cmb_gpt_dev = QComboBox()
        self._cmb_gpt_dev.addItem("CUDA GPU (fast)", "cuda")
        self._cmb_gpt_dev.addItem("CPU", "cpu")
        self._cmb_gpt_dev.currentIndexChanged.connect(self._on_gpt_hw_changed)

        self._chk_gpt_half = QCheckBox("FP16 Half")
        self._chk_gpt_half.setToolTip("2x faster inference & half VRAM on RTX GPUs")
        self._chk_gpt_half.toggled.connect(self._on_gpt_hw_changed)

        hw_row.addWidget(QLabel("Ver:"))
        hw_row.addWidget(self._cmb_gpt_ver)
        hw_row.addWidget(self._cmb_gpt_dev, 1)
        hw_row.addWidget(self._chk_gpt_half)
        mf.addRow("Runtime:", hw_row)

        # URL + Server control buttons
        self._edt_gpt_url = QLineEdit()
        self._edt_gpt_url.textChanged.connect(lambda t: self._update_cfg(gpt_url=t.strip()))
        mf.addRow("Server URL:", self._edt_gpt_url)

        srv_btns = QHBoxLayout()
        self._btn_gpt_start = QPushButton("▶ Start")
        self._btn_gpt_start.setObjectName("SuccessBtn")
        self._btn_gpt_start.clicked.connect(self._start_gptsovits)
        self._btn_gpt_stop = QPushButton("■ Stop")
        self._btn_gpt_stop.setObjectName("DangerBtn")
        self._btn_gpt_stop.clicked.connect(self._stop_gptsovits)
        self._btn_gpt_restart = QPushButton("↻ Restart")
        self._btn_gpt_restart.clicked.connect(self._restart_gptsovits)
        srv_btns.addWidget(self._btn_gpt_start)
        srv_btns.addWidget(self._btn_gpt_stop)
        srv_btns.addWidget(self._btn_gpt_restart)
        mf.addRow("Control:", srv_btns)

        glay.addWidget(gb_model)

        # Reference Audio & Language Card
        gb_ref = QGroupBox("Reference Audio & Prompt")
        rf = QFormLayout(gb_ref)
        rf.setSpacing(8)

        self._cmb_ref_preset = QComboBox()
        self._cmb_ref_preset.setToolTip("Companion .wav reference clips discovered with the selected voice model")
        self._cmb_ref_preset.activated.connect(self._on_companion_ref_picked)
        rf.addRow("Quick Ref Clip:", self._cmb_ref_preset)

        ref_row = QHBoxLayout()
        self._edt_ref = QLineEdit()
        self._edt_ref.textChanged.connect(lambda t: self._update_cfg(gpt_ref_audio=t.strip()))
        btn_ref = QPushButton("Browse")
        btn_ref.clicked.connect(self._browse_ref_audio)
        ref_row.addWidget(self._edt_ref, 1)
        ref_row.addWidget(btn_ref)
        rf.addRow("Ref WAV:", ref_row)

        self._edt_prompt = QLineEdit()
        self._edt_prompt.setPlaceholderText("Transcript spoken in the reference audio")
        self._edt_prompt.textChanged.connect(lambda t: self._update_cfg(gpt_prompt_text=t))
        rf.addRow("Prompt Text:", self._edt_prompt)

        lang_row = QHBoxLayout()
        self._cmb_prompt_lang = QComboBox()
        self._cmb_prompt_lang.addItems(_GPT_LANGS)
        self._cmb_prompt_lang.currentTextChanged.connect(lambda t: self._update_cfg(gpt_prompt_lang=t))
        self._cmb_text_lang = QComboBox()
        self._cmb_text_lang.addItems(_GPT_LANGS)
        self._cmb_text_lang.currentTextChanged.connect(lambda t: self._update_cfg(gpt_text_lang=t))
        lang_row.addWidget(QLabel("Ref:"))
        lang_row.addWidget(self._cmb_prompt_lang, 1)
        lang_row.addWidget(QLabel("Target:"))
        lang_row.addWidget(self._cmb_text_lang, 1)
        rf.addRow("Languages:", lang_row)

        glay.addWidget(gb_ref)

        # Synthesis & Streaming Card
        gb_synth = QGroupBox("Streaming & Sampling Parameters")
        sf_lay = QVBoxLayout(gb_synth)
        sf_lay.setSpacing(8)

        sform = QFormLayout()
        sform.setSpacing(8)
        self._cmb_stream_mode = QComboBox()
        for val, lbl in STREAMING_MODES:
            self._cmb_stream_mode.addItem(lbl, val)
        self._cmb_stream_mode.currentIndexChanged.connect(
            lambda: self._update_cfg(gpt_streaming_mode=int(self._cmb_stream_mode.currentData()))
        )
        sform.addRow("Streaming:", self._cmb_stream_mode)

        self._cmb_split = QComboBox()
        for val, lbl in TEXT_SPLIT_METHODS:
            self._cmb_split.addItem(lbl, val)
        self._cmb_split.currentIndexChanged.connect(
            lambda: self._update_cfg(gpt_text_split=self._cmb_split.currentData())
        )
        sform.addRow("Text Split:", self._cmb_split)
        sf_lay.addLayout(sform)

        grid = QGridLayout()
        grid.setSpacing(6)

        self._spn_top_k = QSpinBox()
        self._spn_top_k.setRange(1, 100)
        self._spn_top_k.valueChanged.connect(lambda v: self._update_cfg(gpt_top_k=v))

        self._spn_top_p = QDoubleSpinBox()
        self._spn_top_p.setRange(0.05, 1.0)
        self._spn_top_p.setSingleStep(0.05)
        self._spn_top_p.setDecimals(2)
        self._spn_top_p.valueChanged.connect(lambda v: self._update_cfg(gpt_top_p=v))

        self._spn_temp = QDoubleSpinBox()
        self._spn_temp.setRange(0.05, 2.0)
        self._spn_temp.setSingleStep(0.05)
        self._spn_temp.setDecimals(2)
        self._spn_temp.valueChanged.connect(lambda v: self._update_cfg(gpt_temperature=v))

        self._spn_speed = QDoubleSpinBox()
        self._spn_speed.setRange(0.3, 2.5)
        self._spn_speed.setSingleStep(0.05)
        self._spn_speed.setDecimals(2)
        self._spn_speed.valueChanged.connect(lambda v: self._update_cfg(gpt_speed_factor=v))

        self._spn_rep = QDoubleSpinBox()
        self._spn_rep.setRange(1.0, 3.0)
        self._spn_rep.setSingleStep(0.05)
        self._spn_rep.setDecimals(2)
        self._spn_rep.valueChanged.connect(lambda v: self._update_cfg(gpt_repetition_penalty=v))

        grid.addWidget(QLabel("top_k"), 0, 0)
        grid.addWidget(self._spn_top_k, 0, 1)
        grid.addWidget(QLabel("top_p"), 0, 2)
        grid.addWidget(self._spn_top_p, 0, 3)
        grid.addWidget(QLabel("temp"), 1, 0)
        grid.addWidget(self._spn_temp, 1, 1)
        grid.addWidget(QLabel("speed"), 1, 2)
        grid.addWidget(self._spn_speed, 1, 3)
        grid.addWidget(QLabel("rep_pen"), 2, 0)
        grid.addWidget(self._spn_rep, 2, 1)
        sf_lay.addLayout(grid)

        glay.addWidget(gb_synth)
        lay.addWidget(self._pnl_gpt)
        lay.addStretch(1)
        return w

    def _build_workspace_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # ── Quick Speak Bar ──
        card_quick = QFrame()
        card_quick.setObjectName("Card")
        qlay = QHBoxLayout(card_quick)
        qlay.setContentsMargins(10, 8, 10, 8)
        qlay.setSpacing(8)

        lbl_q = QLabel("Quick Speak:")
        lbl_q.setStyleSheet("font-weight: 700; color: #93c5fd;")
        self._edt_quick = QLineEdit()
        self._edt_quick.setPlaceholderText("Type text and press Enter to synthesize & play immediately...")
        self._edt_quick.returnPressed.connect(self._on_quick_speak)
        btn_speak = QPushButton("▶ Speak")
        btn_speak.setObjectName("PrimaryBtn")
        btn_speak.clicked.connect(self._on_quick_speak)

        qlay.addWidget(lbl_q)
        qlay.addWidget(self._edt_quick, 1)
        qlay.addWidget(btn_speak)
        lay.addWidget(card_quick)

        # ── Vertical Splitter: Utterance History + Consoles ──
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.setChildrenCollapsible(False)

        # History Card
        hist_card = QFrame()
        hist_card.setObjectName("Card")
        hlay = QVBoxLayout(hist_card)
        hlay.setContentsMargins(10, 8, 10, 10)
        hlay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr_lbl = QLabel("Utterance History (double-click or press ▶ to replay from RAM)")
        hdr_lbl.setObjectName("SectionTitle")
        btn_replay_last = QPushButton("▶ Replay Latest")
        btn_replay_last.clicked.connect(self._on_replay_hotkey)
        btn_clear_hist = QPushButton("Clear")
        btn_clear_hist.clicked.connect(self._clear_history)
        hdr.addWidget(hdr_lbl)
        hdr.addStretch(1)
        hdr.addWidget(btn_replay_last)
        hdr.addWidget(btn_clear_hist)
        hlay.addLayout(hdr)

        self._lst_history = QListWidget()
        self._lst_history.itemDoubleClicked.connect(self._on_history_double_click)
        hlay.addWidget(self._lst_history, 1)
        vsplit.addWidget(hist_card)

        # Console Tabs
        console_tabs = QTabWidget()

        app_log_tab = QWidget()
        al_lay = QVBoxLayout(app_log_tab)
        al_lay.setContentsMargins(6, 6, 6, 6)
        self._txt_app_log = QPlainTextEdit()
        self._txt_app_log.setReadOnly(True)
        self._txt_app_log.setMaximumBlockCount(_MAX_LOG_BLOCKS)
        btn_clear_app = QPushButton("Clear App Log")
        btn_clear_app.clicked.connect(self._txt_app_log.clear)
        al_lay.addWidget(self._txt_app_log, 1)
        al_btm = QHBoxLayout()
        al_btm.addStretch(1)
        al_btm.addWidget(btn_clear_app)
        al_lay.addLayout(al_btm)

        gpt_log_tab = QWidget()
        gl_lay = QVBoxLayout(gpt_log_tab)
        gl_lay.setContentsMargins(6, 6, 6, 6)
        self._txt_gpt_log = QPlainTextEdit()
        self._txt_gpt_log.setReadOnly(True)
        self._txt_gpt_log.setMaximumBlockCount(_MAX_LOG_BLOCKS)
        btn_clear_gpt = QPushButton("Clear Server Log")
        btn_clear_gpt.clicked.connect(self._txt_gpt_log.clear)
        gl_lay.addWidget(self._txt_gpt_log, 1)
        gl_btm = QHBoxLayout()
        gl_btm.addStretch(1)
        gl_btm.addWidget(btn_clear_gpt)
        gl_lay.addLayout(gl_btm)

        console_tabs.addTab(app_log_tab, "Application Log")
        console_tabs.addTab(gpt_log_tab, "GPT-SoVITS Server Log")
        vsplit.addWidget(console_tabs)

        vsplit.setSizes([420, 260])
        lay.addWidget(vsplit, 1)
        return w

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self._tray = None
            return
        self._tray = QSystemTrayIcon(self._app_icon, self)
        self._tray.setToolTip("STTTS Studio")
        menu = QMenu()
        act_show = QAction("Show STTTS Studio", self)
        act_show.triggered.connect(self._restore_from_tray)
        act_toggle = QAction("Start / Stop Pipeline", self)
        act_toggle.triggered.connect(self._toggle_pipeline)
        act_quit = QAction("Quit", self)
        act_quit.triggered.connect(self._quit_completely)
        menu.addAction(act_show)
        menu.addAction(act_toggle)
        menu.addSeparator()
        menu.addAction(act_quit)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self.isVisible():
                self.hide()
            else:
                self._restore_from_tray()

    # ── Config & Data Population ─────────────────────────

    def _update_cfg(self, **kwargs) -> None:
        if self._loading_ui:
            return
        for k, v in kwargs.items():
            setattr(self._cfg, k, v)
        self._cfg.clamp()
        if self._stt.is_running:
            self._stt.update_config(self._cfg)
        self._save_timer.start()

    def _persist_config(self) -> None:
        try:
            save_config(self._cfg)
        except Exception as e:
            self._append_app_log(f"Config save failed: {e}")

    def _refresh_audio_devices(self) -> None:
        prev_loading = self._loading_ui
        self._loading_ui = True
        try:
            show_all = self._cfg.show_all_hostapis
            in_devs = list_devices("input", show_all_hostapis=show_all)
            out_devs = list_devices("output", show_all_hostapis=show_all)

            self._cmb_dev_in.clear()
            self._cmb_dev_in.addItems(in_devs)
            best_in = match_device_label(self._cfg.input_device, in_devs, "input", show_all)
            if best_in:
                self._cmb_dev_in.setCurrentText(best_in)
                self._cfg.input_device = best_in

            self._cmb_dev_out.clear()
            self._cmb_dev_out.addItems(out_devs)
            best_out = match_device_label(self._cfg.output_device, out_devs, "output", show_all)
            if best_out:
                self._cmb_dev_out.setCurrentText(best_out)
                self._cfg.output_device = best_out

            self._cmb_dev_mon.clear()
            self._cmb_dev_mon.addItem("(Off)", "")
            for lbl in out_devs:
                self._cmb_dev_mon.addItem(lbl, lbl)
            if self._cfg.monitor_device:
                best_mon = match_device_label(
                    self._cfg.monitor_device,
                    out_devs,
                    "output",
                    show_all,
                    fallback_first=False,
                )
                idx = self._cmb_dev_mon.findData(best_mon) if best_mon else 0
                self._cmb_dev_mon.setCurrentIndex(idx if idx >= 0 else 0)
                if not best_mon:
                    self._cfg.monitor_device = ""
            else:
                self._cmb_dev_mon.setCurrentIndex(0)
        finally:
            self._loading_ui = prev_loading

    def _refresh_models(self) -> None:
        prev_loading = self._loading_ui
        self._loading_ui = True
        try:
            self._models = discover_models()
            self._models_by_name = {m.name: m for m in self._models}

            self._cmb_gpt_model.clear()
            for m in self._models:
                tag = "preset" if m.is_preset else m.version
                self._cmb_gpt_model.addItem(f"{m.name} ({tag})", m.name)
            self._cmb_gpt_model.addItem("Custom (.ckpt / .pth)...", "custom")

            # Identify active model from tts_infer.yaml or saved config
            active_name = self._detect_active_model_name()
            idx = self._cmb_gpt_model.findData(active_name)
            if idx < 0:
                idx = self._cmb_gpt_model.findData("custom")
            self._cmb_gpt_model.setCurrentIndex(max(0, idx))
            self._cfg.gpt_model = self._cmb_gpt_model.currentData() or "custom"
            active_model = self._models_by_name.get(self._cfg.gpt_model)
            if active_model is not None:
                self._cfg.gpt_ckpt = active_model.ckpt
                self._cfg.gpt_pth = active_model.pth
            self._update_custom_model_panel()
            self._populate_companion_refs(self._cfg.gpt_model)
        finally:
            self._loading_ui = prev_loading

    def _detect_active_model_name(self) -> str:
        yaml_custom = read_custom_yaml_cfg()
        t2s = os.path.normcase(os.path.normpath(yaml_custom.get("t2s_weights_path", "")))
        vits = os.path.normcase(os.path.normpath(yaml_custom.get("vits_weights_path", "")))
        for m in self._models:
            mc = os.path.normcase(os.path.normpath(m.ckpt))
            mp = os.path.normcase(os.path.normpath(m.pth))
            if mc == t2s and mp == vits:
                return m.name
        if self._cfg.gpt_model in self._models_by_name:
            return self._cfg.gpt_model
        if self._models:
            return self._models[0].name
        return "custom"

    def _populate_companion_refs(self, model_name: str) -> None:
        self._cmb_ref_preset.clear()
        model = self._models_by_name.get(model_name)
        if not model or not model.ref_audios:
            self._cmb_ref_preset.addItem("(No companion .wav clips found)", None)
            self._cmb_ref_preset.setEnabled(False)
            return
        self._cmb_ref_preset.setEnabled(True)
        self._cmb_ref_preset.addItem(f"Select companion clip ({len(model.ref_audios)} found)...", None)
        for ref in model.ref_audios:
            label = f"[{ref.lang}] {ref.prompt_text}"
            self._cmb_ref_preset.addItem(label, ref)

    def _apply_config_to_ui(self) -> None:
        c = self._cfg

        self._set_combo_by_data(self._cmb_mode, c.mode)
        self._btn_ptt_rec.set_key_name(c.ptt_rec_key)
        self._btn_ptt_play.set_key_name(c.ptt_play_key)
        self._spn_ptt_preroll.setValue(c.ptt_preroll_ms)

        self._sld_vad_thresh.setValue(int(round(c.vad_threshold * 100)))
        self._lbl_vad_thresh.setText(f"{c.vad_threshold:.2f}")
        self._meter.set_threshold(c.vad_threshold)
        self._spn_vad_silence.setValue(c.vad_silence_ms)
        self._spn_vad_min.setValue(c.vad_min_speech_ms)
        self._spn_vad_max.setValue(c.vad_max_speech_s)
        self._spn_vad_preroll.setValue(c.vad_preroll_ms)

        self._sld_out_gain.setValue(int(round(c.output_gain * 100)))
        self._lbl_out_gain.setText(f"{int(round(c.output_gain * 100))}%")
        self._sld_mon_gain.setValue(int(round(c.monitor_gain * 100)))
        self._lbl_mon_gain.setText(f"{int(round(c.monitor_gain * 100))}%")
        self._chk_all_apis.setChecked(c.show_all_hostapis)
        self._chk_interrupt.setChecked(c.interrupt_on_new_tts)

        self._chk_auto_ptt.setChecked(c.auto_start_ptt)
        self._chk_auto_srv.setChecked(c.auto_start_gptsovits)
        self._chk_tray.setChecked(c.minimize_to_tray)

        # STT
        self._set_combo_by_data(self._cmb_stt_engine, c.stt_engine)
        self._set_combo_by_data(self._cmb_stt_lang, c.stt_language)
        self._cmb_whisper_model.setCurrentText(c.whisper_model)
        self._set_combo_by_data(self._cmb_whisper_dev, c.whisper_device)
        self._set_combo_by_data(self._cmb_whisper_ct, c.whisper_compute_type)
        self._spn_beam.setValue(c.whisper_beam_size)
        self._cmb_google_model.setCurrentText(c.google_model)
        self._edt_mimo_key.setText(c.mimo_api_key)
        self._edt_google_key.setText(c.google_api_key)

        # TTS
        self._set_combo_by_data(self._cmb_tts_engine, c.tts_engine)
        self._edt_ckpt.setText(c.gpt_ckpt)
        self._edt_pth.setText(c.gpt_pth)
        self._cmb_gpt_ver.setCurrentText(c.gpt_version)
        self._set_combo_by_data(self._cmb_gpt_dev, c.gpt_device)
        effective_half = c.gpt_is_half and c.gpt_device != "cpu"
        self._chk_gpt_half.setChecked(effective_half)
        self._chk_gpt_half.setEnabled(c.gpt_device != "cpu")
        self._edt_gpt_url.setText(c.gpt_url)

        self._edt_ref.setText(c.gpt_ref_audio)
        self._edt_prompt.setText(c.gpt_prompt_text)
        self._cmb_prompt_lang.setCurrentText(c.gpt_prompt_lang)
        self._cmb_text_lang.setCurrentText(c.gpt_text_lang)
        self._set_combo_by_data(self._cmb_stream_mode, c.gpt_streaming_mode)
        self._set_combo_by_data(self._cmb_split, c.gpt_text_split)
        self._spn_top_k.setValue(c.gpt_top_k)
        self._spn_top_p.setValue(c.gpt_top_p)
        self._spn_temp.setValue(c.gpt_temperature)
        self._spn_speed.setValue(c.gpt_speed_factor)
        self._spn_rep.setValue(c.gpt_repetition_penalty)

        self._sync_visibility()

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _sync_visibility(self) -> None:
        is_ptt = self._cfg.mode == "ptt"
        self._pnl_ptt.setVisible(is_ptt)
        self._pnl_vad.setVisible(not is_ptt)

        stt = self._cfg.stt_engine
        self._gb_whisper.setVisible(stt == "whisper")
        self._gb_google_stt.setVisible(stt in ("google_vad", "google_cloud"))

        tts = self._cfg.tts_engine
        is_gpt = tts == "gpt"
        self._pnl_gpt.setVisible(is_gpt)
        self._lbl_voice.setVisible(not is_gpt)
        self._cmb_voice.setVisible(not is_gpt)
        if not is_gpt:
            self._populate_voice_combo(tts)

        self._update_custom_model_panel()

    def _populate_voice_combo(self, engine: str) -> None:
        prev_loading = self._loading_ui
        self._loading_ui = True
        try:
            self._cmb_voice.clear()
            if engine == "edge":
                self._cmb_voice.addItems(EDGE_VOICES)
                self._cmb_voice.setCurrentText(self._cfg.edge_voice)
            elif engine == "google":
                self._cmb_voice.addItems(GOOGLE_VOICES)
                self._cmb_voice.setCurrentText(self._cfg.google_voice)
            elif engine == "mimo":
                self._cmb_voice.addItems(MIMO_VOICES)
                self._cmb_voice.setCurrentText(self._cfg.mimo_voice)
        finally:
            self._loading_ui = prev_loading

    def _update_custom_model_panel(self) -> None:
        is_custom = (self._cmb_gpt_model.currentData() == "custom")
        self._pnl_custom_model.setVisible(is_custom)

    # ── Control Event Handlers ───────────────────────────

    def _restart_pipeline_if_running(self) -> None:
        """Restart running STT pipeline cleanly so hardware/engine changes take effect immediately."""
        if not self._stt.is_running:
            return
        self._stt.stop()
        self._set_start_btn_stopped()
        self._start_pipeline()

    def _on_mode_changed(self) -> None:
        if self._loading_ui:
            return
        new_mode = self._cmb_mode.currentData()
        self._update_cfg(mode=new_mode)
        self._sync_visibility()
        self._restart_pipeline_if_running()

    def _on_input_device_changed(self, text: str) -> None:
        if self._loading_ui:
            return
        self._update_cfg(input_device=text)
        self._restart_pipeline_if_running()

    def _on_whisper_runtime_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_cfg(
            whisper_model=self._cmb_whisper_model.currentText(),
            whisper_device=self._cmb_whisper_dev.currentData(),
            whisper_compute_type=self._cmb_whisper_ct.currentData(),
        )
        if self._cfg.stt_engine == "whisper":
            self._restart_pipeline_if_running()

    def _on_vad_param_changed(self) -> None:
        if self._loading_ui:
            return
        thresh = self._sld_vad_thresh.value() / 100.0
        self._lbl_vad_thresh.setText(f"{thresh:.2f}")
        self._meter.set_threshold(thresh)
        self._update_cfg(
            vad_threshold=thresh,
            vad_silence_ms=self._spn_vad_silence.value(),
            vad_min_speech_ms=self._spn_vad_min.value(),
            vad_max_speech_s=self._spn_vad_max.value(),
            vad_preroll_ms=self._spn_vad_preroll.value(),
        )
        self._stt.update_vad_config(self._cfg)

    def _on_monitor_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_cfg(monitor_device=self._cmb_dev_mon.currentData() or "")

    def _on_gain_changed(self) -> None:
        if self._loading_ui:
            return
        og = self._sld_out_gain.value() / 100.0
        mg = self._sld_mon_gain.value() / 100.0
        self._lbl_out_gain.setText(f"{int(round(og * 100))}%")
        self._lbl_mon_gain.setText(f"{int(round(mg * 100))}%")
        self._update_cfg(output_gain=og, monitor_gain=mg)

    def _on_all_apis_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._update_cfg(show_all_hostapis=checked)
        self._refresh_audio_devices()

    def _on_stt_engine_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_cfg(stt_engine=self._cmb_stt_engine.currentData())
        self._sync_visibility()
        self._restart_pipeline_if_running()

    def _on_tts_engine_changed(self) -> None:
        if self._loading_ui:
            return
        self._update_cfg(tts_engine=self._cmb_tts_engine.currentData())
        self._sync_visibility()

    def _on_voice_changed(self, text: str) -> None:
        if self._loading_ui or not text:
            return
        self._cfg.set_active_voice(text.strip())
        self._save_timer.start()

    def _on_ptt_key_changed(self, target: str, new_key: str) -> None:
        if self._loading_ui:
            return
        is_rec = (target == "rec")
        btn = self._btn_ptt_rec if is_rec else self._btn_ptt_play
        prev_key = self._cfg.ptt_rec_key if is_rec else self._cfg.ptt_play_key
        other_key = self._cfg.ptt_play_key if is_rec else self._cfg.ptt_rec_key
        other_label = "Replay" if is_rec else "Record"

        try:
            new_vk = resolve_vk(new_key)
        except ValueError:
            btn.set_key_name(prev_key)
            self._append_app_log(f"Rejected invalid PTT key: '{new_key}'")
            return

        try:
            other_vk = resolve_vk(other_key)
        except ValueError:
            other_vk = None

        if other_vk is not None and new_vk == other_vk:
            btn.set_key_name(prev_key)
            msg = (
                f"PTT key conflict: [{new_key.upper()}] is already bound as the "
                f"{other_label} key — kept [{prev_key.upper()}]"
            )
            self._append_app_log(msg)
            self._flash_pipeline_warning(f"Key [{new_key.upper()}] already used")
            return

        if is_rec:
            self._update_cfg(ptt_rec_key=new_key)
        else:
            self._update_cfg(ptt_play_key=new_key)

    def _on_gpt_hw_changed(self) -> None:
        if self._loading_ui:
            return
        dev = self._cmb_gpt_dev.currentData() or "cuda"
        is_cpu = (dev == "cpu")
        half = False if is_cpu else self._chk_gpt_half.isChecked()
        prev_loading = self._loading_ui
        self._loading_ui = True
        try:
            self._chk_gpt_half.setEnabled(not is_cpu)
            if self._chk_gpt_half.isChecked() != half:
                self._chk_gpt_half.setChecked(half)
        finally:
            self._loading_ui = prev_loading
        self._update_cfg(gpt_device=dev, gpt_is_half=half)
        if self._last_health.running or self._gpt_mgr.is_process_alive():
            prec = "FP16" if half else "FP32"
            self._append_app_log(
                f"GPT-SoVITS runtime set to {dev.upper()} {prec} — click Restart to apply"
            )

    def _on_gpt_model_selected(self) -> None:
        if self._loading_ui:
            return
        name = self._cmb_gpt_model.currentData() or "custom"
        self._update_cfg(gpt_model=name)
        self._update_custom_model_panel()
        self._populate_companion_refs(name)

        if name == "custom":
            self._append_app_log("Select .ckpt and .pth files, then click Apply Custom Weights")
            return

        model = self._models_by_name.get(name)
        if not model:
            return

        self._edt_ckpt.setText(model.ckpt)
        self._edt_pth.setText(model.pth)
        self._update_cfg(gpt_ckpt=model.ckpt, gpt_pth=model.pth)

        # If current ref audio isn't from this model and companion clips exist, suggest the first
        if model.ref_audios:
            cur_ref_norm = os.path.normcase(os.path.normpath(self._cfg.gpt_ref_audio or ""))
            companion_norms = {os.path.normcase(os.path.normpath(r.path)) for r in model.ref_audios}
            if cur_ref_norm not in companion_norms:
                first = model.ref_audios[0]
                self._apply_ref_suggestion(first, prewarm=False)
                self._append_app_log(
                    f"Auto-selected companion ref audio: {os.path.basename(first.path)} ({first.lang})"
                )

        target_ver = self._cfg.gpt_version if self._cfg.gpt_version != "auto" else model.version
        self._apply_gptsovits_weights_async(model.ckpt, model.pth, target_ver)

    def _on_companion_ref_picked(self, index: int) -> None:
        ref = self._cmb_ref_preset.itemData(index)
        if ref is None:
            return
        self._apply_ref_suggestion(ref, prewarm=True)

    def _apply_ref_suggestion(self, ref, prewarm: bool = True) -> None:
        self._edt_ref.setText(ref.path)
        self._edt_prompt.setText(ref.prompt_text)
        self._cmb_prompt_lang.setCurrentText(ref.lang)
        self._update_cfg(
            gpt_ref_audio=ref.path,
            gpt_prompt_text=ref.prompt_text,
            gpt_prompt_lang=ref.lang,
        )
        if prewarm and self._last_health.running:
            self._prewarm_ref_async(ref.path)

    def _prewarm_ref_async(self, ref_path: str) -> None:
        if not ref_path or not os.path.isfile(ref_path) or self._closing:
            return
        url = self._cfg.gpt_url
        self._prewarmed_ref = ref_path

        def _pw() -> None:
            _, msg = prewarm_gptsovits_ref(url, ref_path)
            self._emit_safe(self._sig.app_log, msg)

        threading.Thread(target=_pw, name="GPT-Prewarm", daemon=True).start()

    def _browse_ckpt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select GPT .ckpt", "", "GPT Weights (*.ckpt)")
        if path:
            self._edt_ckpt.setText(path)
            self._update_cfg(gpt_ckpt=path)

    def _browse_pth(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select SoVITS .pth", "", "SoVITS Weights (*.pth)")
        if path:
            self._edt_pth.setText(path)
            detected = detect_sovits_version(path)
            if detected:
                self._cmb_gpt_ver.setCurrentText(detected)
            self._update_cfg(gpt_pth=path)

    def _browse_ref_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Audio", "", "Audio (*.wav *.flac *.ogg)"
        )
        if path:
            self._edt_ref.setText(path)
            stem = os.path.splitext(os.path.basename(path))[0].strip()
            if stem and not self._edt_prompt.text().strip():
                self._edt_prompt.setText(stem)
                self._cmb_prompt_lang.setCurrentText(guess_text_language(stem))
            self._update_cfg(gpt_ref_audio=path)
            if self._last_health.running:
                self._prewarm_ref_async(path)

    def _apply_custom_model(self) -> None:
        ckpt = self._edt_ckpt.text().strip()
        pth = self._edt_pth.text().strip()
        ver = self._cmb_gpt_ver.currentText()
        self._apply_gptsovits_weights_async(ckpt, pth, ver)

    def _set_server_controls_busy(self, busy: bool) -> None:
        self._busy_server_op = busy
        self._cmb_gpt_model.setEnabled(not busy)
        self._btn_apply_custom.setEnabled(not busy)
        self._btn_srv_quick.setEnabled(not busy)
        self._btn_gpt_restart.setEnabled(not busy)
        if busy:
            self._btn_gpt_start.setEnabled(False)
            self._btn_gpt_stop.setEnabled(False)
        else:
            self._refresh_server_buttons()

    def _refresh_server_buttons(self) -> None:
        if self._busy_server_op:
            return
        if self._last_health.running or self._gpt_mgr.is_process_alive():
            self._btn_srv_quick.setText("■ Server")
            self._btn_gpt_start.setEnabled(False)
            self._btn_gpt_stop.setEnabled(True)
        else:
            self._btn_srv_quick.setText("▶ Server")
            self._btn_gpt_start.setEnabled(self._gpt_mgr.is_env_available)
            self._btn_gpt_stop.setEnabled(False)

    def _apply_gptsovits_weights_async(self, ckpt: str, pth: str, version: str) -> None:
        if self._busy_server_op:
            self._append_app_log("Server operation already in progress, please wait...")
            return
        self._set_server_controls_busy(True)
        url = self._cfg.gpt_url
        dev = self._cfg.gpt_device
        is_half = self._cfg.gpt_is_half
        ref_audio = self._cfg.gpt_ref_audio
        prev_health = self._last_health
        was_booting = (not prev_health.running) and self._gpt_mgr.is_process_alive()
        if was_booting:
            self._prewarmed_ref = ""
            self._pill_server.set_state("loading", "GPT-SoVITS: Restarting...")

        def _worker() -> None:
            ok, msg, resolved_ver = write_tts_infer_config(
                ckpt_path=ckpt,
                pth_path=pth,
                version=version,
                device=dev,
                is_half=is_half,
            )
            self._emit_safe(self._sig.app_log, msg)
            if not ok:
                self._emit_safe(self._sig.server_action_done, "")
                return

            if not prev_health.running:
                if was_booting or self._gpt_mgr.is_process_alive():
                    self._emit_safe(
                        self._sig.app_log,
                        "GPT-SoVITS is still starting — restarting with new model config...",
                    )
                    _, rmsg = self._gpt_mgr.restart(url)
                    self._emit_safe(self._sig.app_log, rmsg)
                    self._emit_safe(self._sig.server_action_done, "restarted")
                else:
                    self._emit_safe(
                        self._sig.app_log,
                        "Saved — will load automatically on next GPT-SoVITS Start",
                    )
                    self._emit_safe(self._sig.server_action_done, "")
                return

            same_ver = bool(prev_health.version) and (prev_health.version == resolved_ver)
            prev_is_cuda = "cuda" in (prev_health.device or "").lower()
            want_cuda = (dev == "cuda")
            same_hw = (prev_is_cuda == want_cuda) and (prev_health.is_half == (is_half and want_cuda))

            if same_ver and same_hw:
                self._emit_safe(self._sig.app_log, f"Hot-swapping weights ({resolved_ver})...")
                swap_ok, swap_msg = set_gptsovits_weights(url, ckpt, pth)
                self._emit_safe(self._sig.app_log, swap_msg)
                prewarmed = False
                if swap_ok and ref_audio and os.path.isfile(ref_audio):
                    pw_ok, pw_msg = prewarm_gptsovits_ref(url, ref_audio)
                    self._emit_safe(self._sig.app_log, pw_msg)
                    prewarmed = pw_ok
                if prewarmed:
                    action = f"prewarmed:{ref_audio}"
                elif swap_ok:
                    action = "weights_swapped"
                else:
                    action = ""
                self._emit_safe(self._sig.server_action_done, action)
            else:
                self._emit_safe(
                    self._sig.app_log,
                    f"Runtime changed ({prev_health.version or '?'}/{prev_health.device or '?'} → "
                    f"{resolved_ver}/{dev}): restarting GPT-SoVITS...",
                )
                ok_restart, rmsg = self._gpt_mgr.restart(url)
                self._emit_safe(self._sig.app_log, rmsg)
                host, _ = parse_url_host_port(url)
                self._emit_safe(
                    self._sig.server_action_done,
                    "restarted" if (ok_restart or is_local_host(host)) else "",
                )

        threading.Thread(target=_worker, name="GPT-WeightSwap", daemon=True).start()

    # ── Pipeline & Server Controls ───────────────────────

    def _set_start_btn_running(self) -> None:
        self._btn_start_stop.setText("■ Stop")
        self._btn_start_stop.setObjectName("DangerBtn")
        self._restyle(self._btn_start_stop)

    def _set_start_btn_stopped(self) -> None:
        self._btn_start_stop.setText("▶ Start")
        self._btn_start_stop.setObjectName("SuccessBtn")
        self._restyle(self._btn_start_stop)

    def _toggle_pipeline(self) -> None:
        if self._stt.is_running:
            self._stop_pipeline()
        else:
            self._start_pipeline()

    def _start_pipeline(self) -> None:
        ok_stt, err_stt = validate_stt_config(self._cfg)
        if not ok_stt:
            self._set_start_btn_stopped()
            self._set_pipeline_pill("error", "Config Error")
            self._append_app_log(f"ERROR: {err_stt}")
            QMessageBox.warning(self, "STT Configuration Error", err_stt)
            return

        ok_tts, err_tts = validate_tts_config(self._cfg)
        if not ok_tts:
            self._set_start_btn_stopped()
            self._set_pipeline_pill("error", "Config Error")
            self._append_app_log(f"ERROR: {err_tts}")
            QMessageBox.warning(self, "TTS Configuration Error", err_tts)
            return

        if self._cfg.tts_engine == "gpt" and not self._last_health.running:
            self._append_app_log("Note: GPT-SoVITS server is offline — click ▶ Server before speaking")

        self._persist_config()
        ok, msg = self._stt.start(self._cfg)
        self._append_app_log(msg)
        if ok:
            self._set_start_btn_running()
        else:
            self._set_start_btn_stopped()

    def _stop_pipeline(self) -> None:
        self._stt.stop()
        self._tts.stop_playback()
        self._set_start_btn_stopped()

    def _on_stop_audio(self) -> None:
        self._tts.stop_playback()
        self._append_app_log("Audio playback interrupted")

    def _on_quick_speak(self) -> None:
        text = self._edt_quick.text().strip()
        if not text:
            return
        ok, err = validate_tts_config(self._cfg)
        if not ok:
            QMessageBox.warning(self, "TTS Configuration Error", err)
            return
        self._edt_quick.clear()
        self._append_app_log(f"Quick Speak: {text}")
        self._tts.speak(
            text,
            self._cfg,
            stt_ms=0.0,
            server_version=self._last_health.version,
        )

    def _toggle_gptsovits(self) -> None:
        if self._last_health.running or self._gpt_mgr.is_process_alive():
            self._stop_gptsovits()
        else:
            self._start_gptsovits()

    def _start_gptsovits(self) -> None:
        if self._busy_server_op:
            return
        self._set_server_controls_busy(True)
        self._prewarmed_ref = ""
        self._pill_server.set_state("loading", "GPT-SoVITS: Starting...")
        url = self._cfg.gpt_url

        ckpt = self._cfg.gpt_ckpt
        pth = self._cfg.gpt_pth
        ver = self._cfg.gpt_version
        dev = self._cfg.gpt_device
        is_half = self._cfg.gpt_is_half

        def _worker() -> None:
            if ckpt and pth:
                ok_cfg, cfg_msg, _ = write_tts_infer_config(
                    ckpt, pth, ver, device=dev, is_half=is_half
                )
                if not ok_cfg:
                    self._emit_safe(self._sig.app_log, cfg_msg)
            _, msg = self._gpt_mgr.start(url)
            self._emit_safe(self._sig.app_log, msg)
            self._emit_safe(self._sig.server_action_done, "")

        threading.Thread(target=_worker, name="GPT-Start", daemon=True).start()

    def _stop_gptsovits(self) -> None:
        if self._busy_server_op:
            return
        self._set_server_controls_busy(True)
        self._prewarmed_ref = ""
        url = self._cfg.gpt_url

        def _worker() -> None:
            msg = self._gpt_mgr.stop(url)
            self._emit_safe(self._sig.app_log, msg)
            self._emit_safe(self._sig.server_action_done, "stopped")

        threading.Thread(target=_worker, name="GPT-Stop", daemon=True).start()

    def _restart_gptsovits(self) -> None:
        if self._busy_server_op:
            return
        self._set_server_controls_busy(True)
        self._prewarmed_ref = ""
        self._last_health = ServerHealth(running=False, label="Restarting...")
        self._pill_server.set_state("loading", "GPT-SoVITS: Restarting...")
        url = self._cfg.gpt_url
        ckpt, pth, ver = self._cfg.gpt_ckpt, self._cfg.gpt_pth, self._cfg.gpt_version
        dev, is_half = self._cfg.gpt_device, self._cfg.gpt_is_half

        def _worker() -> None:
            if ckpt and pth:
                ok_cfg, cfg_msg, _ = write_tts_infer_config(
                    ckpt, pth, ver, device=dev, is_half=is_half
                )
                if not ok_cfg:
                    self._emit_safe(self._sig.app_log, cfg_msg)
            _, msg = self._gpt_mgr.restart(url)
            self._emit_safe(self._sig.app_log, msg)
            self._emit_safe(self._sig.server_action_done, "restarted")

        threading.Thread(target=_worker, name="GPT-Restart", daemon=True).start()

    def _on_server_action_done(self, action: str) -> None:
        if action == "restarted":
            self._prewarmed_ref = ""
            self._last_health = ServerHealth(running=False, label="Loading...")
        elif action == "stopped":
            self._prewarmed_ref = ""
            self._last_health = ServerHealth(running=False, label="Offline")
        elif action == "weights_swapped":
            self._prewarmed_ref = ""
        elif action.startswith("prewarmed:"):
            self._prewarmed_ref = action[len("prewarmed:") :]
        if not self._last_health.running:
            if self._gpt_mgr.is_process_alive():
                self._pill_server.set_state("loading", "GPT-SoVITS: Loading...")
            else:
                self._pill_server.set_state("offline", "GPT-SoVITS: Offline")
        self._set_server_controls_busy(False)

    def _health_poll_loop(self) -> None:
        import requests

        sess = requests.Session()
        try:
            while not self._health_stop.is_set() and not self._closing:
                health = check_gptsovits_health(self._cfg.gpt_url, session=sess)
                self._emit_safe(self._sig.srv_health, health)
                self._health_stop.wait(2.5)
        finally:
            sess.close()

    def _run_startup_automations(self) -> None:
        if self._closing:
            return
        if self._cfg.auto_start_gptsovits and self._gpt_mgr.is_env_available:
            self._start_gptsovits()
        if self._cfg.auto_start_ptt and self._cfg.mode == "ptt":
            self._start_pipeline()

    # ── Signal Handlers (Qt Main Thread) ─────────────────

    def _on_stt_text(self, text: str, stt_ms: float) -> None:
        self._append_app_log(f"STT ({stt_ms:.0f}ms): {text}")
        self._lbl_telemetry.setText(f"STT {stt_ms:.0f}ms · TTS ...")
        self._tts.speak(
            text,
            self._cfg,
            stt_ms=stt_ms,
            server_version=self._last_health.version,
        )

    def _set_pipeline_pill(self, state: str, message: str) -> None:
        self._pill_seq += 1
        self._pill_state = state
        self._pill_pipeline.set_state(state, message or state.title())

    def _flash_pipeline_warning(self, message: str, duration_ms: int = 2500) -> None:
        self._set_pipeline_pill("error", message)
        seq = self._pill_seq
        QTimer.singleShot(duration_ms, lambda s=seq: self._restore_pipeline_pill(s))

    def _restore_pipeline_pill(self, expected_seq: int) -> None:
        if self._closing or self._pill_seq != expected_seq:
            return
        prev_state, prev_msg = self._last_stt_status
        if self._tts_speaking and prev_state in ("listening", "idle"):
            self._set_pipeline_pill("speaking", self._last_tts_msg or "Speaking...")
        else:
            self._set_pipeline_pill(prev_state, prev_msg or prev_state.title())

    def _on_stt_status(self, state: str, message: str) -> None:
        self._last_stt_status = (state, message)
        if state == "listening" and self._tts_speaking:
            if self._pill_state != "speaking":
                self._set_pipeline_pill("speaking", self._last_tts_msg or "Speaking...")
        else:
            self._set_pipeline_pill(state, message or state.title())
        if state == "error" or (state == "idle" and not self._stt.is_running):
            self._set_start_btn_stopped()

    def _on_tts_status(self, state: str, message: str) -> None:
        if state == "speaking":
            self._tts_speaking = True
            self._last_tts_msg = message or "Speaking..."
            if self._last_stt_status[0] not in ("recording", "error"):
                self._set_pipeline_pill("speaking", self._last_tts_msg)
        elif state == "done":
            self._tts_speaking = False
            self._last_tts_msg = ""
            prev_state, prev_msg = self._last_stt_status
            self._set_pipeline_pill(prev_state, prev_msg or prev_state.title())

    def _on_audio_level(self, rms: float, vad_prob: float) -> None:
        self._meter.update_levels(rms, vad_prob)

    def _on_srv_health(self, health: ServerHealth) -> None:
        if self._busy_server_op:
            return
        was_running = self._last_health.running
        self._last_health = health
        if health.running:
            self._pill_server.set_state("online", f"GPT-SoVITS: {health.label}")
            # Auto-prewarm reference audio once whenever server transitions Online
            if (
                not was_running
                and self._cfg.gpt_ref_audio
                and self._cfg.gpt_ref_audio != self._prewarmed_ref
                and os.path.isfile(self._cfg.gpt_ref_audio)
            ):
                self._prewarm_ref_async(self._cfg.gpt_ref_audio)
        elif self._gpt_mgr.is_process_alive():
            self._pill_server.set_state("loading", "GPT-SoVITS: Loading...")
        else:
            self._pill_server.set_state("offline", "GPT-SoVITS: Offline")
            self._prewarmed_ref = ""
        self._refresh_server_buttons()

    def _on_replay_hotkey(self) -> None:
        self._tts.replay_latest(self._cfg)

    def _on_tts_utterance(self, rec: UtteranceRecord) -> None:
        total_e2e = rec.stt_ms + rec.first_chunk_ms
        if rec.stt_ms > 0:
            self._lbl_telemetry.setText(
                f"STT {rec.stt_ms:.0f}ms · 1st {rec.first_chunk_ms:.0f}ms · E2E {total_e2e:.0f}ms"
            )
        else:
            self._lbl_telemetry.setText(
                f"Quick · 1st {rec.first_chunk_ms:.0f}ms · Total {rec.total_ms:.0f}ms"
            )
        self._add_history_item(rec)

    def _add_history_item(self, rec: UtteranceRecord) -> None:
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, rec.id)

        row = QWidget()
        row.setStyleSheet("background: transparent;")
        rlay = QHBoxLayout(row)
        rlay.setContentsMargins(8, 6, 8, 6)
        rlay.setSpacing(8)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)

        lbl_text = QLabel(rec.text)
        lbl_text.setWordWrap(True)
        lbl_text.setStyleSheet("color: #f8fafc; font-size: 13px; font-weight: 500;")

        dur_s = rec.samples.size / rec.sample_rate if rec.sample_rate else 0.0
        meta_parts = [rec.timestamp, rec.engine.upper(), f"{dur_s:.1f}s"]
        if rec.stt_ms > 0:
            meta_parts.append(f"STT {rec.stt_ms:.0f}ms")
        meta_parts.append(f"TTS 1st {rec.first_chunk_ms:.0f}ms")
        lbl_meta = QLabel(" · ".join(meta_parts))
        lbl_meta.setObjectName("Muted")

        text_col.addWidget(lbl_text)
        text_col.addWidget(lbl_meta)
        rlay.addLayout(text_col, 1)

        btn_play = QPushButton("▶")
        btn_play.setToolTip("Replay cached audio immediately")
        btn_play.setMaximumWidth(34)
        btn_play.clicked.connect(lambda _=False, rid=rec.id: self._tts.replay_record(rid, self._cfg))

        btn_copy = QPushButton("Copy")
        btn_copy.setMaximumWidth(54)
        btn_copy.clicked.connect(
            lambda _=False, txt=rec.text: QApplication.clipboard().setText(txt)
        )

        rlay.addWidget(btn_play)
        rlay.addWidget(btn_copy)

        item.setSizeHint(row.sizeHint())
        self._lst_history.insertItem(0, item)
        self._lst_history.setItemWidget(item, row)

        # Keep UI list bounded to match controller ring buffer
        while self._lst_history.count() > 50:
            self._lst_history.takeItem(self._lst_history.count() - 1)

    def _on_history_double_click(self, item: QListWidgetItem) -> None:
        rid = item.data(Qt.ItemDataRole.UserRole)
        if rid is not None:
            self._tts.replay_record(int(rid), self._cfg)

    def _clear_history(self) -> None:
        self._lst_history.clear()
        self._tts.clear_history()

    def _append_app_log(self, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._txt_app_log.appendPlainText(f"[{ts}] {msg}")

    def _append_gpt_log(self, msg: str) -> None:
        self._txt_gpt_log.appendPlainText(msg)

    def _on_reset_config(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset Configuration",
            "Reset all STTTS settings to defaults? (API keys will be cleared.)",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if self._stt.is_running:
            self._stop_pipeline()
        self._loading_ui = True
        try:
            self._cfg = reset_config()
            if not self._cfg.gpt_ref_audio:
                self._cfg.gpt_ref_audio = get_default_ref_audio()
            self._refresh_audio_devices()
            self._refresh_models()
            self._apply_config_to_ui()
        finally:
            self._loading_ui = False
        self._append_app_log("Configuration reset to defaults")

    @staticmethod
    def _restyle(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ── Shutdown & Tray Handling ─────────────────────────

    def _quit_completely(self) -> None:
        self._force_quit = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._cfg.minimize_to_tray and not self._force_quit and self._tray is not None:
            self.hide()
            self._tray.showMessage(
                "STTTS Studio",
                "Still running in the system tray. Right-click tray icon to Quit.",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )
            event.ignore()
            return

        self._closing = True
        self._save_timer.stop()
        self._persist_config()
        self._health_stop.set()
        if self._health_thread.is_alive():
            self._health_thread.join(timeout=1.0)
        self._stt.stop()
        self._tts.shutdown()
        WHISPER_CACHE.release()
        self._gpt_mgr.cleanup()
        if self._tray is not None:
            self._tray.hide()
        event.accept()


def run_app() -> int:
    """Launch the STTTS PySide6 application."""
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("STTTS Studio")
    app.setStyleSheet(DARK_QSS)

    win = MainWindow()
    win.show()
    return app.exec()
