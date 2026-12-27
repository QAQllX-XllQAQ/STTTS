# STTTS Studio

实时 Speech-to-Text → Text-to-Speech Windows 桌面语音转换工具，基于 **PySide6 (Qt 6)** + **Silero VAD v6 (ONNX)** + **faster-whisper GPU** + **GPT-SoVITS 流式推理**。

## 快速开始

```bash
pip install -r requirements.txt
python gui.py
```

或直接双击 `启动GUI.bat`（自动以管理员权限静默启动，避免高权限游戏触发 Windows UIPI 拦截全局 PTT 按键）。

## 核心特性

| 模块 | 能力 |
|---|---|
| **桌面引擎** | **PySide6 (Qt 6)** 暗色现代界面，全异步事件驱动（零卡顿）、实时 60fps 麦克风 dB + Silero VAD 电平表、系统托盘、延迟遥测 |
| **STT** | **Whisper**（本地 `faster-whisper` GPU 缓存复用）/ **Xiaomi MiMo ASR** / **Google Cloud STT**（本地 Silero VAD 或 2s 云端分块），支持多语种 |
| **模式** | **Push-to-Talk**（支持键盘任意键含 CapsLock/NumLock/`` ` `` 与鼠标侧键 Mouse4/5，自带预录防吞首字、防误触门控）/ **Continuous**（单进程 Silero VAD v6 ONNX，实时滑块调参） |
| **TTS** | **GPT-SoVITS**（CUDA FP16 + 4 档实时流式播放 + 权重热切换 + 配套参考音频自动识别）/ **Edge-TTS** / **Google Cloud TTS** / **MiMo TTS** |
| **音频路由** | 统一 `sounddevice` 引擎（自动采样率适配与重采样）、主输出 + 可选本地监听双路同步输出、软件音量增益与防削波、随时打断播放、纯内存历史记录一键重放 |
| **快捷朗读** | 顶部 Quick Speak 输入框，随时输入文字回车即播 |

## 目录结构

```
STTTS/
├── gui.py                 # 启动入口（PySide6）
├── 启动GUI.bat             # 双击静默启动
├── auto_install.bat       # GPT-SoVITS 环境安装脚本
├── requirements.txt       # Python 依赖
├── sttts/
│   ├── config.py          # 类型化配置、原子持久化与旧版配置自动迁移
│   ├── audio.py           # 统一 sounddevice 采集/流式播放/双路监听/自动重采样
│   ├── vad.py             # Silero VAD v6 ONNX 流式语音端点检测
│   ├── hotkeys.py         # Win32 全局按键解析与非阻塞轮询（含鼠标侧键）
│   ├── gptsovits.py       # GPT-SoVITS 进程托管（Job Object）、二进制版本识别、模型与参考音频扫描
│   ├── stt.py             # STT 流水线与 Whisper 模型缓存
│   ├── tts.py             # 流式 GPT-SoVITS / 内存解码 Edge/Google/MiMo 与历史缓存
│   └── ui/                # PySide6 Studio GUI（主题、自定义控件、主窗口）
└── tests/                 # 自动化单元测试与集成测试
```

## 运行测试

```bash
python -m pytest tests -v
```
