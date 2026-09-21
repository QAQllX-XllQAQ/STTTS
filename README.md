# STTTS

Speech-to-Text → Text-to-Speech 实时语音转换工具。macOS 桌面 GUI。

## 快速开始

```bash
bash auto_install.sh      # 一键安装：GPT-SoVITS + Python 依赖 + Whisper 模型
bash 启动GUI.command       # 或直接在访达里双击「启动GUI.command」
```

已经有环境时：

```bash
pip3 install -r requirements.txt
python3 gui.py
```

## 推荐使用 Push-to-Talk 模式

> **推荐 PTT 模式**：按住按键录音、松开立即识别并朗读。响应快、误触少，其他 App 全屏/游戏时也能用。
>
> Continuous（VAD）模式当前优化不足：语音活动检测灵敏度调参困难，容易漏句或误触发，
> 且 Whisper 实时转录在长句场景下延迟较高。后续版本会改进。

### macOS 权限（PTT / 全局热键必需）

PTT 与 CLI 的 F1/F3 热键都依赖全局键盘监听，首次使用前需要授权：

1. 打开 **系统设置 → 隐私与安全性 → 辅助功能**
2. 打开运行 STTTS 的终端 App（Terminal / iTerm / ghostty）的开关
3. **重启 STTTS**（授权对已在运行的进程不生效）

未授权时 GUI 日志会打印 `Accessibility permission not granted`，按键不会被检测到。
把 CapsLock 设为录音键时，macOS 仍会照常切换大小写（系统限制，无法屏蔽）。

## 功能

| 功能 | 选项 |
|---|---|
| **STT** | Whisper（本地）/ Google Cloud STT（本地VAD / 全云端）/ Xiaomi MiMo ASR |
| **TTS** | GPT-SoVITS / Edge-TTS / Google TTS / MiMo TTS |
| **模式** | **Push-to-Talk（推荐）** / Continuous (VAD) |
| **音频输出** | 任意输出设备（耳机、扬声器、BlackHole 等） |
| **GPT-SoVITS** | GUI 内一键启动/停止、模型预设切换、自定义 .ckpt / .pth |
| **GPT-SoVITS 参数** | top_k / top_p / temperature / speed / repetition_penalty / 切分方式 |
| **语言** | 中文 / 英文 / 日文（参考音频与合成文本分别设置） |

PTT 快捷键：按住 **Record key** 录音，松开自动识别；按 **Play key** 重放上一句语音。

## CLI 模式

```bash
python3 STTTS.py --stt whisper --tts edge
python3 STTTS.py --help
```

## 安装 GPT-SoVITS（可选）

```bash
bash auto_install.sh
```

脚本会克隆 GPT-SoVITS、建好 `GPTSoVits` conda 环境、下载 v2 底模（约 3.5GB），
并把本项目依赖装进 `venv/`。安装完成后在 GUI 里点 **▶ GPT-SoVITS** 启动服务。

## 目录结构

```
STTTS/
├── gui.py                 # 桌面 GUI（推荐）
├── STTTS.py               # 命令行版
├── sttts/                 # 核心模块包
│   ├── __init__.py
│   ├── audio.py           # 音频工具（设备列表、播放、PCM/WAV）
│   ├── config.py          # 配置管理（config.json）
│   ├── tts.py             # TTS 引擎（GPT-SoVITS / Edge / Google / MiMo）
│   └── stt.py             # STT 引擎（Whisper / Google / MiMo / PTT）
├── 启动GUI.command        # 双击启动
├── auto_install.sh        # 一键安装 GPT-SoVITS + 依赖
├── requirements.txt       # Python 依赖
├── RealtimeSTT/           # 语音识别库（vendored）
└── README.md
```

Whisper 在 Apple Silicon 上走 RealtimeSTT（Torch MPS）；PTT 模式使用 faster-whisper（CPU int8，macOS 无 CUDA）。
