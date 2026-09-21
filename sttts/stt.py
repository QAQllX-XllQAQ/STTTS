"""STT engines: Whisper, Google Cloud STT, Xiaomi MiMo ASR, Push-to-Talk."""

import base64
import collections
import json
import threading
import time

import numpy as np
import pyaudio
import requests
import webrtcvad

from .audio import pcm_to_wav


# ── Whisper (RealtimeSTT) ────────────────────────────────

def stt_whisper(dev_idx, stop_event, on_text, log_fn, model='small'):
    """Continuous STT using RealtimeSTT (Whisper-based)."""
    from RealtimeSTT import AudioToTextRecorder

    log_fn(f"Loading Whisper STT (model={model})...")
    rec = AudioToTextRecorder(
        model=model, realtime_model_type=model,
        input_device_index=dev_idx,
        spinner=False,
        on_realtime_transcription_stabilized=lambda t: log_fn(f"⇒ {t}") if t else None,
        silero_sensitivity=0.5,
        webrtc_sensitivity=2,
        post_speech_silence_duration=0.4,
        pre_recording_buffer_duration=0.5,
        min_length_of_recording=0.3,
        min_gap_between_recordings=0.05,
        realtime_processing_pause=0.05,
    )
    log_fn("Whisper STT ready (real-time mode)")
    try:
        while not stop_event.is_set():
            text = rec.text()
            if text and not stop_event.is_set():
                on_text(text)
    finally:
        try:
            rec.shutdown()
        except Exception:
            pass


# ── Google Cloud STT (local VAD) ─────────────────────────

def stt_google_vad(dev_idx, api_key, stop_event, on_text, log_fn, model='default'):
    """Local VAD + Google Cloud REST API."""
    RATE, CHUNK, VAD_MODE = 16000, 480, 1

    p = pyaudio.PyAudio()
    try:
        stream = p.open(
            format=pyaudio.paInt16, channels=1, rate=RATE,
            input=True, input_device_index=dev_idx,
            frames_per_buffer=CHUNK,
        )
    except Exception as e:
        log_fn(f"Failed to open audio stream: {e}")
        p.terminate()
        return

    vad = webrtcvad.Vad(VAD_MODE)
    log_fn(f"Google STT ready (local VAD, model={model})")

    PRE_BUFFER_FRAMES = int(RATE / CHUNK * 0.5)
    ring_buffer = collections.deque(maxlen=PRE_BUFFER_FRAMES)
    url = f'https://speech.googleapis.com/v1/speech:recognize?key={api_key}'

    try:
        while not stop_event.is_set():
            frames, triggered, silence = [], False, 0
            MAX_SILENCE = int(RATE / CHUNK * 0.5)

            while not stop_event.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                except Exception:
                    continue
                ring_buffer.append(data)
                if vad.is_speech(data, RATE):
                    if not triggered:
                        triggered = True
                        frames.extend(ring_buffer)
                    frames.append(data)
                    silence = 0
                elif triggered:
                    frames.append(data)
                    silence += 1
                    if silence > MAX_SILENCE:
                        break

            if not frames or stop_event.is_set():
                continue

            config = {
                'encoding': 'LINEAR16', 'sampleRateHertz': RATE,
                'languageCode': 'zh-CN', 'useEnhanced': True,
            }
            if model and model != 'default':
                config['model'] = model
            body = {
                'config': config,
                'audio': {'content': _b64encode(b''.join(frames))},
            }

            try:
                resp = requests.post(url, json=body, timeout=15)
                if (resp.status_code == 400
                        and 'not supported for language' in resp.text
                        and model != 'default'):
                    log_fn(f"Model '{model}' unsupported for zh-CN, retrying with default")
                    config.pop('model', None)
                    resp = requests.post(url, json={**body, 'config': config}, timeout=15)

                if resp.status_code == 200:
                    results = resp.json().get('results')
                    if results:
                        text = results[0]['alternatives'][0]['transcript']
                        if text and not stop_event.is_set():
                            on_text(text)
                            ring_buffer.clear()
                else:
                    log_fn(f"Google STT error {resp.status_code}: {resp.text[:200]}")
            except requests.RequestException as e:
                log_fn(f"Google STT error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


# ── Google Cloud STT (full cloud VAD) ────────────────────

def stt_google_cloud(dev_idx, api_key, stop_event, on_text, log_fn, model='default'):
    """Cloud VAD mode: sends fixed 2-second chunks, lets Google handle VAD."""
    RATE, CHUNK_DURATION = 16000, 2.0
    CHUNK_SIZE = int(RATE * CHUNK_DURATION)

    p = pyaudio.PyAudio()
    try:
        stream = p.open(
            format=pyaudio.paInt16, channels=1, rate=RATE,
            input=True, input_device_index=dev_idx,
            frames_per_buffer=1024,
        )
    except Exception as e:
        log_fn(f"Failed to open audio stream: {e}")
        p.terminate()
        return

    log_fn(f"Google STT ready (cloud VAD, model={model})")
    buffer, bytes_read, last_text = [], 0, ''
    url = f'https://speech.googleapis.com/v1/speech:recognize?key={api_key}'

    try:
        while not stop_event.is_set():
            try:
                data = stream.read(1024, exception_on_overflow=False)
            except Exception:
                continue
            buffer.append(data)
            bytes_read += len(data)

            if bytes_read >= CHUNK_SIZE * 2:
                audio_bytes = b''.join(buffer)
                buffer, bytes_read = [], 0

                config = {
                    'encoding': 'LINEAR16', 'sampleRateHertz': RATE,
                    'languageCode': 'zh-CN',
                    'enableAutomaticPunctuation': True, 'useEnhanced': True,
                }
                if model and model != 'default':
                    config['model'] = model
                body = {
                    'config': config,
                    'audio': {'content': _b64encode(audio_bytes)},
                }

                try:
                    resp = requests.post(url, json=body, timeout=15)
                    if (resp.status_code == 400
                            and 'not supported for language' in resp.text
                            and model != 'default'):
                        log_fn(f"Model '{model}' unsupported for zh-CN, retrying with default")
                        config.pop('model', None)
                        resp = requests.post(url, json={**body, 'config': config}, timeout=15)

                    if resp.status_code == 200:
                        results = resp.json().get('results')
                        if results:
                            text = results[0]['alternatives'][0]['transcript']
                            if text and text != last_text and not stop_event.is_set():
                                last_text = text
                                on_text(text)
                    else:
                        log_fn(f"Google STT error {resp.status_code}: {resp.text[:200]}")
                except requests.RequestException as e:
                    log_fn(f"Google STT error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


# ── Xiaomi MiMo ASR ──────────────────────────────────────

def stt_mimo(dev_idx, api_key, language, stop_event, on_text, log_fn):
    """Xiaomi MiMo ASR: local VAD + MiMo streaming API."""
    RATE, CHUNK, VAD_MODE = 16000, 480, 1

    p = pyaudio.PyAudio()
    try:
        stream = p.open(
            format=pyaudio.paInt16, channels=1, rate=RATE,
            input=True, input_device_index=dev_idx,
            frames_per_buffer=CHUNK,
        )
    except Exception as e:
        log_fn(f"Failed to open audio stream: {e}")
        p.terminate()
        return

    vad = webrtcvad.Vad(VAD_MODE)
    log_fn(f"MiMo ASR ready (language={language})")

    PRE_BUFFER_FRAMES = int(RATE / CHUNK * 0.5)
    ring_buffer = collections.deque(maxlen=PRE_BUFFER_FRAMES)

    try:
        while not stop_event.is_set():
            frames, triggered, silence = [], False, 0
            MAX_SILENCE = int(RATE / CHUNK * 0.5)

            while not stop_event.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                except Exception:
                    continue
                ring_buffer.append(data)
                if vad.is_speech(data, RATE):
                    if not triggered:
                        triggered = True
                        frames.extend(ring_buffer)
                    frames.append(data)
                    silence = 0
                elif triggered:
                    frames.append(data)
                    silence += 1
                    if silence > MAX_SILENCE:
                        break

            if not frames or stop_event.is_set():
                continue

            audio_b64 = _b64encode(pcm_to_wav(b''.join(frames)))
            body = {
                "model": "mimo-v2.5-asr",
                "messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {
                        "data": f"data:audio/wav;base64,{audio_b64}"}}
                ]}],
                "asr_options": {"language": language},
                "stream": True,
            }

            try:
                resp = requests.post(
                    "https://api.xiaomimimo.com/v1/chat/completions",
                    json=body, timeout=30, stream=True,
                    headers={"api-key": api_key, "Content-Type": "application/json"},
                )
                if resp.status_code == 200:
                    full_text = ""
                    for line in resp.iter_lines(decode_unicode=False):
                        if stop_event.is_set():
                            break
                        if line:
                            line = line.decode('utf-8')
                        if line and line.startswith("data: "):
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                delta = chunk.get("choices", [{}])[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    full_text += content
                                    log_fn(f"⇒ {full_text}")
                            except (json.JSONDecodeError, IndexError, KeyError):
                                pass
                    if full_text and not stop_event.is_set():
                        on_text(full_text)
                        ring_buffer.clear()
                else:
                    log_fn(f"MiMo ASR error {resp.status_code}: {resp.text[:200]}")
            except requests.RequestException as e:
                log_fn(f"MiMo ASR error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


# ── Push-to-Talk ─────────────────────────────────────────

# macOS has no RegisterHotKey equivalent: global key state is observed with a
# Quartz event tap (pynput), which requires Accessibility permission for the
# host app — System Settings → Privacy & Security → Accessibility.

# User key name → accepted pynput key ids. pynput reports left-hand modifiers
# under the bare name (Key.alt_l.name == 'alt'), right-hand with the _r suffix.
_NAMED_KEYS = {
    'space': ('space',),
    'enter': ('enter',), 'return': ('enter',),
    'tab': ('tab',),
    'esc': ('esc',), 'escape': ('esc',),
    'backspace': ('backspace',), 'delete': ('delete',),
    'home': ('home',), 'end': ('end',),
    'pageup': ('page_up',), 'pagedown': ('page_down',),
    'up': ('up',), 'down': ('down',), 'left': ('left',), 'right': ('right',),
    'capslock': ('caps_lock',),
    'shift': ('shift',), 'lshift': ('shift',), 'rshift': ('shift_r',),
    'ctrl': ('ctrl',), 'control': ('ctrl',), 'lctrl': ('ctrl',), 'rctrl': ('ctrl_r',),
    'alt': ('alt',), 'option': ('alt',), 'lalt': ('alt',), 'ralt': ('alt_r',),
    'cmd': ('cmd',), 'command': ('cmd',), 'win': ('cmd',), 'super': ('cmd',),
    'lcmd': ('cmd',), 'rcmd': ('cmd_r',),
}
_NAMED_KEYS.update({f'f{i}': (f'f{i}',) for i in range(1, 21)})


def resolve_key(key_name):
    """Resolve a key name to the set of pynput key ids it matches.

    Accepts named keys ('f8', 'space', 'capslock', 'cmd', 'ralt') and single
    characters ('a', '1', '`'). Raises ValueError for anything else.
    """
    name = (key_name or '').strip().lower()
    if len(name) == 1:
        return frozenset({name})
    if name in _NAMED_KEYS:
        return frozenset(_NAMED_KEYS[name])
    raise ValueError(f"Unknown key: '{key_name}'")


def _key_id(key):
    """Canonical id of a pynput key event, comparable with resolve_key()."""
    from pynput import keyboard
    if isinstance(key, keyboard.Key):
        return key.name
    char = getattr(key, 'char', None)
    if char:
        return char.lower()
    vk = getattr(key, 'vk', None)
    return f'vk_{vk}' if vk is not None else str(key)


def accessibility_trusted():
    """Check whether this process may observe global key events."""
    try:
        import ctypes
        import ctypes.util
        path = ctypes.util.find_library('ApplicationServices')
        if not path:
            return True  # can't tell — let the listener try
        lib = ctypes.CDLL(path)
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return True


def _start_key_listener(rec_ids, play_ids, rec_held, replay_req):
    """Start the global key listener. Returns the pynput Listener."""
    from pynput import keyboard

    def on_press(key):
        kid = _key_id(key)
        if kid in rec_ids:
            rec_held.set()
        elif kid in play_ids:
            replay_req.set()

    def on_release(key):
        if _key_id(key) in rec_ids:
            rec_held.clear()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.daemon = True
    listener.start()
    return listener


def stt_ptt(dev_idx, rec_key, play_key, engine, engine_cfg,
            stop_event, on_text, log_fn, set_status=None):
    """Push-to-Talk STT: hold rec_key to record, press play_key to replay.

    Works while another app has focus, provided the host app is granted
    macOS Accessibility permission.
    """
    try:
        rec_ids = resolve_key(rec_key)
        play_ids = resolve_key(play_key)
    except ValueError as e:
        log_fn(f"ERROR: {e}. Use names like 'f8', 'f9', 'space', 'a', etc.")
        return

    REC_RATE = 16000

    p = pyaudio.PyAudio()
    try:
        stream = p.open(
            format=pyaudio.paInt16, channels=1, rate=REC_RATE,
            input=True, input_device_index=dev_idx,
            frames_per_buffer=512,
        )
    except Exception as e:
        log_fn(f"Failed to open audio stream: {e}")
        p.terminate()
        return

    # Whisper model loading — CPU only (no CUDA on macOS)
    whisper_model = None
    model_ready = (engine != 'whisper')
    if engine == 'whisper':
        from faster_whisper import WhisperModel
        model_name = engine_cfg.get('whisper_model', 'small')
        log_fn(f"Loading Whisper model ({model_name}, CPU int8)...")
        whisper_model = WhisperModel(model_name, device='cpu', compute_type='int8')
        model_ready = True
        log_fn("Whisper model ready")

    if not accessibility_trusted():
        log_fn("WARNING: macOS Accessibility permission not granted for this app —")
        log_fn("global keys will NOT be detected. Enable it in System Settings →")
        log_fn("Privacy & Security → Accessibility, then restart STTTS.")

    rec_held = threading.Event()
    replay_req = threading.Event()
    try:
        listener = _start_key_listener(rec_ids, play_ids, rec_held, replay_req)
    except ImportError:
        log_fn("ERROR: PTT needs the 'pynput' package — pip install pynput")
        stream.stop_stream()
        stream.close()
        p.terminate()
        return

    log_fn(f"PTT ready — hold [{rec_key}] to record, press [{play_key}] to replay")
    if set_status:
        set_status('🟢 PTT listening...')

    def transcribe_audio(audio_bytes):
        if engine == 'whisper':
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            segments, _ = whisper_model.transcribe(audio, language='zh')
            return ' '.join(s.text for s in segments).strip()
        elif engine in ('google_vad', 'google_cloud'):
            cfg = {
                'encoding': 'LINEAR16', 'sampleRateHertz': REC_RATE,
                'languageCode': 'zh-CN', 'useEnhanced': True,
            }
            m = engine_cfg.get('google_model', 'default')
            if m and m != 'default':
                cfg['model'] = m
            body = {'config': cfg, 'audio': {'content': _b64encode(audio_bytes)}}
            try:
                resp = requests.post(
                    f"https://speech.googleapis.com/v1/speech:recognize?key={engine_cfg['gkey']}",
                    json=body, timeout=15,
                )
                if resp.status_code == 200:
                    r = resp.json().get('results')
                    if r:
                        return r[0]['alternatives'][0]['transcript']
            except requests.RequestException:
                pass
        elif engine == 'mimo':
            wav = pcm_to_wav(audio_bytes)
            body = {
                "model": "mimo-v2.5-asr",
                "messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {
                        "data": f"data:audio/wav;base64,{_b64encode(wav)}"}}
                ]}],
                "asr_options": {"language": engine_cfg.get('mimo_lang', 'zh')},
                "stream": True,
            }
            try:
                resp = requests.post(
                    "https://api.xiaomimimo.com/v1/chat/completions",
                    json=body, timeout=30, stream=True,
                    headers={"api-key": engine_cfg['mimo_key'], "Content-Type": "application/json"},
                )
                if resp.status_code == 200:
                    t = ""
                    for line in resp.iter_lines(decode_unicode=False):
                        if line:
                            line = line.decode('utf-8')
                        if line and line.startswith("data: "):
                            d = line[6:]
                            if d == "[DONE]":
                                break
                            try:
                                c = json.loads(d).get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if c:
                                    t += c
                            except (json.JSONDecodeError, IndexError, KeyError):
                                pass
                    return t.strip()
            except requests.RequestException:
                pass
        return ""

    recording = False
    audio_frames = []
    last_text = ''

    def _replay():
        if last_text and not stop_event.is_set():
            log_fn(f"▶ Replaying: {last_text}")
            on_text(last_text, replay=True)

    try:
        while not stop_event.is_set():
            # Key held → capture audio
            if rec_held.is_set():
                if not recording:
                    recording = True
                    audio_frames = []
                    log_fn("🔴 Recording...")
                    if set_status:
                        set_status('🔴 Recording...')
                try:
                    audio_frames.append(stream.read(512, exception_on_overflow=False))
                except Exception:
                    pass
                continue

            # Key released → transcribe what was captured
            if recording:
                recording = False
                log_fn("⏹ Stopped, transcribing...")
                if set_status:
                    set_status('⏳ Transcribing...')
                text = transcribe_audio(b''.join(audio_frames)) if audio_frames and model_ready else ''
                if text and not stop_event.is_set():
                    last_text = text
                    on_text(text)
                if set_status:
                    set_status('🟢 PTT listening...')
                continue

            if replay_req.is_set():
                replay_req.clear()
                _replay()
                continue

            time.sleep(0.02)
    finally:
        try:
            listener.stop()
        except Exception:
            pass
        stream.stop_stream()
        stream.close()
        p.terminate()


# ── Helpers ──────────────────────────────────────────────

def _b64encode(data):
    """Base64 encode bytes to string."""
    return base64.b64encode(data).decode()
