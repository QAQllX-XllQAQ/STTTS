"""Windows global key resolution and low-latency key-state polling (no admin required)."""

from __future__ import annotations

import ctypes
import string
import threading

# Canonical key name -> Win32 Virtual-Key code
VK_MAP: dict[str, int] = {
    # Mouse buttons (useful for PTT!)
    "mbutton": 0x04,
    "mouse3": 0x04,
    "xbutton1": 0x05,
    "mouse4": 0x05,
    "xbutton2": 0x06,
    "mouse5": 0x06,
    # Control & navigation
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "printscreen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    # Modifiers
    "lwin": 0x5B,
    "win": 0x5B,
    "rwin": 0x5C,
    "shift": 0xA0,
    "lshift": 0xA0,
    "rshift": 0xA1,
    "ctrl": 0xA2,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0xA4,
    "lalt": 0xA4,
    "ralt": 0xA5,
    # Lock keys
    "numlock": 0x90,
    "scrolllock": 0x91,
    # Numpad
    "num0": 0x60, "num1": 0x61, "num2": 0x62, "num3": 0x63, "num4": 0x64,
    "num5": 0x65, "num6": 0x66, "num7": 0x67, "num8": 0x68, "num9": 0x69,
    "num*": 0x6A, "num+": 0x6B, "num-": 0x6D, "num.": 0x6E, "num/": 0x6F,
    # OEM punctuation (US layout VK codes — fixes ord('-') == VK_INSERT bug)
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF,
    "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}

# Function keys F1..F24
for _n in range(1, 25):
    VK_MAP[f"f{_n}"] = 0x6F + _n

# Alphanumerics
for _c in string.ascii_lowercase:
    VK_MAP[_c] = ord(_c.upper())
for _c in string.digits:
    VK_MAP[_c] = ord(_c)

# Reverse lookup (prefer canonical short names)
_PREFERRED_NAMES: dict[int, str] = {
    0x04: "mouse3",
    0x05: "mouse4",
    0x06: "mouse5",
    0x0D: "enter",
    0x1B: "esc",
    0x5B: "lwin",
    0xA0: "lshift",
    0xA1: "rshift",
    0xA2: "lctrl",
    0xA3: "rctrl",
    0xA4: "lalt",
    0xA5: "ralt",
}
VK_TO_NAME: dict[int, str] = {}
for _name, _vk in VK_MAP.items():
    VK_TO_NAME.setdefault(_vk, _name)
VK_TO_NAME.update(_PREFERRED_NAMES)

# Win32 bindings
_user32 = ctypes.windll.user32
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.VkKeyScanW.argtypes = [ctypes.c_wchar]
_user32.VkKeyScanW.restype = ctypes.c_short

# Global flag + monotonic transition counter set while capturing a new key binding in the UI
_binding_lock = threading.Lock()
_binding_active = threading.Event()
_binding_seq = 0


def set_binding_active(active: bool) -> None:
    """Pause global PTT hotkey actions while rebinding keys in the GUI."""
    global _binding_seq
    with _binding_lock:
        if active:
            _binding_active.set()
        else:
            _binding_active.clear()
        _binding_seq += 1


def is_binding_active() -> bool:
    return _binding_active.is_set()


def get_binding_seq() -> int:
    """Return a monotonic counter incremented on every key-binding state transition."""
    with _binding_lock:
        return _binding_seq


def resolve_vk(key_name: str) -> int:
    """Resolve a human-readable key name into a Win32 Virtual-Key code.

    Raises ValueError on invalid or empty input.
    """
    cleaned = (key_name or "").strip().lower()
    if not cleaned:
        raise ValueError("Key name cannot be empty")
    if cleaned in VK_MAP:
        return VK_MAP[cleaned]
    if len(cleaned) == 1:
        res = _user32.VkKeyScanW(cleaned)
        if res != -1:
            vk = res & 0xFF
            if vk:
                return vk
    raise ValueError(f"Unknown key: '{key_name}'")


def vk_to_name(vk: int) -> str:
    """Convert a Win32 Virtual-Key code to a canonical key name."""
    if vk in VK_TO_NAME:
        return VK_TO_NAME[vk]
    return f"vk_{vk:#x}"


def is_vk_held(vk: int) -> bool:
    """Return True if the virtual key is currently physically held down."""
    return (_user32.GetAsyncKeyState(vk) & 0x8000) != 0


def get_pressed_vks(ignore_mouse_primary: bool = True) -> set[int]:
    """Return the set of all currently pressed mapped virtual-key codes."""
    pressed: set[int] = set()
    for vk in VK_TO_NAME:
        if ignore_mouse_primary and vk in (0x01, 0x02):
            continue
        if is_vk_held(vk):
            pressed.add(vk)
    return pressed


def poll_any_pressed_vk(
    ignore_mouse_primary: bool = True,
    exclude_vks: set[int] | None = None,
) -> int | None:
    """Scan all mapped virtual keys and return the first currently pressed VK, or None."""
    skip = exclude_vks or set()
    # Check mouse side/middle buttons first, then keyboard keys
    for vk in sorted(VK_TO_NAME.keys()):
        if ignore_mouse_primary and vk in (0x01, 0x02):
            continue
        if vk in skip:
            continue
        if is_vk_held(vk):
            return vk
    return None
