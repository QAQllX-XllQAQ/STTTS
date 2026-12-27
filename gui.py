"""STTTS Studio entry point (PySide6 / Qt 6, no admin elevation required)."""

import os
import sys
import traceback

# Ensure local package takes priority
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    from sttts.ui.main_window import run_app
    return run_app()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, f"STTTS Studio crashed:\n\n{tb}", "STTTS Error", 0x10)
        except Exception:
            pass
        raise SystemExit(1)
