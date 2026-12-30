"""Utilidades Win32 para gestionar el Z-order sin interferir con otras ventanas."""

from __future__ import annotations

import ctypes
import sys

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080

HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
HWND_BOTTOM = 1

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_NOOWNERZORDER = 0x0200


def _get_user32_long_funcs(user32):
    from ctypes import wintypes

    if hasattr(user32, "GetWindowLongPtrW") and hasattr(user32, "SetWindowLongPtrW"):
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t
    else:
        get_long = user32.GetWindowLongW
        set_long = user32.SetWindowLongW
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_long
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
        set_long.restype = ctypes.c_long
    return get_long, set_long


def _configure_set_window_pos(user32):
    from ctypes import wintypes

    set_pos = user32.SetWindowPos
    set_pos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    set_pos.restype = wintypes.BOOL
    return set_pos


def ensure_hwnd_topmost(
    hwnd_value: int,
    *,
    extra_ex_style: int = 0,
    force: bool = False,
) -> bool:
    """Asegura WS_EX_TOPMOST (y estilos extra) sin spammear SetWindowPos.

    Devuelve True solo si tuvo que modificar estilos o reposicionar en Z-order.
    Evita llamadas periódicas innecesarias a SetWindowPos/SWP_FRAMECHANGED que
    interfieren con el orden Z de otras apps (p. ej. ventanas nuevas en primer plano).
    """
    if sys.platform != "win32" or not hwnd_value:
        return False
    try:
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(hwnd_value))
        user32 = ctypes.windll.user32
        get_long, set_long = _get_user32_long_funcs(user32)

        ex_style = int(get_long(hwnd, GWL_EXSTYLE))
        desired = WS_EX_TOPMOST | int(extra_ex_style)
        style_changed = (ex_style & desired) != desired
        if style_changed:
            set_long(hwnd, GWL_EXSTYLE, ex_style | desired)

        if not force and not style_changed:
            return False

        set_pos = _configure_set_window_pos(user32)
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER
        if style_changed:
            flags |= SWP_FRAMECHANGED
        set_pos(hwnd, wintypes.HWND(HWND_TOPMOST), 0, 0, 0, 0, flags)
        return True
    except Exception:
        return False


def send_hwnd_behind(hwnd_value: int) -> bool:
    """Quita WS_EX_TOPMOST y envía la ventana al fondo sin alterar otras ventanas propias."""
    if sys.platform != "win32" or not hwnd_value:
        return False
    try:
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(hwnd_value))
        user32 = ctypes.windll.user32
        set_pos = _configure_set_window_pos(user32)
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER
        set_pos(hwnd, wintypes.HWND(HWND_NOTOPMOST), 0, 0, 0, 0, flags)
        set_pos(hwnd, wintypes.HWND(HWND_BOTTOM), 0, 0, 0, 0, flags)
        return True
    except Exception:
        return False
