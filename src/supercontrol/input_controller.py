"""Controlador nativo de ratón para Windows mediante SendInput."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import time

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_KEYUP = 0x0002

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

VK_TAB = 0x09
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_D = 0x44
VK_LWIN = 0x5B
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF

# Constantes Win32 para enumeración y activación fiable de ventanas (Alt+Tab)
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
SW_RESTORE = 9
DWMWA_CLOAKED = 14
_SHELL_WINDOW_CLASSES = frozenset(
    {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}
)

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", INPUT_UNION),
    ]


BOTTOM_EDGE_MAX_Y = 0.994


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _normalize_click_coords(nx: float, ny: float) -> tuple[float, float]:
    """Ajusta clics en el borde inferior extremo para acertar iconos de la barra de tareas."""
    return _clamp(nx, 0.0, 1.0), _clamp(ny, 0.0, BOTTOM_EDGE_MAX_Y)


def _to_absolute(nx: float, ny: float) -> tuple[int, int]:
    abs_x = int(round(_clamp(nx, 0.0, 1.0) * 65535))
    abs_y = int(round(_clamp(ny, 0.0, 1.0) * 65535))
    return abs_x, abs_y


def _make_mouse_input(dx: int, dy: int, flags: int, mouse_data: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        union=INPUT_UNION(
            mi=MOUSEINPUT(
                dx=dx,
                dy=dy,
                mouseData=mouse_data & 0xFFFFFFFF,
                dwFlags=flags,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )


def _make_key_input(vk: int, key_up: bool = False, scan_code: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        union=INPUT_UNION(
            ki=KEYBDINPUT(
                wVk=vk & 0xFFFF,
                wScan=scan_code & 0xFFFF,
                dwFlags=KEYEVENTF_KEYUP if key_up else 0,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )


def _get_scan_code(vk: int) -> int:
    if sys.platform != "win32":
        return 0
    try:
        return int(ctypes.windll.user32.MapVirtualKeyW(vk & 0xFFFF, 0))
    except Exception:
        return 0


class MouseController:
    """Envía eventos de movimiento y clic izquierdo al sistema operativo Windows."""

    def __init__(
        self,
        click_settle_s: float = 0.035,
        click_hold_s: float = 0.055,
    ) -> None:
        self._left_pressed = False
        self._is_windows = sys.platform == "win32"
        self.click_settle_s = float(click_settle_s)
        self.click_hold_s = float(click_hold_s)
        self.last_click_blocked: bool = False
        self._send_input_fn = None
        if self._is_windows:
            try:
                fn = ctypes.windll.user32.SendInput
                fn.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
                fn.restype = wintypes.UINT
                self._send_input_fn = fn
            except Exception:
                self._send_input_fn = None

    @property
    def left_pressed(self) -> bool:
        """Indica si el botón izquierdo está actualmente pulsado por la app."""
        return self._left_pressed

    def _set_cursor_pos(self, nx: float, ny: float) -> None:
        if not self._is_windows:
            return
        user32 = ctypes.windll.user32
        screen_w = max(user32.GetSystemMetrics(0) - 1, 1)
        screen_h = max(user32.GetSystemMetrics(1) - 1, 1)
        px = int(round(_clamp(nx, 0.0, 1.0) * screen_w))
        py = int(round(_clamp(ny, 0.0, 1.0) * screen_h))
        user32.SetCursorPos(px, py)

    def _send_inputs(self, inputs: list[INPUT]) -> bool:
        if not self._is_windows or not inputs:
            return True
        array_type = INPUT * len(inputs)
        arr = array_type(*inputs)
        send_fn = self._send_input_fn
        if send_fn is None:
            send_fn = ctypes.windll.user32.SendInput
            send_fn.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
            send_fn.restype = wintypes.UINT
            self._send_input_fn = send_fn
        sent = int(send_fn(len(inputs), arr, ctypes.sizeof(INPUT)))
        return sent == len(inputs)

    def move_to(self, nx: float, ny: float) -> bool:
        """Mueve el cursor a las coordenadas normalizadas [0, 1]."""
        self._set_cursor_pos(nx, ny)
        abs_x, abs_y = _to_absolute(nx, ny)
        res = self._send_inputs(
            [_make_mouse_input(abs_x, abs_y, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)]
        )
        return res is not False

    def scroll(self, delta: int) -> None:
        """Envía desplazamiento vertical de rueda (positivo=arriba, negativo=abajo)."""
        if delta == 0:
            return
        self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_WHEEL, mouse_data=int(delta))])

    def left_click(self, nx: float, ny: float) -> bool:
        """Ejecuta un clic izquierdo fiable con espera de hover y duración real."""
        cx, cy = _normalize_click_coords(nx, ny)
        blocked = False
        if not self.move_to(cx, cy):
            blocked = True
        if self.click_settle_s > 0:
            time.sleep(self.click_settle_s)
        try:
            self._left_pressed = True
            down_res = self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN)])
            if down_res is False:
                blocked = True
            if self.click_hold_s > 0:
                time.sleep(self.click_hold_s)
        finally:
            self._left_pressed = False
            up_res = self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_LEFTUP)])
            if up_res is False:
                blocked = True
        self.last_click_blocked = blocked
        return not blocked

    def right_click(self, nx: float, ny: float) -> bool:
        """Ejecuta un clic derecho atómico (menú contextual)."""
        cx, cy = _normalize_click_coords(nx, ny)
        blocked = False
        if not self.move_to(cx, cy):
            blocked = True
        if self.click_settle_s > 0:
            time.sleep(self.click_settle_s)
        try:
            down_res = self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_RIGHTDOWN)])
            if down_res is False:
                blocked = True
            if self.click_hold_s > 0:
                time.sleep(self.click_hold_s)
        finally:
            up_res = self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_RIGHTUP)])
            if up_res is False:
                blocked = True
        self.last_click_blocked = blocked
        return not blocked

    def send_hotkey(self, *vk_codes: int) -> bool:
        """Envía una combinación de teclas atómica (down en orden, up en reverso)."""
        if not vk_codes:
            return True
        events = [
            _make_key_input(vk, key_up=False, scan_code=_get_scan_code(vk))
            for vk in vk_codes
        ]
        events.extend(
            _make_key_input(vk, key_up=True, scan_code=_get_scan_code(vk))
            for vk in reversed(vk_codes)
        )
        return self._send_inputs(events) is not False

    def _enumerate_switchable_windows(
        self, exclude_hwnds: set[int] | None = None
    ) -> list[int]:
        """Lista HWNDs visibles y elegibles para Alt+Tab en orden Z."""
        if not self._is_windows:
            return []
        excluded = {int(h) for h in (exclude_hwnds or set()) if h}
        user32 = ctypes.windll.user32
        dwmapi = getattr(ctypes.windll, "dwmapi", None)
        hwnds: list[int] = []

        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            h = int(hwnd)
            if not h or h in excluded:
                return True
            if not user32.IsWindowVisible(hwnd):
                return True
            if user32.GetWindow(hwnd, GW_OWNER):
                return True
            ex_style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
            if (ex_style & WS_EX_TOOLWINDOW) and not (ex_style & WS_EX_APPWINDOW):
                return True
            if user32.GetWindowTextLengthW(hwnd) <= 0:
                return True
            class_buf = ctypes.create_unicode_buffer(64)
            user32.GetClassNameW(hwnd, class_buf, 64)
            if class_buf.value in _SHELL_WINDOW_CLASSES:
                return True
            if dwmapi is not None:
                cloaked = wintypes.DWORD(0)
                if (
                    dwmapi.DwmGetWindowAttribute(
                        hwnd,
                        DWMWA_CLOAKED,
                        ctypes.byref(cloaked),
                        ctypes.sizeof(cloaked),
                    )
                    == 0
                    and cloaked.value != 0
                ):
                    return True
            hwnds.append(h)
            return True

        cb = WNDENUMPROC(_enum_cb)
        user32.EnumWindows(cb, 0)
        return hwnds

    def _activate_window(self, hwnd: int) -> bool:
        """Restaura y trae al primer plano un HWND en Windows."""
        if not self._is_windows or not hwnd:
            return False
        try:
            user32 = ctypes.windll.user32
            h = wintypes.HWND(int(hwnd))
            if user32.IsIconic(h):
                user32.ShowWindow(h, SW_RESTORE)
            fg = user32.GetForegroundWindow()
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            try:
                user32.BringWindowToTop(h)
                ok = bool(user32.SetForegroundWindow(h))
            finally:
                if attached:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
            return ok or int(user32.GetForegroundWindow() or 0) == int(hwnd)
        except Exception:
            return False

    def activate_window(self, hwnd: int) -> bool:
        """Restaura y trae al primer plano una ventana por su HWND."""
        return self._activate_window(hwnd)

    def list_open_windows(
        self,
        exclude_hwnds: set[int] | None = None,
        max_title_len: int = 44,
    ) -> list[tuple[int, str]]:
        """Devuelve [(hwnd, título)] de las aplicaciones abiertas elegibles."""
        if not self._is_windows:
            return []
        user32 = ctypes.windll.user32
        result: list[tuple[int, str]] = []
        for hwnd in self._enumerate_switchable_windows(exclude_hwnds):
            length = int(user32.GetWindowTextLengthW(wintypes.HWND(hwnd)))
            if length <= 0:
                continue
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
            title = " ".join(buf.value.split())
            if not title:
                continue
            if len(title) > max_title_len:
                title = title[: max_title_len - 1].rstrip() + "…"
            result.append((hwnd, title))
        return result

    def switch_window(
        self,
        reverse: bool = False,
        exclude_hwnds: set[int] | None = None,
    ) -> bool:
        """Cambia a la ventana siguiente (Alt+Tab) o anterior (Alt+Shift+Tab).

        Si se pasan ``exclude_hwnds`` en Windows, verifica que el foco pase a
        una aplicación distinta y, si Alt+Tab no la eleva, la activa directamente.
        """
        vk_codes = (VK_MENU, VK_SHIFT, VK_TAB) if reverse else (VK_MENU, VK_TAB)
        if not exclude_hwnds or not self._is_windows:
            return self.send_hotkey(*vk_codes)

        user32 = ctypes.windll.user32
        before_hwnd = int(user32.GetForegroundWindow() or 0)
        excluded = {int(h) for h in exclude_hwnds if h}

        # Enviar Alt+Tab con pequeños respiros para que Windows procese el cambio
        ok = True
        for vk in vk_codes:
            ok = self._send_inputs([_make_key_input(vk, key_up=False, scan_code=_get_scan_code(vk))]) and ok
            time.sleep(0.015)
        time.sleep(0.025)
        for vk in reversed(vk_codes):
            ok = self._send_inputs([_make_key_input(vk, key_up=True, scan_code=_get_scan_code(vk))]) and ok
            time.sleep(0.015)

        time.sleep(0.05)
        after_hwnd = int(user32.GetForegroundWindow() or 0)
        if after_hwnd and after_hwnd != before_hwnd and after_hwnd not in excluded:
            return True

        candidates = self._enumerate_switchable_windows(excluded)
        if not candidates:
            return ok

        target = candidates[-1] if reverse else candidates[0]
        if before_hwnd in candidates and len(candidates) > 1:
            idx = candidates.index(before_hwnd)
            target = (
                candidates[(idx - 1) % len(candidates)]
                if reverse
                else candidates[(idx + 1) % len(candidates)]
            )
        return self._activate_window(target) or ok

    def show_desktop(self) -> bool:
        """Minimiza o restaura el escritorio (Win+D)."""
        return self.send_hotkey(VK_LWIN, VK_D)

    def task_view(self) -> bool:
        """Abre la vista de tareas de Windows (Win+Tab)."""
        return self.send_hotkey(VK_LWIN, VK_TAB)

    def switch_tab(self, reverse: bool = False) -> bool:
        """Cambia a la pestaña siguiente (Ctrl+Tab) o anterior (Ctrl+Shift+Tab)."""
        if reverse:
            return self.send_hotkey(VK_CONTROL, VK_SHIFT, VK_TAB)
        return self.send_hotkey(VK_CONTROL, VK_TAB)

    def volume_step(self, steps: int) -> bool:
        """Sube (steps>0) o baja (steps<0) el volumen del sistema."""
        if steps == 0:
            return True
        count = min(abs(int(steps)), 5)
        vk = VK_VOLUME_UP if steps > 0 else VK_VOLUME_DOWN
        events: list[INPUT] = []
        for _ in range(count):
            events.append(_make_key_input(vk, key_up=False))
            events.append(_make_key_input(vk, key_up=True))
        return self._send_inputs(events) is not False

    def zoom(self, delta: int) -> bool:
        """Envía Ctrl + rueda del ratón en un único lote atómico."""
        if delta == 0:
            return True
        events = [
            _make_key_input(VK_CONTROL, key_up=False),
            _make_mouse_input(0, 0, MOUSEEVENTF_WHEEL, mouse_data=int(delta)),
            _make_key_input(VK_CONTROL, key_up=True),
        ]
        return self._send_inputs(events) is not False

    def force_release_left(self) -> None:
        """Envía incondicionalmente LEFTUP en Windows para liberar un posible clic pillado."""
        self._left_pressed = False
        self._send_inputs([_make_mouse_input(0, 0, MOUSEEVENTF_LEFTUP)])

    def left_down(self, nx: float, ny: float) -> None:
        """Posiciona el cursor y pulsa el botón izquierdo."""
        abs_x, abs_y = _to_absolute(nx, ny)
        events = [_make_mouse_input(abs_x, abs_y, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)]
        if not self._left_pressed:
            events.append(_make_mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN))
            self._left_pressed = True
        self._send_inputs(events)

    def left_up(self, nx: float, ny: float) -> None:
        """Posiciona el cursor y suelta el botón izquierdo."""
        abs_x, abs_y = _to_absolute(nx, ny)
        events = [_make_mouse_input(abs_x, abs_y, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE)]
        if self._left_pressed:
            events.append(_make_mouse_input(0, 0, MOUSEEVENTF_LEFTUP))
            self._left_pressed = False
        self._send_inputs(events)

    def release_all(self) -> None:
        """Libera cualquier botón que haya quedado pulsado por seguridad."""
        if self._left_pressed:
            self.force_release_left()
