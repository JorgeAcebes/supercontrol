# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

project_root = Path(SPECPATH)

mp_datas, mp_binaries, mp_hiddenimports = collect_all("mediapipe")

datas = [
    (str(project_root / "models" / "hand_landmarker.task"), "models"),
    (str(project_root / "assets" / "supercontrol.ico"), "assets"),
    (str(project_root / "assets" / "supercontrol.png"), "assets"),
    (str(project_root / "assets" / "fonts" / "GoogleSans-VariableFont_GRAD,opsz,wght.ttf"), "assets/fonts"),
    (str(project_root / "assets" / "fonts" / "GoogleSans-Italic-VariableFont_GRAD,opsz,wght.ttf"), "assets/fonts"),
] + mp_datas

binaries = list(mp_binaries)

hiddenimports = [
    "supercontrol",
    "supercontrol.main",
    "supercontrol.app",
    "supercontrol.app_switcher",
    "supercontrol.calibration",
    "supercontrol.config",
    "supercontrol.gestures",
    "supercontrol.input_controller",
    "supercontrol.overlay",
    "supercontrol.smoothing",
    "supercontrol.smoothness_dialog",
    "supercontrol.theme",
    "supercontrol.tracker",
    "supercontrol.tutorial",
    "supercontrol.window_utils",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.vision",
] + mp_hiddenimports

a = Analysis(
    [str(project_root / "src" / "supercontrol" / "main.py")],
    pathex=[str(project_root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter", "scipy", "pandas"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SuperControl",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project_root / "assets" / "supercontrol.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SuperControl",
)
