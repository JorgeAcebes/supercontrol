# SuperControl

Control del puntero en Windows apuntando con el **dedo** o la **mirada** mediante webcam, usando [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide) y entrada nativa de Windows (`SendInput`).

## Características

- **Dos modos de control:**
  - **Mano:** seguimiento de la mano en tiempo real con `hand_landmarker.task` (apuntado, clic, scroll y gestos avanzados).
  - **Mirada (ojos):** seguimiento ocular y clic por parpadeo fuerte con `face_landmarker.task`.
- **Suavizado de baja latencia:** filtro **One-Euro** configurable y diálogo interactivo para calibrar la suavidad siguiendo una línea.
- **Calibración de 4 esquinas:** adapta el rango de movimiento a tu cámara y postura.
- **Overlay flotante transparente:** indicador visual semitransparente que sigue el puntero sin robar el foco.
- **Selector de aplicaciones (*Always on Top*):** panel lateral compacto para cambiar rápidamente entre ventanas abiertas.
- **Tutorial interactivo animado** y tema claro/oscuro siguiendo el sistema.
- **Configuración y perfiles persistentes:** se guardan en `~/.supercontrol/` (`settings.json` y `profiles.json`).

## Descarga e instalación (Windows)

Descarga la última versión desde **[Releases (v0.1.1)](https://github.com/JorgeAcebes/supercontrol/releases/tag/v0.1.1)**:

| Archivo | Tamaño | Descripción |
| --- | --- | --- |
| **`SuperControl-Setup.exe`** *(Recomendado)* | ~149 MB | Instalador de Windows con asistente (español/inglés), accesos directos en Menú Inicio y Escritorio (opcional) y desinstalador. Se puede instalar por usuario sin permisos de administrador. |
| **`SuperControl-0.1.1-windows-portable.zip`** | ~171 MB | Versión portable. Descomprime la carpeta y ejecuta `SuperControl.exe`. |

### Requisitos para usuarios finales
- Windows 10 u 11 (64 bits).
- Una webcam conectada.
- **No hace falta instalar nada más:** Python, OpenCV, MediaPipe, PySide6 y los modelos `.task` ya vienen incluidos.

> **Aviso de Windows SmartScreen:** al no estar firmado con un certificado comercial de firma de código, la primera vez que abras el instalador o el ejecutable Windows puede mostrar *"Windows protegió su PC"*. Pulsa **Más información → Ejecutar de todas formas**.

## Estructura del proyecto

```text
supercontrol/
├── models/                  # Modelos MediaPipe Tasks (hand y face landmarker)
├── packaging/
│   └── SuperControl.iss     # Script de Inno Setup 6 para SuperControl-Setup.exe
├── src/supercontrol/
│   ├── app.py               # Ventana principal (PySide6)
│   ├── app_switcher.py      # Panel lateral para cambiar entre apps abiertas
│   ├── calibration.py       # Calibración de 4 esquinas
│   ├── config.py            # Configuración, perfiles y resolución de modelos
│   ├── eye_gaze.py          # Control por mirada y parpadeo
│   ├── gestures.py          # Reconocimiento de gestos de mano
│   ├── input_controller.py  # Control nativo de ratón (Win32 SendInput)
│   ├── main.py              # Punto de entrada
│   ├── overlay.py           # Indicador flotante transparente
│   ├── smoothing.py         # Filtro One-Euro
│   ├── smoothness_dialog.py # Calibración guiada de suavidad
│   ├── theme.py             # Temas claro/oscuro
│   ├── tracker.py           # Captura de webcam e inferencia MediaPipe
│   ├── tutorial.py          # Tutorial interactivo animado
│   └── window_utils.py      # Utilidades Win32 de Z-order
├── tests/                   # Pruebas unitarias (pytest)
├── SuperControl.spec        # Configuración de PyInstaller (--onedir)
├── build_release.ps1        # Script para compilar ZIP portable y Setup.exe
└── run.bat                  # Lanzador rápido en desarrollo
```

## Desarrollo local

Requisitos: [uv](https://docs.astral.sh/uv/) y Python 3.12.

```powershell
uv run supercontrol
```

O haz doble clic en `run.bat`.

### Pruebas

```powershell
uv run pytest
```

### Generar ejecutables y release

Requisitos adicionales: [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install --id JRSoftware.InnoSetup -e`). PyInstaller ya está incluido en las dependencias de desarrollo (`uv sync --dev`).

```powershell
.\build_release.ps1 -Version 0.1.1
```

Los archivos generados quedan en `release/`:
- `SuperControl-0.1.1-windows-portable.zip`
- `SuperControl-Setup.exe`
