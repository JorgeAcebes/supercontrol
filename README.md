# SuperControl

Control del puntero en Windows apuntando con el dedo o la mirada mediante webcam.

## Descarga e instalación (Windows)

Ve a la sección **[Releases](../../releases)** y descarga la opción que prefieras:

- **`SuperControl-Setup.exe` (Recomendado):** instalador con asistente, accesos directos en el Menú Inicio / Escritorio y desinstalador.
- **`SuperControl-0.1.0-windows-portable.zip`:** versión portable. Descomprime la carpeta y ejecuta `SuperControl.exe`.

> **Todo incluido:** no hace falta instalar Python, `uv`, OpenCV, MediaPipe ni los modelos de detección por separado.
>
> **Nota de Windows SmartScreen:** al no estar firmado con un certificado digital comercial, la primera vez que abras el instalador o ejecutable Windows puede mostrar *"Windows protegió su PC"*. Pulsa **Más información → Ejecutar de todas formas**.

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

Requisitos: [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install --id JRSoftware.InnoSetup -e`).

```powershell
.\build_release.ps1 -Version 0.1.0
```

Los archivos finales se generan en la carpeta `release/`.
