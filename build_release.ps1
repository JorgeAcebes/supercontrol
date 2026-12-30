param(
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==> 1/3 Building portable executable with PyInstaller..." -ForegroundColor Cyan
if (Test-Path "dist\SuperControl") { Remove-Item "dist\SuperControl" -Recurse -Force }
if (Test-Path "build") { Remove-Item "build" -Recurse -Force }
if (-not (Test-Path "release")) { New-Item -ItemType Directory -Path "release" | Out-Null }

& ".\.venv\Scripts\python.exe" -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -eq 0) {
    & ".\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean "SuperControl.spec"
} else {
    & uv run --no-sync --with pyinstaller python -m PyInstaller --noconfirm --clean "SuperControl.spec"
}
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

Write-Host "==> 2/3 Creating portable ZIP..." -ForegroundColor Cyan
$zipPath = "release\SuperControl-$Version-windows-portable.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path "dist\SuperControl\*" -DestinationPath $zipPath -CompressionLevel Optimal

Write-Host "==> 3/3 Building Windows installer with Inno Setup..." -ForegroundColor Cyan
$isccPaths = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$iscc = $isccPaths | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $iscc = $cmd.Source }
}
if (-not $iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install it with: winget install --id JRSoftware.InnoSetup -e"
}

& $iscc "/DMyAppVersion=$Version" "packaging\SuperControl.iss"
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup failed with exit code $LASTEXITCODE"
}

Write-Host "`nDone! Release artifacts:" -ForegroundColor Green
Get-ChildItem "release" | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length/1MB, 2)}}
