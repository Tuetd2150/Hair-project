# One-shot setup for the HAIR Android app on a fresh clone.
#
# It:
#   1. creates a Python venv and installs the dependencies
#   2. clones the official HAIR repo and downloads hair3d.ckpt
#   3. exports the ONNX model and copies it into the app assets
#   4. writes app-android/local.properties pointing at your Android SDK
#   5. builds app-debug.apk
#
# Usage (from the repo root, PowerShell):
#   .\scripts\setup_android.ps1
#   .\scripts\setup_android.ps1 -SdkDir "C:\Users\me\AppData\Local\Android\Sdk"
param(
    [string]$SdkDir = $env:ANDROID_HOME,
    [switch]$SkipBuild,
    [switch]$SkipData
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $SdkDir) {
    $guess = Join-Path $env:LOCALAPPDATA "Android\Sdk"
    if (Test-Path $guess) { $SdkDir = $guess }
}
if (-not $SdkDir -or -not (Test-Path $SdkDir)) {
    throw "Android SDK not found. Install Android Studio or pass -SdkDir <path to SDK>."
}

# 1. Python environment
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip -q
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
& $py -m pip install onnx onnxruntime onnxscript einops numpy pillow scikit-image gdown huggingface_hub -q

# 2. HAIR source + checkpoint
if (-not (Test-Path "repos\HAIR\net\HAIR.py")) {
    git clone https://github.com/jin-cao-tma/HAIR.git repos/HAIR
}
if (-not (Test-Path "repos\HAIR\ckpt\hair3d.ckpt")) {
    New-Item -ItemType Directory -Force repos\HAIR\ckpt | Out-Null
    & $py -m gdown "https://drive.google.com/uc?id=1Zr0gy8MPFI6q0rytGXuqyqLKrk8bBeQg" -O repos/HAIR/ckpt/hair3d.ckpt
}
$hash = (Get-FileHash repos\HAIR\ckpt\hair3d.ckpt -Algorithm SHA256).Hash
if ($hash -ne "D78656651C38AF997253284EB3908907BD7C84DA61F241C33E32E6AEF8972559") {
    throw "hair3d.ckpt SHA-256 mismatch: $hash"
}

# 3. ONNX export into the app assets
if (-not (Test-Path "app-android\app\src\main\assets\hair3d_single.onnx")) {
    Push-Location scripts
    & ..\.venv\Scripts\python.exe export_onnx.py
    & ..\.venv\Scripts\python.exe merge_onnx.py
    Pop-Location
    New-Item -ItemType Directory -Force app-android\app\src\main\assets | Out-Null
    Copy-Item export\hair3d_single.onnx app-android\app\src\main\assets\hair3d_single.onnx -Force
}

# Optional: test data
if (-not $SkipData) {
    & $py scripts\prepare_data.py --tasks bsd68 rain100l sots lol
}

# 4. local.properties for Gradle
$escaped = $SdkDir -replace '\\', '\\' -replace ':', '\:'
"sdk.dir=$escaped" | Set-Content app-android\local.properties -Encoding ASCII

# 5. Build
if (-not $SkipBuild) {
    $gradle = if (Test-Path "tools\gradle-8.11.1\bin\gradle.bat") {
        "..\tools\gradle-8.11.1\bin\gradle.bat"
    } elseif (Get-Command gradle -ErrorAction SilentlyContinue) {
        "gradle"
    } else {
        throw "Gradle not found. Install Gradle 8.x or put gradle-8.11.1 under tools\."
    }
    Push-Location app-android
    & $gradle assembleDebug --no-daemon --console=plain
    Pop-Location
    Write-Host "APK: app-android\app\build\outputs\apk\debug\app-debug.apk"
}
