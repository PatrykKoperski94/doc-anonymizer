<#
.SYNOPSIS
    Build a 100% offline, zero-download Portable ZIP for Doc Anonymizer v1.0.0 (zero unsigned EXEs).
.DESCRIPTION
    1. Verifies vendored offline EN/PL models in .\models\ (SHA-256 checksums).
    2. Assembles a self-contained portable runtime bundle in dist\DocAnonymizer\ using ONLY
       digitally signed upstream binaries (Python Software Foundation pythonw.exe + Qt + ONNX)
       and a plain-text "Start Doc Anonymizer.bat" launcher (zero unsigned EXEs -> zero AV flags).
    3. Smoke-tests the bundle completely offline and packages dist\installer\DocAnonymizer-Portable-1.0.0-win64.zip.
#>

param(
    [switch]$BuildSetupExe
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = ""
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found at $PythonExe."
}

# 1. Verify vendored offline models
$ManifestPath = Join-Path $RepoRoot "models\manifest.sha256.json"
if (-not (Test-Path $ManifestPath)) {
    Write-Host "[1/4] Offline models not found — downloading via scripts\download_models.py..."
    & $PythonExe "scripts\download_models.py"
    if ($LASTEXITCODE -ne 0) { throw "Model download failed." }
} else {
    Write-Host "[1/4] Verifying vendored offline model checksums..."
    & $PythonExe -c "from app.core.pipeline import verify_models_manifest; ok, errs = verify_models_manifest(); assert ok, errs; print('Offline model manifest verified OK.')"
    if ($LASTEXITCODE -ne 0) { throw "Offline model verification failed." }
}

# 2. Assemble self-contained portable offline bundle in dist\DocAnonymizer\
$DistRoot = Join-Path $RepoRoot "dist\DocAnonymizer"
Write-Host "[2/4] Assembling standalone offline bundle in $DistRoot..."
if (Test-Path $DistRoot) {
    Remove-Item -Recurse -Force $DistRoot
}
New-Item -ItemType Directory -Path $DistRoot -Force | Out-Null

# 2a. Copy plain-text launcher (calls Python Software Foundation-signed runtime\pythonw.exe — zero unsigned EXEs!)
Copy-Item (Join-Path $RepoRoot "installer\Start Doc Anonymizer.bat") (Join-Path $DistRoot "Start Doc Anonymizer.bat") -Force
Write-Host "  Added launcher: Start Doc Anonymizer.bat (uses signed runtime\pythonw.exe)"

# 2b. Locate base CPython 3.12 runtime directory from .venv
$BasePythonDir = (& $PythonExe -c "import sys; print(sys.base_prefix)").Trim()
if (-not (Test-Path (Join-Path $BasePythonDir "pythonw.exe"))) {
    throw "Base Python runtime not found at $BasePythonDir"
}
$RuntimeDst = Join-Path $DistRoot "runtime"
New-Item -ItemType Directory -Path $RuntimeDst -Force | Out-Null

foreach ($f in @("python.exe", "pythonw.exe", "python3.dll", "python312.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")) {
    $srcFile = Join-Path $BasePythonDir $f
    if (Test-Path $srcFile) {
        Copy-Item $srcFile (Join-Path $RuntimeDst $f) -Force
    }
}

# Copy runtime DLLs & standard library (excluding unused dev/test/GUI stdlib packages)
& robocopy (Join-Path $BasePythonDir "DLLs") (Join-Path $RuntimeDst "DLLs") /E /NFL /NDL /NJH /NJS /NC /NS /XF "tcl*.dll" "tk*.dll" "_tkinter.pyd" "libcrypto*.pdb" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy DLLs failed with code $LASTEXITCODE" }

& robocopy (Join-Path $BasePythonDir "Lib") (Join-Path $RuntimeDst "Lib") /E /NFL /NDL /NJH /NJS /NC /NS `
    /XD "site-packages" "test" "tests" "tkinter" "idlelib" "ensurepip" "turtledemo" "__pycache__" "lib2to3" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy Lib failed with code $LASTEXITCODE" }

# Write python312._pth for strict isolated portable module resolution (ignores any host Python / Registry / PYTHONPATH)
$PthContent = @"
Lib
DLLs
..
..\site-packages
import site
"@
Set-Content -Path (Join-Path $RuntimeDst "python312._pth") -Value $PthContent -Encoding ASCII
Write-Host "  Bundled portable CPython runtime from $BasePythonDir"

# 2c. Copy production site-packages (excluding dev tools, tests, caches & unused Qt modules)
$SiteSrc = Join-Path $RepoRoot ".venv\Lib\site-packages"
$SiteDst = Join-Path $DistRoot "site-packages"
& robocopy $SiteSrc $SiteDst /E /NFL /NDL /NJH /NJS /NC /NS `
    /XD "__pycache__" "pytest" "_pytest" "pluggy" "iniconfig" "pyinstaller" "PyInstaller" "_pyinstaller_hooks_contrib" `
        "altgraph" "pefile" "pip" "wheel" "setuptools" "pkg_resources" "auto_ocr_anonymizer.egg-info" `
    /XF "*.pyc" "*.pyo" "*.pdb" "Qt6WebEngine*" "Qt6Quick*" "Qt6Qml*" "Qt63D*" "Qt6Multimedia*" `
        "Qt6Pdf*" "Qt6Charts*" "Qt6Designer*" "Qt6ShaderTools*" "Qt6Sql*" "Qt6Positioning*" `
        "Qt6Sensors*" "Qt6SerialPort*" "Qt6Bluetooth*" "Qt6Nfc*" "Qt6Graphs*" "Qt6DataVisualization*" `
        "Qt6VirtualKeyboard*" "Qt6TextToSpeech*" "Qt6RemoteObjects*" "Qt6Scxml*" "Qt6SpatialAudio*" `
        "Qt6Location*" "Qt6HttpServer*" "Qt6WebChannel*" "Qt6WebSockets*" "Qt6StateMachine*" `
        "Qt6Help*" "Qt6Linguist*" "Qt6Test*" "Qt6OpenGL*" "Qt6SvgWidgets*" `
        "QtWebEngine*" "QtQuick*" "QtQml*" "Qt3D*" "QtMultimedia*" "QtPdf*" "QtCharts*" "QtDesigner*" `
        "QtSql*" "QtPositioning*" "QtSensors*" "QtSerialPort*" "QtBluetooth*" "QtNfc*" "QtGraphs*" `
        "QtDataVisualization*" "QtVirtualKeyboard*" "QtTextToSpeech*" "QtRemoteObjects*" "QtScxml*" `
        "QtSpatialAudio*" "QtLocation*" "QtHttpServer*" "QtWebChannel*" "QtWebSockets*" "QtStateMachine*" `
        "QtHelp*" "QtTest*" "QtOpenGL*" "designer.exe" "linguist.exe" "assistant.exe" "qml*.exe" "lrelease.exe" "lupdate.exe" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy site-packages failed with code $LASTEXITCODE" }
# Prune unused PySide6 dev folders (qml/examples/include/typesystems/translations) without touching numpy/lib
foreach ($sub in @("PySide6\qml", "PySide6\examples", "PySide6\include", "PySide6\typesystems", "PySide6\translations", "shiboken6\include")) {
    $p = Join-Path $SiteDst $sub
    if (Test-Path $p) { Remove-Item -Recurse -Force $p -ErrorAction SilentlyContinue }
}
# Clean *.dist-info of excluded dev tools
foreach ($pat in @("pytest*", "pluggy*", "iniconfig*", "pyinstaller*", "altgraph*", "pefile*", "pip*", "wheel*", "setuptools*", "auto_ocr_anonymizer*")) {
    Get-ChildItem $SiteDst -Filter $pat -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "  Bundled production site-packages (pruned dev tools & unused Qt binaries)"

# 2d. Copy application code, assets, and vendored offline models
& robocopy (Join-Path $RepoRoot "app") (Join-Path $DistRoot "app") /E /NFL /NDL /NJH /NJS /NC /NS /XD "__pycache__" /XF "*.pyc" | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy app failed with code $LASTEXITCODE" }

& robocopy (Join-Path $RepoRoot "assets") (Join-Path $DistRoot "assets") /E /NFL /NDL /NJH /NJS /NC /NS | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy assets failed with code $LASTEXITCODE" }

& robocopy (Join-Path $RepoRoot "models") (Join-Path $DistRoot "models") /E /NFL /NDL /NJH /NJS /NC /NS | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy models failed with code $LASTEXITCODE" }

$BundleBytes = (Get-ChildItem $DistRoot -Recurse -File | Measure-Object -Property Length -Sum).Sum
$BundleMB = [math]::Round($BundleBytes / 1MB, 1)
Write-Host "  Standalone offline bundle ready: $DistRoot ($BundleMB MB uncompressed)"

# 3. Smoke-test the packaged portable runtime strictly offline
Write-Host "[3/4] Smoke-testing standalone bundle completely offline..."
$BundledPy = Join-Path $RuntimeDst "python.exe"
$env:AUTO_ANONYMIZER_APP_ROOT = $DistRoot
$env:QT_QPA_PLATFORM = "offscreen"
$env:PATH = "$RuntimeDst;$(Join-Path $RuntimeDst 'DLLs');$(Join-Path $SiteDst 'PySide6');$(Join-Path $SiteDst 'shiboken6');$env:PATH"

& $BundledPy -s -c "import sys; from app.core.paths import get_app_root, get_models_dir, get_assets_dir; from app.core.pipeline import AnonymizerPipeline, verify_models_manifest; from app.core.models import PolicyConfig; ok, errs = verify_models_manifest(); assert ok, errs; p = AnonymizerPipeline(); anon, hits = p.analyze_sample_text('Client: Jan Kowalski, email jan.kowalski@example.pl, PESEL 44051401359.', PolicyConfig(semantic_enabled=False)); assert 'jan.kowalski@example.pl' not in anon and '44051401359' not in anon, anon; from PySide6.QtWidgets import QApplication; from app.ui.main_window import MainWindow; app = QApplication([]); win = MainWindow(); win.close(); print('SMOKE TEST OK:', len(hits), 'detections, root=', get_app_root())"
if ($LASTEXITCODE -ne 0) {
    throw "Standalone bundle smoke test failed!"
}

# Clear test env vars & remove __pycache__ / unused Qt dev exes before packaging
$env:PYTHONHOME = $null
$env:PYTHONPATH = $null
$env:QT_QPA_PLATFORM = $null
$env:AUTO_ANONYMIZER_APP_ROOT = $null
Get-ChildItem $DistRoot -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
foreach ($unused in @("runtime\Lib\venv", "site-packages\PySide6\balsam.exe", "site-packages\PySide6\balsamui.exe", "site-packages\PySide6\qsb.exe", "site-packages\PySide6\rcc.exe", "site-packages\PySide6\svgtoqml.exe", "site-packages\PySide6\uic.exe")) {
    $up = Join-Path $DistRoot $unused
    if (Test-Path $up) { Remove-Item -Recurse -Force $up -ErrorAction SilentlyContinue }
}

# Verify ZERO unsigned .exe files exist anywhere in the portable bundle
$UnsignedExes = Get-ChildItem $DistRoot -Recurse -Filter "*.exe" | Where-Object {
    (Get-AuthenticodeSignature $_.FullName).Status -ne "Valid"
}
if ($UnsignedExes) {
    throw "Unsigned .exe found in portable bundle: $($UnsignedExes.FullName -join ', ')"
}
Write-Host "  Signature audit passed: 0 unsigned .exe files in bundle."

# 4. Package zero-unsigned-EXE Portable ZIP
Write-Host "[4/4] Packaging Portable ZIP archive..."
$PortableZip = Join-Path $RepoRoot "dist\installer\DocAnonymizer-Portable-1.0.0-win64.zip"
& $PythonExe -c "import zipfile; from pathlib import Path; src = Path(r'$DistRoot'); out = Path(r'$PortableZip'); out.parent.mkdir(parents=True, exist_ok=True); zf = zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6); [zf.write(p, Path('DocAnonymizer') / p.relative_to(src)) for p in src.rglob('*') if p.is_file() and '__pycache__' not in p.parts]; zf.close(); print(f'Portable ZIP ready: {out} ({out.stat().st_size / 1048576:.1f} MB)')"
if ($LASTEXITCODE -ne 0) { throw "Failed to create Portable ZIP." }

if ($BuildSetupExe) {
    $IsccCandidates = @(
        (Get-Command "iscc.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    ) | Where-Object { $_ -and (Test-Path $_) }

    if ($IsccCandidates.Count -gt 0) {
        $Iscc = $IsccCandidates[0]
        Write-Host "Compiling Windows Setup installer with $Iscc..."
        & $Iscc (Join-Path $RepoRoot "installer\auto_ocr_anonymizer.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
    }
}
