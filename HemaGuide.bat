@echo off
REM ============================================================
REM  HemaGuide Launcher (Windows)
REM  Doppelklick zum Starten. Entspricht HemaGuide.command (macOS).
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
title HemaGuide Launcher

echo.
echo   ========================================
echo            HemaGuide Launcher
echo   ========================================
echo.

set "VENV_PY=%CD%\HemaGuide_venv\Scripts\python.exe"

REM --- Python-venv anlegen (nur beim ersten Start) ---
if not exist "%VENV_PY%" (
    echo   [SETUP] Erster Start: erstelle Python-Umgebung...
    py -3 -m venv HemaGuide_venv
    if errorlevel 1 (
        echo   [FEHLER] Python 3 nicht gefunden. Bitte von https://www.python.org/downloads/ installieren.
        pause
        exit /b 1
    )
    "%VENV_PY%" -m pip install --upgrade pip
    echo   [SETUP] Installiere Abhaengigkeiten...
    "%VENV_PY%" -m pip install --only-binary=:all: -r requirements.txt
    if errorlevel 1 (
        echo   [FEHLER] Installation der Abhaengigkeiten fehlgeschlagen.
        pause
        exit /b 1
    )
    echo   Python-Umgebung bereit.
    echo.
)

REM --- Ollama installiert? ---
where ollama >nul 2>&1
if errorlevel 1 (
    echo   [FEHLER] Ollama ist nicht installiert.
    echo   Bitte von https://ollama.com/download installieren.
    start "" https://ollama.com/download
    pause
    exit /b 1
)

REM --- Ollama gestartet? ---
curl -s -o nul http://localhost:11434/api/tags
if errorlevel 1 (
    echo   [INFO] Starte Ollama...
    start "" /b ollama serve
    for /l %%i in (1,1,30) do (
        timeout /t 2 /nobreak >nul
        curl -s -o nul http://localhost:11434/api/tags && goto ollama_ready
    )
    echo   [FEHLER] Ollama wurde nicht innerhalb von 60 Sekunden gestartet.
    pause
    exit /b 1
)
:ollama_ready
echo   Ollama ist bereit.

REM --- Modelle vorhanden? ---
for %%M in (gpt-oss:20b embeddinggemma:300m) do (
    ollama list | findstr /C:"%%M" >nul
    if errorlevel 1 (
        echo   [SETUP] Lade Modell: %%M ...
        ollama pull %%M
        if errorlevel 1 (
            echo   [FEHLER] Download von %%M fehlgeschlagen.
            pause
            exit /b 1
        )
    )
)

REM --- Laeuft HemaGuide bereits? ---
curl -s -o nul http://localhost:8000/api/health
if not errorlevel 1 (
    echo   [INFO] HemaGuide laeuft bereits! Oeffne Browser...
    start "" http://localhost:8000
    pause
    exit /b 0
)

REM --- Browser oeffnen, sobald der Server bereit ist (im Hintergrund) ---
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing http://localhost:8000/api/health -TimeoutSec 1 | Out-Null; Start-Process 'http://localhost:8000'; break}catch{Start-Sleep 1}}"

echo.
echo   ========================================
echo     HemaGuide startet...
echo     Browser oeffnet sich automatisch.
echo     Dieses Fenster schliessen zum Beenden.
echo   ========================================
echo.

REM --- Server im Vordergrund (Fenster schliessen / Strg+C stoppt) ---
"%VENV_PY%" backend\main.py

endlocal
