@echo off
rem ==========================================================================
rem  Inicia el prototipo "Que ave esta cantando?" (Streamlit) con doble clic.
rem
rem  - Busca el entorno de Python del proyecto.
rem  - Comprueba que esten las librerias y los modelos entrenados.
rem  - Elige un puerto libre y abre el navegador cuando la app responde.
rem
rem  Para usar otro Python:  set CANTOS_PYTHON=C:\ruta\python.exe
rem  Para detener la app: cerrar esta ventana o pulsar Ctrl + C.
rem ==========================================================================
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title Prototipo - Que ave esta cantando

rem La app se ejecuta desde entrega_3 (la carpeta que contiene a "app").
cd /d "%~dp0.."

echo.
echo  ============================================================
echo    ¿Qué ave está cantando?  ·  Prototipo del Grupo 4
echo  ============================================================
echo.

rem ---- 1. Buscar Python ----------------------------------------------------
set "PY="
if defined CANTOS_PYTHON if exist "%CANTOS_PYTHON%" set "PY=%CANTOS_PYTHON%"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined PY if exist "%USERPROFILE%\.venvs\cantos\Scripts\python.exe" set "PY=%USERPROFILE%\.venvs\cantos\Scripts\python.exe"
if not defined PY if exist "C:\venvs\cantos\Scripts\python.exe" set "PY=C:\venvs\cantos\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import streamlit, torch" >nul 2>nul
        if not errorlevel 1 set "PY=python"
    )
)
if not defined PY goto :sin_entorno

echo  [1/4] Python: %PY%

rem ---- 2. Comprobar las librerias --------------------------------------------
"%PY%" -c "import streamlit, torch, librosa, altair, sklearn" >nul 2>nul
if errorlevel 1 goto :faltan_librerias
echo  [2/4] Librerías: correctas.

rem ---- 3. Comprobar los modelos ----------------------------------------------
set "MODELOS=0"
if exist "experiments\checkpoints\cnn_base.pt" set /a MODELOS+=1
if exist "experiments\checkpoints\efficientnet_b0.pt" set /a MODELOS+=1
if "%MODELOS%"=="0" goto :sin_modelos
"%PY%" -c "import tensorflow, perch_hoplite" >nul 2>nul
if errorlevel 1 (
    echo  [3/4] Modelos: %MODELOS% de 2 redes propias. Perch 2.0 no está disponible ^(falta TensorFlow^).
) else (
    echo  [3/4] Modelos: %MODELOS% de 2 redes propias y Perch 2.0.
)

rem ---- 4. Elegir un puerto libre y abrir el navegador -----------------------
set "PUERTO="
for %%P in (8501 8502 8503 8504 8505 8506 8507 8508) do (
    if not defined PUERTO (
        netstat -ano | findstr /R /C:":%%P .*LISTENING" >nul 2>nul
        if errorlevel 1 set "PUERTO=%%P"
    )
)
if not defined PUERTO set "PUERTO=8509"
set "URL=http://localhost:%PUERTO%"
echo  [4/4] Dirección: %URL%
echo.
echo  La app se abrirá sola en el navegador en unos segundos.
echo  La primera predicción con Perch 2.0 tarda cerca de medio minuto.
echo  Para detenerla: cierre esta ventana o pulse Ctrl + C.
echo.

rem Espera en segundo plano a que la app responda y entonces abre el navegador.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$u='%URL%'; for($i=0;$i -lt 90;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri ($u+'/_stcore/health') -TimeoutSec 2; if($r.StatusCode -eq 200){ Start-Process $u; break } } catch {} ; Start-Sleep -Seconds 1 }"

rem Oculta los avisos de TensorFlow, que no afectan a la app.
set "TF_CPP_MIN_LOG_LEVEL=2"
set "TF_ENABLE_ONEDNN_OPTS=0"
set "PYTHONUTF8=1"

"%PY%" -m streamlit run "app\streamlit_app.py" --server.port %PUERTO% --server.headless true --browser.gatherUsageStats false
set "SALIDA=%ERRORLEVEL%"
echo.
if not "%SALIDA%"=="0" echo  La app terminó con un error ^(código %SALIDA%^). Revise los mensajes de arriba.
echo  La app se detuvo.
pause
exit /b %SALIDA%

rem ==========================================================================
:sin_entorno
echo  No encontramos un entorno de Python con las librerías del proyecto.
echo.
echo  Podemos crearlo ahora en "%USERPROFILE%\.venvs\cantos" e instalar las
echo  dependencias de requirements.txt. Necesita internet y tarda varios minutos.
echo.
where py >nul 2>nul
if errorlevel 1 (
    echo  Tampoco está instalado Python. Instálelo desde https://www.python.org/downloads/
    echo  ^(versión 3.10 a 3.13^) y vuelva a ejecutar este archivo.
    goto :fin_error
)
choice /C SN /M "  ¿Crear el entorno e instalar las dependencias"
if errorlevel 2 goto :fin_error
py -3 -m venv "%USERPROFILE%\.venvs\cantos"
if errorlevel 1 goto :fin_error
set "PY=%USERPROFILE%\.venvs\cantos\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fin_error
echo.
echo  Entorno listo. Vuelva a ejecutar este archivo para abrir la app.
pause
exit /b 0

:faltan_librerias
echo  Al entorno le faltan librerías del proyecto.
echo.
choice /C SN /M "  ¿Instalarlas ahora con requirements.txt"
if errorlevel 2 goto :fin_error
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fin_error
echo.
echo  Librerías instaladas. Vuelva a ejecutar este archivo para abrir la app.
pause
exit /b 0

:sin_modelos
echo  No están los modelos entrenados en experiments\checkpoints
echo  ^(cnn_base.pt y efficientnet_b0.pt^). No se suben a GitHub por su tamaño.
echo.
echo  Cópielos desde el equipo donde se entrenaron o entrénelos con:
echo      python -m src.main train --base-channels 16 --epochs 12 --patience 4 --run-name cnn_base
echo.

:fin_error
echo.
echo  No se pudo iniciar la app.
pause
exit /b 1
