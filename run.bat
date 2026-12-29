@echo off
set PATH=D:\tools\ucrt64\bin;%PATH%
cd /d D:\Projects\3dModeller
build\hand_demo.exe --model-dir model %*
if errorlevel 1 pause