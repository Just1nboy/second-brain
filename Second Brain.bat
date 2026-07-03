@echo off
rem Launch Second Brain as a desktop app (no console window).
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0desktop.py"
