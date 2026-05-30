@echo off
echo ============================================
echo  FaceDetector AI — запуск сервера
echo ============================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден. Установите Python 3.10+
    pause
    exit /b 1
)

if not exist venv (
    echo Создание виртуального окружения...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo Установка зависимостей...
pip install -r requirements.txt -q

echo.
echo Сервер запущен: http://localhost:5000
echo Нажмите Ctrl+C для остановки
echo.

python app.py

pause
