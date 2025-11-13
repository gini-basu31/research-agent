@echo off
REM Multi-Agent Research Assistant - Run Script (Windows)

echo Starting Multi-Agent Research Assistant...
echo.

REM Check if .env exists
if not exist .env (
    echo Warning: .env file not found!
    echo Please copy .env.example to .env and add your API keys.
    echo.
    echo Run: copy .env.example .env
    echo Then edit .env with your OpenAI and Serper API keys.
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -q -r requirements.txt

REM Run the application
echo.
echo Launching application...
echo Open your browser at http://localhost:8501
echo.

streamlit run app.py
