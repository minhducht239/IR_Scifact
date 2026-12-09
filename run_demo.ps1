# Launch SciFact Streamlit Demo locally using the project .venv
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\.venv\Scripts\streamlit.exe")) {
    Write-Error "Virtual environment not found. Please run setup first."
    exit 1
}

Write-Host "Starting SciFact IR & Q&A Streamlit App at http://localhost:8501 ..." -ForegroundColor Cyan
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py --server.port 8501
