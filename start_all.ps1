# Start all Iris services in separate PowerShell windows
# Usage: .\start_all.ps1

$irisDir = "d:\iris"
$venvActivate = "$irisDir\venv\Scripts\Activate.ps1"

Write-Host "Starting Iris services..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$irisDir'; & '$venvActivate'; Write-Host 'FastAPI Server' -ForegroundColor Green; python -m uvicorn main:app --reload"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$irisDir'; & '$venvActivate'; Write-Host 'Celery Worker' -ForegroundColor Yellow; python -m celery -A celery_app worker --loglevel=info --pool=solo --concurrency=1"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$irisDir'; & '$venvActivate'; Write-Host 'Flower Dashboard' -ForegroundColor Magenta; python -m celery -A celery_app flower --port=5555"

Write-Host ""
Write-Host "All services launched in separate windows:" -ForegroundColor Cyan
Write-Host "  FastAPI  -> http://localhost:8000" -ForegroundColor Green
Write-Host "  Flower   -> http://localhost:5555" -ForegroundColor Magenta
Write-Host ""
Write-Host "Close the PowerShell windows to stop each service." -ForegroundColor DarkGray
