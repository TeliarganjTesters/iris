# Start all Iris services in separate PowerShell windows
# Usage: .\start_all.ps1

param(
	[switch]$SetupOnly
)

$irisDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvDir = Join-Path $irisDir ".venv312"
$venvPython = Join-Path $irisDir ".venv312\Scripts\python.exe"
$requirementsFile = Join-Path $irisDir "requirements.txt"
$requirementsStamp = Join-Path $venvDir ".requirements.sha256"

function Get-Sha256Hex {
	param(
		[string]$Path
	)

	$stream = [System.IO.File]::OpenRead($Path)
	try {
		$sha256 = [System.Security.Cryptography.SHA256]::Create()
		try {
			$hashBytes = $sha256.ComputeHash($stream)
			$hashBuilder = New-Object System.Text.StringBuilder
			foreach ($byte in $hashBytes) {
				[void]$hashBuilder.Append($byte.ToString("x2"))
			}
			return $hashBuilder.ToString()
		}
		finally {
			$sha256.Dispose()
		}
	}
	finally {
		$stream.Dispose()
	}
}

function Get-TextFileContent {
	param(
		[string]$Path
	)

	return [System.IO.File]::ReadAllText($Path).Trim()
}

function Find-Python312 {
	$pyCmd = Get-Command py -ErrorAction SilentlyContinue
	if ($pyCmd) {
		& py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" *> $null
		if ($LASTEXITCODE -eq 0) {
			return "py"
		}
	}

	$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
	if ($pythonCmd) {
		& python -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" *> $null
		if ($LASTEXITCODE -eq 0) {
			return "python"
		}
	}

	return $null
}

function Ensure-Python312Venv {
	$pythonLauncher = Find-Python312
	if (-not $pythonLauncher) {
		throw "Python 3.12 was not found on this system. Install Python 3.12 and run again."
	}

	if (-not (Test-Path $venvPython)) {
		Write-Host "Creating isolated Python 3.12 virtual environment at $venvDir ..."
		if ($pythonLauncher -eq "py") {
			& py -3.12 -m venv $venvDir
		}
		else {
			& python -m venv $venvDir
		}

		if ($LASTEXITCODE -ne 0) {
			throw "Failed to create virtual environment at $venvDir"
		}
	}

	$detectedVersion = & $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
	if ($LASTEXITCODE -ne 0 -or $detectedVersion.Trim() -ne "3.12") {
		throw "Existing venv at $venvDir is Python $detectedVersion (expected 3.12). Remove it and run again."
	}
}

function Get-ComputeProfile {
	$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
	if ($nvidia) {
		& nvidia-smi -L *> $null
		if ($LASTEXITCODE -eq 0) {
			return "gpu"
		}
	}

	return "cpu"
}

function Ensure-Requirements {
	if (-not (Test-Path $requirementsFile)) {
		Write-Host "No requirements.txt found, skipping dependency install." -ForegroundColor Yellow
		return
	}

	$computeProfile = Get-ComputeProfile
	$hash = Get-Sha256Hex -Path $requirementsFile
	$currentStamp = "$hash|$computeProfile|py3.12"
	$savedStamp = if (Test-Path $requirementsStamp) { Get-TextFileContent -Path $requirementsStamp } else { "" }

	if ($currentStamp -eq $savedStamp) {
		Write-Host "Dependencies already up-to-date. Skipping install."
		return
	}

	Write-Host "Environment change detected. Installing dependencies for profile '$computeProfile'..."
	& $venvPython -m pip install --upgrade pip setuptools wheel
	if ($LASTEXITCODE -ne 0) {
		throw "Failed to upgrade pip/setuptools/wheel"
	}

	if ($computeProfile -eq "gpu") {
		& $venvPython -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
	}
	else {
		& $venvPython -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
	}
	if ($LASTEXITCODE -ne 0) {
		throw "Failed to install torch packages"
	}

	& $venvPython -m pip install -r $requirementsFile
	if ($LASTEXITCODE -ne 0) {
		throw "Failed to install requirements from $requirementsFile"
	}

	Set-Content -Path $requirementsStamp -Value $currentStamp
}

function Start-ServiceWindow {
	param(
		[string]$ServiceName,
		[string]$WindowTitle,
		[string]$DisplayName,
		[string]$CommandLine
	)

	$escapedTitle = $WindowTitle.Replace("'", "''")
	$escapedDisplayName = $DisplayName.Replace("'", "''")
	$scriptBlock = "`$Host.UI.RawUI.WindowTitle = '$escapedTitle'; Write-Host '$escapedDisplayName' -ForegroundColor White; $CommandLine"
	$process = Start-Process powershell -WorkingDirectory $irisDir -PassThru -ArgumentList @("-NoExit", "-Command", $scriptBlock)
	Set-Content -Path (Join-Path $irisDir "$ServiceName.pid") -Value $process.Id
}

Write-Host "Starting Iris services..." -ForegroundColor Cyan

Ensure-Python312Venv
Ensure-Requirements

if ($SetupOnly) {
	Write-Host "Setup complete. Python 3.12 environment is ready at $venvDir." -ForegroundColor Cyan
	exit 0
}

Start-ServiceWindow -ServiceName "fastapi" -WindowTitle "Iris - FastAPI" -DisplayName "FastAPI Server" -CommandLine "& '$venvPython' -m uvicorn main:app --host 0.0.0.0 --reload"

Start-ServiceWindow -ServiceName "celery_worker" -WindowTitle "Iris - Celery Worker" -DisplayName "Celery Worker" -CommandLine "& '$venvPython' -m celery -A celery_app worker --loglevel=info --pool=solo --concurrency=1"

Start-ServiceWindow -ServiceName "flower" -WindowTitle "Iris - Flower" -DisplayName "Flower Dashboard" -CommandLine "& '$venvPython' -m celery -A celery_app flower --port=5555"

Write-Host ""
Write-Host "All services launched in separate windows:" -ForegroundColor Cyan
Write-Host "  FastAPI  -> http://localhost:8000" -ForegroundColor Green
Write-Host "  Flower   -> http://localhost:5555" -ForegroundColor Magenta
Write-Host ""
Write-Host "Close the PowerShell windows to stop each service." -ForegroundColor DarkGray
