param(
    [switch]$SkipInstall,
    [switch]$SkipPipeline
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$BundledPython = "C:\Users\alsed\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$PythonExe = if (Test-Path $BundledPython) { $BundledPython } else { "python" }

Write-Host "Financial Fraud Risk Intelligence" -ForegroundColor Cyan
Write-Host "Project folder: $ProjectRoot"
Write-Host "Python executable: $PythonExe"

if (-not $SkipInstall) {
    Write-Host "`nInstalling Python dependencies..." -ForegroundColor Yellow
    & $PythonExe -m pip install -r requirements.txt
}

if (-not $SkipPipeline) {
    Write-Host "`nGenerating transaction dataset..." -ForegroundColor Yellow
    & $PythonExe src/generate_data.py

    Write-Host "`nBuilding KPI reports..." -ForegroundColor Yellow
    & $PythonExe src/kpi_analysis.py

    Write-Host "`nTraining fraud risk model and scoring transactions..." -ForegroundColor Yellow
    & $PythonExe src/model.py
}

Write-Host "`nStarting Streamlit dashboard..." -ForegroundColor Green
Write-Host "Open http://localhost:8501 in your browser."
& $PythonExe -m streamlit run dashboard/app.py