param([string]$DataPath = (Join-Path $PSScriptRoot 'Данные_для_кандидатов.zip'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$pythonPath = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
& $pythonPath -u prepare_final_baseline.py $DataPath 2>&1 | Tee-Object -FilePath final-baseline.log
if ($LASTEXITCODE -ne 0) { throw 'Final baseline failed' }
& $pythonPath -u train_final_context.py $DataPath 2>&1 | Tee-Object -FilePath final-context.log
if ($LASTEXITCODE -ne 0) { throw 'Final context training failed' }
