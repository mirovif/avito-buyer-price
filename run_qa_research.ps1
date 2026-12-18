param([string]$DataPath = (Join-Path $PSScriptRoot 'Данные_для_кандидатов.zip'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$config = Get-Content -LiteralPath '.cache\qa-backbone.json' -Raw | ConvertFrom-Json
$pythonPath = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
& $pythonPath -u experiment_qa.py $DataPath --revision $config.revision 2>&1 | Tee-Object -FilePath qa-squad.log
if ($LASTEXITCODE -ne 0) { throw 'QA experiment failed' }
& $pythonPath -u experiment_ensemble.py $DataPath 2>&1 | Tee-Object -FilePath architecture-ensemble.log
if ($LASTEXITCODE -ne 0) { throw 'Ensemble experiment failed' }
