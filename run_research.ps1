param([string]$DataPath = (Join-Path $PSScriptRoot 'Данные_для_кандидатов.zip'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$pythonPath = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
$deberta = Get-Content -LiteralPath '.cache\mdeberta-backbone.json' -Raw | ConvertFrom-Json
$roberta = Get-Content -LiteralPath '.cache\ruroberta-backbone.json' -Raw | ConvertFrom-Json
& $pythonPath -u experiment_token.py $DataPath --name rubert-token-bce --epochs 4 2>&1 | Tee-Object -FilePath token-bce.log
if ($LASTEXITCODE -ne 0) { throw 'Token experiment failed' }
& $pythonPath -u experiment_context.py $DataPath --name mdeberta-context --model $deberta.model --revision $deberta.revision --batch 12 --epochs 3 2>&1 | Tee-Object -FilePath mdeberta-context.log
if ($LASTEXITCODE -ne 0) { throw 'DeBERTa experiment failed' }
& $pythonPath -u experiment_context.py $DataPath --name ruroberta-context --model $roberta.model --revision $roberta.revision --batch 8 --epochs 3 2>&1 | Tee-Object -FilePath ruroberta-context.log
if ($LASTEXITCODE -ne 0) { throw 'RoBERTa experiment failed' }
Write-Output 'Research suite finished.'
