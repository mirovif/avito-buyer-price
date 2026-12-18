param([Parameter(Mandatory=$true)][string]$Name,
      [ValidateSet('context','qa')][string]$Kind = 'context',
      [string]$DataPath = (Join-Path $PSScriptRoot 'Данные_для_кандидатов.zip'))
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$pythonPath = Join-Path $PSScriptRoot '.venv-gpu\Scripts\python.exe'
$configPath = Join-Path (Join-Path (Join-Path '.cache' $Kind) $Name) 'fold0-seed42\config.json'
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$learningRate = $config.lr.ToString([Globalization.CultureInfo]::InvariantCulture)
foreach ($fold in @(1,2,3)) {
    $scriptName = if ($Kind -eq 'qa') { 'experiment_qa.py' } else { 'experiment_context.py' }
    $arguments = @('-u',$scriptName,$DataPath,'--name',$Name,
        '--model',$config.model,'--revision',$config.revision,
        '--length',"$($config.length)",'--batch',"$($config.batch)",'--epochs',"$($config.epochs)",
        '--lr',$learningRate,'--seed',"$($config.seed)",'--fold',"$fold")
    if ($config.balanced) { $arguments += '--balanced' }
    if ($Kind -eq 'context') { $arguments += @('--pooling',$config.pooling) }
    & $pythonPath @arguments 2>&1 | Tee-Object -FilePath "$Name-outer-$fold.log"
    if ($LASTEXITCODE -ne 0) { throw "Outer experiment failed: $Name fold=$fold" }
}
& $pythonPath collect_outer_research.py $DataPath --name $Name --kind $Kind
if ($LASTEXITCODE -ne 0) { throw 'Outer aggregation failed' }
