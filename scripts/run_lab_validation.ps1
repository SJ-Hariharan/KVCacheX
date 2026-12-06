param(
  [string]$Device = '0',
  [string]$OutParent = 'results/gpu-validation'
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$sha = (git rev-parse --short=12 HEAD).Trim()
$gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader -i $Device 2>$null | Select-Object -First 1)
$slug = if ($gpu) { ($gpu.ToLower() -replace '^nvidia\s*','' -replace '[^a-z0-9]+','-').Trim('-') } else { 'unknown-gpu' }
$run = Join-Path $root (Join-Path $OutParent "$slug-$stamp-$sha")
New-Item -ItemType Directory -Force -Path (Join-Path $run 'logs') | Out-Null
$env:KVX_CUDA_DEVICE = $Device
$env:CUDA_COMPUTE_CAP = if ($env:CUDA_COMPUTE_CAP) { $env:CUDA_COMPUTE_CAP } else { '75' }
$env:KVX_RESULTS_DIR = $run
@("source_sha=$(git rev-parse HEAD)", "branch=$(git branch --show-current)", "gpu=$gpu", "driver=$((& nvidia-smi --query-gpu=driver_version --format=csv,noheader -i $Device | Select-Object -First 1))", "nvcc=$((& nvcc --version | Out-String).Trim() -replace '\r?\n',' | ')", "rustc=$((& rustc -V).Trim())", "CUDA_COMPUTE_CAP=$env:CUDA_COMPUTE_CAP", "CUDA_PATH=$env:CUDA_PATH", "device=$Device") | Set-Content (Join-Path $run 'environment.txt')
$steps = @()
function Invoke-Step([string]$Name, [string]$Dir, [string]$Exe, [string[]]$CmdArgs) {
  $log = Join-Path $run "logs/$Name.log"
  Push-Location $Dir
  try { "`$ $Exe $($CmdArgs -join ' ')" | Set-Content $log; & $Exe @CmdArgs *>> $log; $rc = $LASTEXITCODE }
  catch { $_ | Out-String | Add-Content $log; $rc = 1 }
  finally { Pop-Location }
  "exit_code=$rc" | Add-Content $log
  $script:steps += [pscustomobject]@{step=$Name; command="$Exe $($CmdArgs -join ' ')"; exit_code=$rc; log="logs/$Name.log"}
  Write-Host "[$Name] exit $rc"
}
Invoke-Step 'cuda-host-tier-correctness' $root 'cargo' @('test','--locked','--offline','-p','kvcachex','--features','cuda','--test','gpu','random_ops_on_device_with_host_tier_match_model','--','--exact','--test-threads=1')
Invoke-Step 'cuda-storage-tests' $root 'cargo' @('test','--locked','--offline','-p','kvcachex','--features','cuda','--test','gpu','--','--test-threads=1')
$candle = Join-Path $root 'integrations/candle'
Invoke-Step 'paged-attention-cpu-reference' $candle 'cargo' @('test','--locked','--offline','-p','kvx-paged-attention','--features','standalone')
Invoke-Step 'paged-attention-cuda-reference' $candle 'cargo' @('test','--locked','--offline','-p','kvx-paged-attention','--features','gpu-tests','--test','kernel_gpu','--','--test-threads=1','--nocapture')
Invoke-Step 'candle-real-model-cuda' $candle 'cargo' @('test','--locked','--offline','--features','cuda','--test','gpu','--','--ignored','--test-threads=1','--nocapture')
$steps | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $run 'steps.json')
Write-Host "Results: $run"
if (($steps | Where-Object exit_code -ne 0).Count) { exit 1 }
