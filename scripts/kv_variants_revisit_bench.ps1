param([int]$Reps = 4, [string]$Device = 'cuda', [string]$Attention = 'paged', [string]$Out = '')
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path; Set-Location $root
if (-not $Out) { $Out = "results/candle-kv-revisit-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))" }
New-Item -ItemType Directory -Force -Path "$Out/logs", "$Out/raw" | Out-Null
$envInfo = @("source_sha=$(git rev-parse HEAD)", "gpu=$(& nvidia-smi -L 2>&1)", "driver=$(& nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1)", "nvcc=$((& nvcc --version | Out-String).Trim() -replace '\r?\n',' | ')", "rustc=$(& rustc -V)", "flags=--release --features cuda; attention=$Attention; device=$Device", "model=stories15M.bin; requests=24; concurrency=4; gen=48; seed=deterministic fixed prompt trace; pool=min; order=ABBA x $Reps")
$envInfo | Set-Content "$Out/environment.txt"
Push-Location integrations/candle
try { & cargo build --locked --offline --release --features cuda --bin kvx-candle *> "$root/$Out/logs/build.log"; $buildRc=$LASTEXITCODE } finally { Pop-Location }
"exit_code=$buildRc" | Add-Content "$Out/logs/build.log"; if ($buildRc -ne 0) { exit $buildRc }
$bin = Join-Path $root 'integrations/candle/target/release/kvx-candle.exe'
if (-not (Test-Path $bin)) { $bin = Join-Path $root 'integrations/candle/target/release/kvx-candle' }
for ($r=1; $r -le $Reps; $r++) {
  $seq = if ($r % 2) { @(0,64,64,0) } else { @(64,0,0,64) }
  for ($j=0; $j -lt 4; $j++) {
    $tier=$seq[$j]; $tag="r${r}_slot${j}_tier${tier}"; $json="$Out/raw/$tag.json"; $log="$Out/logs/$tag.log"
    $cmdArgs=@('bench','--device',$Device,'--attention',$Attention,'--workload','revisit','--requests','24','--concurrency','4','--gen','48','--warmup','0','--reps','1','--kv-blocks','min','--host-tier',"$tier",'--json',$json)
    "`$ $bin $($cmdArgs -join ' ')" | Set-Content $log; & $bin @cmdArgs *>> $log; $rc=$LASTEXITCODE; "exit_code=$rc" | Add-Content $log; Write-Host "$tag exit=$rc"
  }
}
