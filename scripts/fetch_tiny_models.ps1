$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dir = Join-Path $root 'integrations/candle/models'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$files = @(
  @{ Name='stories15M.bin'; Url='https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin'; Sha='cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a' },
  @{ Name='tokenizer.bin'; Url='https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin'; Sha='50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361' }
)
foreach ($f in $files) {
  $path = Join-Path $dir $f.Name
  if (-not (Test-Path $path) -or (Get-FileHash $path -Algorithm SHA256).Hash.ToLower() -ne $f.Sha) {
    $part = "$path.part"
    Invoke-WebRequest -Uri $f.Url -OutFile $part
    if ((Get-FileHash $part -Algorithm SHA256).Hash.ToLower() -ne $f.Sha) { Remove-Item $part -Force; throw "SHA256 mismatch for $($f.Name)" }
    Move-Item $part $path -Force
  }
  Write-Output "$($f.Name) $((Get-FileHash $path -Algorithm SHA256).Hash.ToLower())"
}
