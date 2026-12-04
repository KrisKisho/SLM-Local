# Winning Ryzen 5 2400G settings (Sweep B winner: 8 SMT threads without close binding)
$env:OMP_NUM_THREADS = "8"
$env:MKL_NUM_THREADS = "8"
Remove-Item Env:OMP_PLACES -ErrorAction SilentlyContinue
Remove-Item Env:OMP_PROC_BIND -ErrorAction SilentlyContinue
Remove-Item Env:KMP_BLOCKTIME -ErrorAction SilentlyContinue

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$trainScript = Join-Path $PSScriptRoot "train.py"

& $pythonExe $trainScript @args
exit $LASTEXITCODE
