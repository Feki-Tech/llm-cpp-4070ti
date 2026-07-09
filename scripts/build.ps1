# Configure + build (Release, CUDA on). Run from repo root or scripts/.
$root = Join-Path $PSScriptRoot ".."
cmake -S $root -B "$root\build" -DLLM_CUDA=ON
cmake --build "$root\build" --config Release -j
Write-Host "`nbinary: build\bin\Release\llm-chat.exe"
