# Downloads a GGUF model into ./models
param(
    [ValidateSet("qwen3-14b", "qwen3-8b", "qwen3-0.6b")]
    [string]$Model = "qwen3-14b"
)

$urls = @{
    "qwen3-14b"  = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf"
    "qwen3-8b"   = "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf"
    "qwen3-0.6b" = "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
}

$outDir = Join-Path $PSScriptRoot "..\models"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$url  = $urls[$Model]
$file = Join-Path $outDir (Split-Path $url -Leaf)

if (Test-Path $file) {
    Write-Host "already downloaded: $file"
    exit 0
}

Write-Host "downloading $Model -> $file"
curl.exe -L --fail --progress-bar -o $file $url
Write-Host "done."
