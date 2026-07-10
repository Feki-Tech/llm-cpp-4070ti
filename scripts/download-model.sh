#!/usr/bin/env bash
# Downloads a GGUF model into ./models
set -euo pipefail

MODEL="${1:-qwen3-14b}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
mkdir -p "$DIR"

case "$MODEL" in
    qwen3-14b)  URL="https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf" ;;
    qwen3-8b)   URL="https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf" ;;
    qwen3-0.6b) URL="https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf" ;;
    *) echo "unknown model: $MODEL (use qwen3-14b, qwen3-8b or qwen3-0.6b)"; exit 1 ;;
esac

FILE="$DIR/$(basename "$URL")"
if [[ -f "$FILE" ]]; then
    echo "already downloaded: $FILE"
    exit 0
fi

echo "downloading $MODEL -> $FILE"
curl -L --fail --progress-bar -o "$FILE" "$URL"
echo "done."
