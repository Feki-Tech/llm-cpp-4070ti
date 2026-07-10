# llm-cpp-4070ti

[![build](https://github.com/Feki-Tech/llm-cpp-4070ti/actions/workflows/build.yml/badge.svg)](https://github.com/Feki-Tech/llm-cpp-4070ti/actions/workflows/build.yml)
[![docker](https://github.com/Feki-Tech/llm-cpp-4070ti/actions/workflows/docker.yml/badge.svg)](https://github.com/Feki-Tech/llm-cpp-4070ti/actions/workflows/docker.yml)

Run a state-of-the-art local LLM **in pure C++** on an **NVIDIA RTX 4070 Ti SUPER (16 GB VRAM)** — fully GPU-offloaded, no Python required.

A minimal, CUDA-accelerated chat CLI built directly on the [llama.cpp](https://github.com/ggml-org/llama.cpp) C API (pinned release `b9940`, fetched automatically by CMake). Streams tokens live and prints tokens/sec after every reply.

## Recommended model: Qwen3-14B (Q4_K_M)

| Model | Quant | File size | VRAM (8K ctx) | Fit on 16 GB | Speed* |
|---|---|---|---|---|---|
| **Qwen3-14B** ✅ | Q4_K_M | ~9.0 GB | ~11 GB | Fully offloaded | ~45–55 tok/s |
| Qwen3-8B (faster) | Q4_K_M | ~5.0 GB | ~7 GB | Fully offloaded | ~80+ tok/s |

\* typical decode speed on a 4070 Ti SUPER.

Qwen3-14B is the sweet spot for 16 GB: excellent reasoning, coding and multilingual quality, 100% of layers on the GPU with room for an 8K+ context.

## Prerequisites

- NVIDIA driver + **CUDA Toolkit 12.x**
- **CMake ≥ 3.21** and a C++17 compiler
  - Windows: Visual Studio 2022 (Desktop C++ workload)
  - Linux: GCC 11+ or Clang 14+
- Git, ~10 GB disk for the model

## Quick start

### Windows

```powershell
.\scripts\download-model.ps1              # downloads Qwen3-14B Q4_K_M (~9 GB)
.\scripts\build.ps1                       # CMake configure + Release build (CUDA)
.\build\bin\Release\llm-chat.exe -m .\models\Qwen3-14B-Q4_K_M.gguf
```

### Linux

```bash
./scripts/download-model.sh               # downloads Qwen3-14B Q4_K_M (~9 GB)
./scripts/build.sh                        # CMake configure + Release build (CUDA)
./build/bin/llm-chat -m models/Qwen3-14B-Q4_K_M.gguf
```

The first build compiles llama.cpp's CUDA kernels — expect 10–20 minutes. Subsequent builds are fast.

### Docker (Linux or Windows + WSL2)

Requires Docker with GPU support (Linux: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html); Windows: Docker Desktop with the WSL2 backend — GPU passthrough is built in with a current NVIDIA driver).

Use the prebuilt image from GHCR (published by CI):

```bash
mkdir -p models
curl -L --fail -o models/Qwen3-14B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf
docker run --rm -it --gpus all -v ./models:/models ghcr.io/feki-tech/llm-cpp-4070ti:latest
```

Or build locally with compose:

```bash
docker compose run --rm download     # fetch Qwen3-14B Q4_K_M into ./models (~9 GB)
docker compose build                 # multi-stage CUDA build (~15-30 min first time)
docker compose run --rm llm-chat     # interactive chat, fully GPU-offloaded
```

Pass any CLI options after the service name (they replace the default `-m`):

```bash
docker compose run --rm llm-chat -m /models/Qwen3-14B-Q4_K_M.gguf --bench
docker compose run --rm llm-chat -m /models/Qwen3-14B-Q4_K_M.gguf -c 16384 -kvq
```

The image targets Ada (`sm_89`) by default; for another GPU generation build with e.g. `docker compose build --build-arg CUDA_ARCHS=86`. Backends are loaded dynamically, so the same image also runs CPU-only (no `--gpus` flag) — handy for testing on machines without GPU passthrough.

## Usage

```
llm-chat -m model.gguf [options]

  -m   PATH   path to a .gguf model (required)
  -c   N      context size in tokens          (default: 8192)
  -ngl N      layers to offload to the GPU    (default: 99 = all)
  -t   F      sampling temperature            (default: 0.8)
  -sys TEXT   system prompt                   (default: none)
  -n   N      max tokens per reply            (default: -1 = unlimited)
  -md  PATH   draft model for speculative decoding (same tokenizer family)
  -nd  N      draft tokens per verification step   (default: 8)
  -fa  MODE   flash attention: auto|on|off    (default: auto)
  -kvq        quantize KV cache to q8_0 (halves KV VRAM, forces -fa on)
  --bench     run a speed benchmark and exit
```

Example with a system prompt and larger context:

```powershell
llm-chat.exe -m models\Qwen3-14B-Q4_K_M.gguf -c 16384 -sys "You are a concise coding assistant."
```

Exit with an empty line. Each reply ends with `[N tokens in Xs — Y tok/s]`.

Measure raw speed on your hardware:

```powershell
llm-chat.exe -m models\Qwen3-14B-Q4_K_M.gguf --bench
```

## Speculative decoding (turbo mode)

Pair Qwen3-14B with a tiny Qwen3-0.6B draft model: the draft proposes tokens, the 14B verifies them in a single batch. Every emitted token is still sampled from the 14B, so **output quality is unchanged** — but generation gets up to ~1.5–2x faster (best on code and structured text). Both models fit comfortably in 16 GB (~12 GB total).

```powershell
.\scripts\download-model.ps1 -Model qwen3-0.6b     # ~640 MB draft model
llm-chat.exe -m models\Qwen3-14B-Q4_K_M.gguf -md models\Qwen3-0.6B-Q8_0.gguf
```

The stats line shows the draft acceptance rate: `[... tok/s, draft acceptance 71%]`. Tune `-nd` (draft length): higher helps when acceptance is high, hurts when it's low.

## Tuning for 16 GB VRAM

| Goal | What to do |
|---|---|
| Max quality | Qwen3-14B `Q5_K_M` (~10.5 GB), keep `-c 8192` |
| Max context | `-c 16384 -kvq` (q8_0 KV cache halves KV VRAM at ~no quality cost) |
| Max speed | Use `qwen3-8b` (`.\scripts\download-model.ps1 -Model qwen3-8b`) |
| Out of memory? | Add `-kvq`, reduce `-c`, or drop layers to CPU: `-ngl 35` |

Watch VRAM live with `nvidia-smi -l 1`.

## Project layout

```
CMakeLists.txt          # FetchContent-pins llama.cpp b9940, CUDA on by default
src/main.cpp            # the chat CLI (~250 lines, llama.cpp C API)
scripts/                # build + model download (PowerShell & bash)
Dockerfile              # multi-stage CUDA image (devel -> runtime, sm_89)
docker-compose.yml      # GPU-enabled chat + model download services
.github/workflows/      # CPU-only CI build (Windows + Linux)
```

## Swap in any other GGUF

Any chat-tuned GGUF works — the chat template is read from the model file:

```powershell
llm-chat.exe -m path\to\any-model.gguf
```

Good 16 GB alternatives: Gemma 3 12B QAT, Phi-4 14B, Mistral Small (IQ4_XS).

## License

MIT — llama.cpp is MIT-licensed; model weights carry their own licenses (Qwen3: Apache-2.0).
