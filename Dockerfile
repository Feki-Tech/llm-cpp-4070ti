# syntax=docker/dockerfile:1
# Multi-stage CUDA build for llm-chat, targeting Ada (RTX 4070 Ti SUPER).

ARG CUDA_VERSION=12.4.1

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY CMakeLists.txt .
COPY src/ src/

# 89 = Ada Lovelace (RTX 40xx). Single arch keeps compile time reasonable.
# GGML_BACKEND_DL: backends are dlopened at runtime -> CUDA when the GPU is
# passed through, automatic CPU fallback otherwise (no hard libcuda link).
ARG CUDA_ARCHS=89
RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLM_CUDA=ON \
        -DGGML_BACKEND_DL=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS} \
    && cmake --build build --parallel 4 \
    && mkdir -p /out/lib \
    && cp build/bin/llm-chat /out/ \
    && find build -name '*.so*' -exec cp -P {} /out/lib/ \;

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /out/llm-chat /opt/llm/llm-chat
COPY --from=build /out/lib/ /opt/llm/

# dynamic ggml backends are discovered in the executable's own directory
ENV LD_LIBRARY_PATH=/opt/llm

VOLUME /models
ENTRYPOINT ["/opt/llm/llm-chat"]
CMD ["-m", "/models/Qwen3-14B-Q4_K_M.gguf"]
