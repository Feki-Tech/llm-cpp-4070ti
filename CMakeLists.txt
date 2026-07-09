cmake_minimum_required(VERSION 3.21)
project(llm-chat LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Enable CUDA acceleration (requires NVIDIA CUDA Toolkit 12.x)
option(LLM_CUDA "Build with CUDA acceleration" ON)

include(FetchContent)

set(GGML_CUDA            ${LLM_CUDA} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF         CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF         CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF         CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF         CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF         CACHE BOOL "" FORCE)

# Pinned llama.cpp release (b9940, 2026-07-09) for reproducible builds
FetchContent_Declare(
    llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG        b9940
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(llama_cpp)

add_executable(llm-chat src/main.cpp)
target_link_libraries(llm-chat PRIVATE llama)
