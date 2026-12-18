cmake_minimum_required(VERSION 3.22)
project(gemma_jni CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# LLAMA_DIR — каталог со статическими библиотеками (libllama.a, libggml*.a).
# LLAMA_SRC — каталог ИСХОДНИКОВ llama.cpp: заголовки живут там (include/, ggml/include/),
# в каталоге сборки их нет. Передаётся из CI: -DLLAMA_SRC=$PWD/llama-src
if(NOT LLAMA_DIR)
    message(FATAL_ERROR "Укажите -DLLAMA_DIR=<каталог со статическими .a llama.cpp>")
endif()

if(LLAMA_SRC)
    include_directories(${LLAMA_SRC}/include ${LLAMA_SRC}/ggml/include)
else()
    # Локальная сборка с make install (заголовки лежат рядом с .a).
    include_directories(${LLAMA_DIR}/include)
endif()

# libgemma_jni.so собирается вне CodeAssist (CI/ПК — см. BUILD_ANDROID.md рядом)
# и кладётся в app/src/main/jniLibs/arm64-v8a/.

add_library(gemma_jni SHARED llm_jni.cpp)

# Всё семейство статических библиотек ggml (ggml, ggml-base, ggml-cpu, ...):
# llama зависит от них, без них .so не загрузится на устройстве.
file(GLOB GGML_LIBS ${LLAMA_DIR}/libggml*.a)

find_library(log-lib log)
# На теге b13435 common называется llama-common (libllama-common.a) и обёртке
# не нужен: llm_jni.cpp использует только API из llama.h. Линкуем llama + ggml.
target_link_libraries(gemma_jni
    "-Wl,--start-group"
    ${LLAMA_DIR}/libllama.a
    ${GGML_LIBS}
    "-Wl,--end-group"
    ${log-lib}
)

# 16-КБ страницы (Android 15+): .so собирается выровненным, даже со старым NDK.
target_link_options(gemma_jni PRIVATE -Wl,-z,max-page-size=16384)

target_compile_options(gemma_jni PRIVATE -O3 -fexceptions -frtti)
