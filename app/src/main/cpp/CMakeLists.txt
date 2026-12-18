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

# Выбор API llama.cpp:
#   JNI_API_MASTER=1 — свежий master (llama_batch + llama_decode);
#   по умолчанию (0) — тег b13435 (llama_batch_ext_* + llama_process).
set(JNI_API_MASTER "0" CACHE STRING "1 = build against llama.cpp master API")
if(JNI_API_MASTER STREQUAL "1")
    add_compile_definitions(JNI_API_MASTER=1)
    message(STATUS "gemma_jni: сборка под API master (llama_decode)")
else()
    message(STATUS "gemma_jni: сборка под API b13435 (llama_process)")
endif()

# libgemma_jni.so собирается вне CodeAssist (CI/ПК — см. BUILD_ANDROID.md рядом)
# и кладётся в app/src/main/jniLibs/arm64-v8a/.

add_library(gemma_jni SHARED llm_jni.cpp)

# Максимальная скорость + скрытые символы (JNI-экспорты остаются видимыми через
# -Wl,--export-dynamic? НЕТ: JNI-функции объявлены JNIEXPORT = default visibility,
# остальное прячется -fvisibility=hidden). Strip — на стороне CI/пакетирования.
target_compile_options(gemma_jni PRIVATE
    -O3
    -DNDEBUG
    -fvisibility=hidden
    -fexceptions
    -frtti
)

# Всё семейство статических библиотек ggml (ggml, ggml-base, ggml-cpu, ...)
# ПЛЮС libkleidiai.a: при GGML_CPU_KLEIDIAI=ON KleidiAI собирается ОТДЕЛЬНОЙ
# статической библиотекой, и без неё линковка падает на kai_*_sme2-символах.
# ВАЖНО: сборка llama.cpp должна быть сделана с теми же флагами (см. workflow):
# GGML_CPU_KLEIDIAI=ON ускоряет матмулию Q4_0/Q8_0 на ARM (ядра KleidiAI
# подставляет сам ggml-cpu; обёртке знать о них не нужно).
file(GLOB GGML_LIBS ${LLAMA_DIR}/libggml*.a)
file(GLOB KLEIDIAI_LIBS ${LLAMA_DIR}/libkleidiai*.a)

find_library(log-lib log)
# На теге b13435 common называется llama-common (libllama-common.a) и обёртке
# не нужен: llm_jni.cpp использует только API из llama.h. Линкуем llama + ggml.
# c++_static: единый .so без libc++_shared.so (проект не использует внешний STL).
# -fopenmp -static-openmp: ggml собран с GGML_OPENMP=ON, при линковке нужен
# статический libomp из NDK, иначе ld падает на __kmpc_*/omp_get_*-символах.
target_link_libraries(gemma_jni
    "-Wl,--start-group"
    ${LLAMA_DIR}/libllama.a
    ${GGML_LIBS}
    ${KLEIDIAI_LIBS}
    "-Wl,--end-group"
    -fopenmp
    -static-openmp
    -static-libstdc++
    ${log-lib}
)

# 16-КБ страницы (Android 15+): .so собирается выровненным, даже со старым NDK.
target_link_options(gemma_jni PRIVATE -Wl,-z,max-page-size=16384)
