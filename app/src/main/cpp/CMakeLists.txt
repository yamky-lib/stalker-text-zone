cmake_minimum_required(VERSION 3.22.1)
project(gemma_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Максимальная оптимизация скорости и вырезание отладочных символов
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -DNDEBUG -fvisibility=hidden")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG -fvisibility=hidden")

# Настройки llama.cpp / ggml для единого .so без лишних зависимостей
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

# Оптимизации под мобильный ARM64 (Snapdragon / Dimensity / Exynos)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP ON CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE) # Главное ускорение матриц Q4_0 / Q4_K_M на ARM
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+i8mm+fp16" CACHE STRING "" FORCE)

# Подключаем исходники llama.cpp
add_subdirectory(llama.cpp)

# Собираем вашу единую JNI-библиотеку libgemma-jni.so
add_library(gemma-jni SHARED
    gemma_jni.cpp
)

target_include_directories(gemma-jni PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common
)

# Линкуем llama, ggml и системные библиотеки Android
find_library(LOG_LIB log)
find_library(ANDROID_LIB android)

target_link_libraries(gemma-jni PRIVATE
    llama
    ggml
    ${LOG_LIB}
    ${ANDROID_LIB}
)

# Уменьшаем размер итогового .so (strip)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_custom_command(TARGET gemma-jni POST_BUILD
        COMMAND ${CMAKE_STRIP} --strip-unneeded $<TARGET_FILE:gemma-jni>
    )
endif()
