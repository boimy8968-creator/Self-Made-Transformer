cmake_minimum_required(VERSION 3.18)
project(CUDA_Engine_ViT LANGUAGES CXX CUDA)

# C++ and CUDA language standards
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# NVCC architecture target strictly set to sm_89 (Ada Lovelace, RTX 4060)
set(CMAKE_CUDA_ARCHITECTURES 89)

# Standard GCC compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -std=c++17 -Wall -pthread")

# Standard NVCC compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_89 -O3 -std=c++17 --default-stream per-thread -Xcompiler -Wall -Xcompiler -pthread")

find_package(CUDAToolkit REQUIRED)
include_directories(${CUDAToolkit_INCLUDE_DIRS})

# Source files
file(GLOB_RECURSE CORE_SRC "core/*.cu" "core/*.cpp")
file(GLOB_RECURSE LAYERS_SRC "layers/*.cu" "layers/*.cpp")
file(GLOB_RECURSE TRAINING_SRC "training/*.cu" "training/*.cpp")
file(GLOB_RECURSE DATA_SRC "data/*.cu" "data/*.cpp")
file(GLOB_RECURSE INFERENCE_SRC "inference/*.cu" "inference/*.cpp")

list(REMOVE_ITEM TRAINING_SRC "${CMAKE_CURRENT_SOURCE_DIR}/training/train_loop.cu")

# Main executable
add_executable(cuda_engine main.cu ${CORE_SRC} ${LAYERS_SRC} ${TRAINING_SRC} ${DATA_SRC} ${INFERENCE_SRC})
set_target_properties(cuda_engine PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Training executable
add_executable(train_loop training/train_loop.cu ${CORE_SRC} ${LAYERS_SRC} ${TRAINING_SRC} ${DATA_SRC} ${INFERENCE_SRC})
set_target_properties(train_loop PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

# Tools executable
add_executable(preprocess tools/preprocess.cpp data/tokenizer.cpp)
