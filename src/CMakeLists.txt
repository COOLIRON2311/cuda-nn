cmake_minimum_required(VERSION 3.10.0)
project(nn VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)

find_package(CUDAToolkit REQUIRED)
find_package(BLAS REQUIRED)

add_executable(nn
    main.cpp demo.cu util.cpp
    cpu_model.cpp
    gpu_model.cu
    diff.cu einsum.cu
    sigmoid.cu w2_dsigma.cu
)

target_compile_options(nn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-mavx>
)

target_link_libraries(nn
    BLAS::BLAS
    CUDA::cublas
)
