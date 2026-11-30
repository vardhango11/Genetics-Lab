cmake_minimum_required(VERSION 3.20)
project(PrivacyAwareCUDA_GWAS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Check for CUDA compiler availability without failing on non-CUDA systems
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    message(STATUS "=== CUDA Toolchain Detected ===")
    message(STATUS "CUDA Compiler (nvcc):    ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA Compiler Version:   ${CMAKE_CUDA_COMPILER_VERSION}")

    # Default to sm_89 for NVIDIA RTX 2000 Ada Generation, allow override via CLI
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
    message(STATUS "Target Architecture:     sm_${CMAKE_CUDA_ARCHITECTURES}")

    # Build types and diagnostic flags
    set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0 -Xcompiler -Wall,-Wextra --expt-relaxed-constexpr")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -Xcompiler -O3,-Wall --expt-relaxed-constexpr")

    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    message(STATUS "Build Type:              ${CMAKE_BUILD_TYPE}")

    # Output directory for compiled binaries
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

    # Common includes
    include_directories(${CMAKE_CURRENT_SOURCE_DIR})
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/common)

    # Find CUDA libraries (cuBLAS, cuSOLVER)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        message(STATUS "Found CUDAToolkit:       ${CUDAToolkit_VERSION}")
    else()
        message(STATUS "CUDAToolkit package not found; using default CUDA runtime")
    endif()

    # Common CUDA library source
    set(COMMON_CUDA_SRCS common/gpu_context.cu)

    # Diagnostic device check utility
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/device_check.cu")
        add_executable(device_check device_check.cu ${COMMON_CUDA_SRCS})
        target_include_directories(device_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/common)
        message(STATUS "Configured target:       device_check")
    endif()

    # GPU staging smoke test utility
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/staging_smoke.cu")
        add_executable(staging_smoke staging_smoke.cu ${COMMON_CUDA_SRCS})
        target_include_directories(staging_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/common)
        if(TARGET CUDA::cublas)
            target_link_libraries(staging_smoke PRIVATE CUDA::cublas)
        endif()
        if(TARGET CUDA::cusolver)
            target_link_libraries(staging_smoke PRIVATE CUDA::cusolver)
        endif()
        message(STATUS "Configured target:       staging_smoke")
    endif()

    # Production Linear GWAS executable
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/linear_gwas.cu" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/linear_gwas_main.cu")
        add_executable(linear_gwas linear_gwas_main.cu linear_gwas.cu ${COMMON_CUDA_SRCS})
        target_include_directories(linear_gwas PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/common)
        if(TARGET CUDA::cublas)
            target_link_libraries(linear_gwas PRIVATE CUDA::cublas)
        endif()
        if(TARGET CUDA::cusolver)
            target_link_libraries(linear_gwas PRIVATE CUDA::cusolver)
        endif()
        # Also provide alias target cuda_linear_gwas
        add_custom_target(cuda_linear_gwas DEPENDS linear_gwas)
        message(STATUS "Configured target:       linear_gwas")
    endif()

    # Production Logistic GWAS executable
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/logistic_gwas.cu" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/logistic_gwas_main.cu")
        add_executable(logistic_gwas logistic_gwas_main.cu logistic_gwas.cu ${COMMON_CUDA_SRCS})
        target_include_directories(logistic_gwas PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/common)
        if(TARGET CUDA::cublas)
            target_link_libraries(logistic_gwas PRIVATE CUDA::cublas)
        endif()
        if(TARGET CUDA::cusolver)
            target_link_libraries(logistic_gwas PRIVATE CUDA::cusolver)
        endif()
        add_custom_target(cuda_logistic_gwas DEPENDS logistic_gwas)
        message(STATUS "Configured target:       logistic_gwas")
    endif()

else()
    message(STATUS "===========================================================")
    message(STATUS "Notice: No CUDA compiler (nvcc) found on this host.")
    message(STATUS "Host identified as development laptop (CPU-only mode).")
    message(STATUS "CUDA targets (device_check, staging_smoke, GWAS kernels) are skipped.")
    message(STATUS "CUDA toolchain verification is deferred to lab workstation.")
    message(STATUS "===========================================================")
endif()
