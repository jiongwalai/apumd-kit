# Isolated CUDA kernel library carrying only the DPA1 small-system
# speedups on top of the production libdeepmd_op_pt (consumed by
# deepmd/kernels/cuda/*): the fused canonical energy/force chain, the
# compress tuning-table/route operators and the route-selecting twin of
# graph_fitting_energy_gradient.
#
# Deliberately NOT mixed into deepmd_op_pt: the production PT op library
# keeps building exactly as upstream, and this MODULE must not re-def any
# operator that libdeepmd_op_pt already provides -- duplicate schema
# registration aborts the process when both libraries are loaded.
#
# Buildable only against a CUDA-enabled PyTorch (needs ATen CUDA headers and
# libtorch_cuda): guarded by TORCH_CUDA_LIBRARIES, which TorchConfig
# populates only for CUDA builds of torch.  When the guard fails the
# directory is skipped and the Python side falls back to its reference path
# (deepmd.kernels.cuda.*.op_available reports False).

option(
  DEEPMD_BUILD_KERNELS_CUDA
  "Build the isolated deepmd_kernels_cuda library (DPA1 graph kernels)"
  ON)

if(NOT USE_CUDA_TOOLKIT)
  message(STATUS "deepmd_kernels_cuda: USE_CUDA_TOOLKIT off, skipping")
  return()
endif()
if(NOT DEEPMD_BUILD_KERNELS_CUDA)
  message(STATUS "deepmd_kernels_cuda: disabled via DEEPMD_BUILD_KERNELS_CUDA")
  return()
endif()
if(NOT TORCH_CUDA_LIBRARIES)
  message(
    STATUS
      "deepmd_kernels_cuda: PyTorch build has no CUDA support, skipping"
  )
  return()
endif()

find_package(CUDAToolkit REQUIRED)

# The CUDA language is scoped to this directory; the production op library
# and the TF stack enable it in their own scopes.
enable_language(CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # Default to the build host GPU(s); override with
  # -DCMAKE_CUDA_ARCHITECTURES=70 (V100) or "all" for a distributable wheel.
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

set(
  KERNELS_CUDA_SRC
  dpa1_graph_compress.cu
  dpa1_canonical_energy_force.cu
  dpa1_zbl_switch.cu
  graph_fitting.cu
)

# The compressed DPA1 kernels form a compile-time grid over the channel
# width, their launch-bound, row-split and gate-slot variants multiplying
# inside one header. The width specializations are generated from
# dpa1_shard.cu.in (P2b.4) -- one translation unit per width, as the
# hand-written dpa1_graph_compress_c*.cu sources were -- so that nvcc
# compiles them in parallel; the generated sources define exactly the
# symbols the hand-written ones defined (DPA1_COMPRESS_DEFINE_CHANNEL).
set(DPA1_COMPRESS_SHARD_SRC)
set(DPA1_COMPRESS_GENERATED_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/dpa1_compress_shards")
file(MAKE_DIRECTORY "${DPA1_COMPRESS_GENERATED_DIR}")
foreach(DPA1_SHARD_WIDTH IN ITEMS 8 16 32 64 128 256)
  set(DPA1_SHARD
      "${DPA1_COMPRESS_GENERATED_DIR}/dpa1_graph_compress_c${DPA1_SHARD_WIDTH}.cu"
  )
  set(DPA1_SHARD_INSTANTIATIONS
      "DPA1_COMPRESS_DEFINE_CHANNEL(${DPA1_SHARD_WIDTH})")
  configure_file(dpa1_shard.cu.in "${DPA1_SHARD}" @ONLY)
  set_property(
    SOURCE "${DPA1_SHARD}"
    APPEND
    PROPERTY OBJECT_DEPENDS
             "${CMAKE_CURRENT_SOURCE_DIR}/dpa1_graph_compress_kernel.cuh"
             "${CMAKE_CURRENT_SOURCE_DIR}/dpa1_graph_compress_launch.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/dpa1_graph_compress_tuning.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/dpa1_moment_basis.cuh")
  list(APPEND DPA1_COMPRESS_SHARD_SRC "${DPA1_SHARD}")
endforeach()
unset(DPA1_SHARD)
unset(DPA1_SHARD_INSTANTIATIONS)
unset(DPA1_SHARD_WIDTH)
unset(DPA1_COMPRESS_GENERATED_DIR)
list(APPEND KERNELS_CUDA_SRC ${DPA1_COMPRESS_SHARD_SRC})

add_library(deepmd_kernels_cuda MODULE ${KERNELS_CUDA_SRC})
set_target_properties(
  deepmd_kernels_cuda
  PROPERTIES OUTPUT_NAME deepmd_kernels_cuda
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
)
# The lmax = 2/3/4 compressed kernels (basis_dim 9/16/25) are an
# experimental implementation; their template instances are disabled by
# default (the kernel header guards the dispatch with
# DEEPMD_ENABLE_DPA1_HIGH_LMAX, and this option turns the guard on for
# the whole library: the shards then instantiate the wider basis
# specializations of every scan).
option(
  DEEPMD_ENABLE_DPA1_HIGH_LMAX
  "Instantiate the experimental lmax>1 compressed DPA1 kernels"
  OFF)
if(DEEPMD_ENABLE_DPA1_HIGH_LMAX)
  target_compile_definitions(deepmd_kernels_cuda PRIVATE
                             DEEPMD_ENABLE_DPA1_HIGH_LMAX=1)
endif()

target_include_directories(
  deepmd_kernels_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(deepmd_kernels_cuda PRIVATE ${TORCH_LIBRARIES}
                                                  CUDA::cublas)
# Match the production op library's CXX11 ABI choice for torch (OP_CXX_ABI_PT
# is computed by the top-level CMakeLists from TORCH_CXX_FLAGS).
target_compile_definitions(
  deepmd_kernels_cuda
  PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_PT}>"
         "$<$<COMPILE_LANGUAGE:CUDA>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_PT}>"
)
# The generated width shards keep the hand-written sources' per-file flags.
set_source_files_properties(
  ${DPA1_COMPRESS_SHARD_SRC}
  PROPERTIES COMPILE_OPTIONS "--use_fast_math"
)
if(APPLE)
  set_target_properties(deepmd_kernels_cuda PROPERTIES INSTALL_RPATH
                                                       "@loader_path")
else()
  set_target_properties(deepmd_kernels_cuda PROPERTIES INSTALL_RPATH
                                                       "$ORIGIN")
endif()
# Same reasoning as deepmd_op_pt: resolve dependencies from deepmd/lib first
# (old-style DT_RPATH), not from the build environment.
set_property(TARGET deepmd_kernels_cuda PROPERTY INSTALL_RPATH_USE_LINK_PATH
                                                 OFF)
set_property(TARGET deepmd_kernels_cuda PROPERTY BUILD_RPATH_USE_ORIGIN ON)
set_property(TARGET deepmd_kernels_cuda PROPERTY SKIP_BUILD_RPATH ON)
target_link_options(deepmd_kernels_cuda PRIVATE "-Wl,--disable-new-dtags")

if(BUILD_PY_IF)
  install(TARGETS deepmd_kernels_cuda DESTINATION deepmd/lib/)
else(BUILD_PY_IF)
  install(TARGETS deepmd_kernels_cuda DESTINATION lib/)
endif(BUILD_PY_IF)

message(STATUS "deepmd_kernels_cuda: building isolated CUDA kernel library")
