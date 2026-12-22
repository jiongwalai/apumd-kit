// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Torch bindings and runtime dispatch of the compressed DPA1 CUDA descriptor.
//
// The CUDA kernels are instantiated in one translation unit per channel width.
// This translation unit only validates tensors, builds the plain launch
// argument bundle, dispatches by width, and registers the operators.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "dpa1_graph_compress_launch.h"
#include "dpa1_graph_compress_tuning.h"

#ifndef DEEPMD_ENABLE_DPA1_HIGH_LMAX
#define DEEPMD_ENABLE_DPA1_HIGH_LMAX 0
#endif

namespace {

using deepmd_dpa1_compress::Arguments;
using deepmd_dpa1_compress::IndexKind;

cudaError_t dispatch_width(int width,
                           bool backward,
                           const Arguments& arguments,
                           cudaStream_t stream) {
#define DPA1_COMPRESS_DISPATCH(width_value)                                 \
  if (width == width_value) {                                               \
    return backward ? deepmd_dpa1_compress::launch_backward_c##width_value( \
                          arguments, stream)                                \
                    : deepmd_dpa1_compress::launch_forward_c##width_value(  \
                          arguments, stream);                               \
  }
  DPA1_COMPRESS_FOR_EACH_CHANNEL(DPA1_COMPRESS_DISPATCH)
#undef DPA1_COMPRESS_DISPATCH
  TORCH_CHECK(false, "dpa1_graph_compress: unsupported width ", width);
  return cudaErrorInvalidValue;
}

void check_launch(const char* operation, const cudaError_t error) {
  TORCH_CHECK(error == cudaSuccess, operation, ": ", cudaGetErrorString(error));
}

// The type count every operator of the compressed scans agrees on (P3.6): the
// gate table is the indexed artifact -- ``T`` rows for a one-sided gate and
// ``T^2`` rows for the type-pair gate -- so its row count is the single
// source of the pair stride ``center * T + neighbor``. The type-embedding
// table may carry a padding row above ``T`` (the canonical ABI passes
// ``ntypes + 1`` rows); deriving the stride from it read past the gate rows.
int gate_table_type_count(const torch::Tensor& gate_table,
                          bool type_one_side) {
  const int ntypes = deepmd_dpa1_compress::gate_table_type_count(
      gate_table.size(0), type_one_side);
  TORCH_CHECK(ntypes > 0,
              "dpa1_graph_compress: the gate table must hold T (one-sided) or "
              "T^2 (type-pair) rows, got ",
              gate_table.size(0));
  return ntypes;
}

IndexKind index_kind_from_tensor(const torch::Tensor& tensor) {
  if (tensor.scalar_type() == torch::kInt32) {
    return IndexKind::kInt32;
  }
  if (tensor.scalar_type() == torch::kUInt32) {
    return IndexKind::kUInt32;
  }
  return IndexKind::kInt64;
}

// S1: the radial table arrives either as the production fp32 rows
// ``(S, 6 * width)`` or as the packed mixed-precision rows of the small
// table ``(S', 16 * width)`` -- one uint8 byte per half of the layout's
// fp32/fp16 words, so the width follows the dtype. The dtype is the format
// flag; every consumer below dispatches on it and the fp32 path keeps its
// bits.
int table_width_of(const torch::Tensor& table) {
  if (table.scalar_type() == torch::kUInt8) {
    return static_cast<int>(table.size(1) / 16);
  }
  return static_cast<int>(table.size(1) / 6);
}

const void* index_data_ptr(const torch::Tensor& tensor, IndexKind kind) {
  switch (kind) {
    case IndexKind::kInt32:
      return static_cast<const void*>(tensor.data_ptr<int>());
    case IndexKind::kUInt32:
      return static_cast<const void*>(tensor.data_ptr<std::uint32_t>());
    case IndexKind::kInt64:
      return static_cast<const void*>(tensor.data_ptr<long>());
  }
  TORCH_CHECK(false, "dpa1_graph_compress: unsupported index kind");
  return nullptr;
}

// Compute the per-graph type bitmap (P2b.2) of a canonical unmasked graph
// when the folded / slotted scan variants are enabled for it: the scans then
// pick the slot bracket the system's type count serves on the device. The
// returned tensor must outlive the launches that read it.
torch::Tensor maybe_type_present(Arguments& arguments,
                                 const torch::TensorOptions& options,
                                 cudaStream_t stream) {
  torch::Tensor present;
  if (arguments.canonical && !arguments.masked &&
      deepmd_dpa1_compress::compress_env_flag("DP_COMPRESS_SCAN_VARIANTS",
                                              /*default_value=*/false) &&
      arguments.type_count >= 1 && arguments.type_count <= 32 &&
      arguments.node_count > 0) {
    present = torch::zeros({1}, options.dtype(torch::kInt32));
    deepmd_dpa1_compress::launch_type_present(
        arguments.node_count, arguments.atype,
        reinterpret_cast<unsigned int*>(present.data_ptr<int32_t>()), stream);
    arguments.type_present =
        reinterpret_cast<const unsigned int*>(present.data_ptr<int32_t>());
  }
  return present;
}

Arguments make_common_arguments(long node_count,
                                int basis_dim,
                                int type_count,
                                bool one_side,
                                bool apumd,
                                bool smooth,
                                int axis,
                                bool canonical,
                                float rcut,
                                float rcut_smooth,
                                float protection,
                                float inverse_neighbors,
                                float lower,
                                float upper,
                                float table_max,
                                float stride0,
                                float stride1,
                                const torch::Tensor& edge_vec,
                                const torch::Tensor& edge_index,
                                const torch::Tensor& edge_mask,
                                const torch::Tensor& destination_order,
                                const torch::Tensor& destination_row_ptr,
                                const torch::Tensor& atype,
                                const torch::Tensor& average,
                                const torch::Tensor& inverse_stddev,
                                const torch::Tensor& degree_gain,
                                const torch::Tensor& table,
                                const torch::Tensor& gate_table) {
  const int device = edge_vec.get_device();
  const cudaDeviceProp* properties = at::cuda::getDeviceProperties(device);
  TORCH_CHECK(properties != nullptr,
              "dpa1_graph_compress: cannot query CUDA device properties");

  Arguments arguments;
  arguments.node_count = node_count;
  arguments.edge_count = edge_vec.size(0);
  arguments.device = device;
  arguments.device_major = properties->major;
  arguments.multiprocessor_count = properties->multiProcessorCount;
  arguments.basis_dim = basis_dim;
  arguments.type_count = type_count;
  arguments.axis = axis;
  arguments.one_side = one_side;
  arguments.apumd = apumd;
  arguments.smooth = smooth;
  arguments.canonical = canonical;
  arguments.masked = edge_mask.numel() != 0;
  arguments.index_kind = index_kind_from_tensor(edge_index);
  arguments.prefetch_bonds = deepmd_dpa1_compress::compress_prefetches_bonds(
      canonical && edge_mask.numel() == 0, edge_vec.size(0),
      static_cast<long>(properties->l2CacheSize));
  arguments.rcut = rcut;
  arguments.rcut_smooth = rcut_smooth;
  arguments.protection = protection;
  arguments.inverse_neighbors = inverse_neighbors;
  arguments.lower = lower;
  arguments.upper = upper;
  arguments.table_max = table_max;
  arguments.stride0 = stride0;
  arguments.stride1 = stride1;
  arguments.edge_vec = edge_vec.data_ptr<float>();
  arguments.edge_index = index_data_ptr(edge_index, arguments.index_kind);
  arguments.edge_mask = arguments.masked ? edge_mask.data_ptr<bool>() : nullptr;
  arguments.destination_order =
      destination_order.numel() == 0
          ? nullptr
          : index_data_ptr(destination_order, arguments.index_kind);
  arguments.destination_row_ptr = destination_row_ptr.data_ptr<long>();
  arguments.atype = atype.data_ptr<long>();
  arguments.average = average.data_ptr<float>();
  arguments.inverse_stddev = inverse_stddev.data_ptr<float>();
  arguments.degree_gain =
      degree_gain.numel() == 0 ? nullptr : degree_gain.data_ptr<float>();
  if (table.scalar_type() == torch::kUInt8) {
    arguments.table = nullptr;
    arguments.table_small = table.data_ptr<uint8_t>();
  } else {
    arguments.table = table.data_ptr<float>();
  }
  arguments.gate_table = gate_table.data_ptr<float>();
  return arguments;
}

void validate_inputs(const torch::Tensor& edge_vec,
                     const torch::Tensor& edge_index,
                     const torch::Tensor& edge_mask,
                     const torch::Tensor& destination_order,
                     const torch::Tensor& destination_row_ptr,
                     const torch::Tensor& atype,
                     const torch::Tensor& average,
                     const torch::Tensor& inverse_stddev,
                     const torch::Tensor& table,
                     const torch::Tensor& gate_table,
                     int width,
                     int axis) {
  TORCH_CHECK(edge_vec.is_cuda() && edge_index.is_cuda() &&
                  edge_mask.is_cuda() && destination_order.is_cuda() &&
                  destination_row_ptr.is_cuda() && atype.is_cuda() &&
                  average.is_cuda() && inverse_stddev.is_cuda() &&
                  table.is_cuda() && gate_table.is_cuda(),
              "dpa1_graph_compress: inputs must be CUDA tensors");
  TORCH_CHECK(
      edge_vec.is_contiguous() && edge_index.is_contiguous() &&
          edge_mask.is_contiguous() && destination_order.is_contiguous() &&
          destination_row_ptr.is_contiguous() && atype.is_contiguous() &&
          average.is_contiguous() && inverse_stddev.is_contiguous() &&
          table.is_contiguous() && gate_table.is_contiguous(),
      "dpa1_graph_compress: inputs must be contiguous");
  TORCH_CHECK(edge_index.scalar_type() == torch::kInt32 ||
                  edge_index.scalar_type() == torch::kUInt32 ||
                  edge_index.scalar_type() == torch::kInt64,
              "dpa1_graph_compress: edge_index must be int32, uint32, or "
              "int64");
  TORCH_CHECK(destination_order.scalar_type() == edge_index.scalar_type(),
              "dpa1_graph_compress: destination_order must match the "
              "edge_index dtype");
  TORCH_CHECK(edge_mask.scalar_type() == torch::kBool,
              "dpa1_graph_compress: edge_mask must be bool");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64,
              "dpa1_graph_compress: atype must be int64");
  TORCH_CHECK(destination_row_ptr.scalar_type() == torch::kInt64,
              "dpa1_graph_compress: destination_row_ptr must be int64");
  TORCH_CHECK(average.scalar_type() == torch::kFloat32 &&
                  inverse_stddev.scalar_type() == torch::kFloat32 &&
                  gate_table.scalar_type() == torch::kFloat32,
              "dpa1_graph_compress: statistics and gate tables must be fp32");
  TORCH_CHECK(
      table.dim() == 2 &&
          (table.scalar_type() == torch::kFloat32 ||
           table.scalar_type() == torch::kUInt8) &&
          (table.scalar_type() == torch::kUInt8
               ? table.size(1) % 16 == 0
               : table.size(1) % 6 == 0),
      "dpa1_graph_compress: the radial table must be fp32 (S, 6 * width) or "
      "the packed uint8 small table (S, 16 * width)");
  TORCH_CHECK(axis > 0 && axis <= deepmd_dpa1_compress::kMaxAxis &&
                  axis <= width,
              "dpa1_graph_compress: axis must be in [1, min(",
              deepmd_dpa1_compress::kMaxAxis, ", width)]");
}

}  // namespace

namespace deepmd_dpa1_compress {

// Per-graph type bitmap (P2b.2): one word, bit t set when a node of type t
// is present. The scans of the folded / slotted family read it on the
// device and pick the candidate that serves the system's type count
// themselves, so the launch sequence of an evaluation stays fixed whatever
// the types turn out to be (CUDA-graph replay keeps its capture).
__global__ void type_present_kernel(long node_count,
                                    const long* __restrict__ atype,
                                    unsigned int* __restrict__ present) {
  const long stride = static_cast<long>(blockDim.x) * gridDim.x;
  unsigned int word = 0u;
  for (long node = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
       node < node_count;
       node += stride) {
    const int type = static_cast<int>(atype[node]);
    if (type >= 0 && type < 32) {
      word |= 1u << type;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    word |= __shfl_down_sync(0xffffffffu, word, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicOr(present, word);
  }
}

void launch_type_present(long node_count,
                         const long* atype,
                         unsigned int* present,
                         cudaStream_t stream) {
  const int blocks = static_cast<int>(
      std::min<long>(1024, (node_count + 255) / 256));
  type_present_kernel<<<std::max(blocks, 1), 256, 0, stream>>>(node_count, atype,
                                                               present);
}

}  // namespace deepmd_dpa1_compress

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dpa1_graph_compress(
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor type_embedding,
    torch::Tensor average,
    torch::Tensor inverse_stddev,
    torch::Tensor degree_gain,
    torch::Tensor table,
    torch::Tensor gate_table,
    int64_t type_one_side,
    int64_t concatenate_type_embedding,
    int64_t write_rotation,
    int64_t smooth,
    int64_t axis,
    bool canonical,
    double lower,
    double upper,
    double table_max,
    double stride0,
    double stride1,
    double rcut,
    double rcut_smooth,
    double protection,
    double neighbors,
    int64_t basis_dim) {
  const long node_count = atype.size(0);
  const int width = table_width_of(table);
  validate_inputs(edge_vec, edge_index, edge_mask, destination_order,
                  destination_row_ptr, atype, average, inverse_stddev, table,
                  gate_table, width, static_cast<int>(axis));
  TORCH_CHECK(type_embedding.is_cuda() && type_embedding.is_contiguous() &&
                  type_embedding.scalar_type() == torch::kFloat32,
              "dpa1_graph_compress: type_embedding must be contiguous fp32 "
              "on CUDA");
#if DEEPMD_ENABLE_DPA1_HIGH_LMAX
  TORCH_CHECK(
      basis_dim == 4 || basis_dim == 9 || basis_dim == 16 || basis_dim == 25,
      "dpa1_graph_compress: basis_dim must be 4, 9, 16, or 25");
  TORCH_CHECK(basis_dim <= 9 || (width >= 16 && width <= 128),
              "dpa1_graph_compress: basis_dim 16 and 25 require width 16, 32, "
              "64, or 128");
#else
  TORCH_CHECK(
      basis_dim == 4,
      "dpa1_graph_compress: this build instantiates only lmax=1; rebuild "
      "with DEEPMD_ENABLE_DPA1_HIGH_LMAX=ON for lmax=2/3/4");
#endif
  const int degree_gain_size =
      basis_dim == 4 ? 0 : (basis_dim == 9 ? 1 : (basis_dim == 16 ? 2 : 3));
  TORCH_CHECK(degree_gain.is_contiguous() &&
                  degree_gain.scalar_type() == torch::kFloat32 &&
                  degree_gain.numel() == degree_gain_size,
              "dpa1_graph_compress: degree_gain has an invalid shape or dtype");
  // P3.6: the pair stride follows the gate table's row count (see
  // gate_table_type_count); the type-embedding table may pad one row.
  const int ntypes = gate_table_type_count(gate_table, type_one_side == 1);
  TORCH_CHECK(type_embedding.size(0) >= ntypes,
              "dpa1_graph_compress: the type-embedding table must cover the "
              "gate table's ",
              ntypes, " types, got ", type_embedding.size(0), " rows");
  const int type_embedding_dim = static_cast<int>(type_embedding.size(1));
  const int output_dim = width * static_cast<int>(axis) +
                         (concatenate_type_embedding ? type_embedding_dim : 0);
  auto options = edge_vec.options().dtype(torch::kFloat32);
  auto descriptor = torch::empty({node_count, output_dim}, options);
  auto rotation =
      torch::empty({write_rotation ? node_count : 0, width, 3}, options);
  auto moment = torch::empty({node_count, basis_dim, width}, options);
  if (node_count == 0) {
    return {descriptor, rotation, moment};
  }
  const auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  const auto stream = at::cuda::getCurrentCUDAStream();
  Arguments arguments = make_common_arguments(
      node_count, static_cast<int>(basis_dim), ntypes, type_one_side == 1,
      type_one_side == 2, smooth != 0, static_cast<int>(axis), canonical,
      static_cast<float>(rcut),
      static_cast<float>(rcut_smooth), static_cast<float>(protection),
      static_cast<float>(1.0 / neighbors), static_cast<float>(lower),
      static_cast<float>(upper), static_cast<float>(table_max),
      static_cast<float>(stride0), static_cast<float>(stride1), edge_vec_float,
      edge_index, edge_mask, destination_order, destination_row_ptr, atype,
      average, inverse_stddev, degree_gain, table, gate_table);
  arguments.concatenate_type_embedding = concatenate_type_embedding != 0;
  arguments.write_rotation = write_rotation != 0;
  arguments.type_embedding_dim = type_embedding_dim;
  arguments.type_embedding = type_embedding.data_ptr<float>();
  arguments.descriptor = descriptor.data_ptr<float>();
  arguments.rotation = write_rotation ? rotation.data_ptr<float>() : nullptr;
  arguments.moment_out = moment.data_ptr<float>();
  const torch::Tensor type_present =
      maybe_type_present(arguments, edge_vec.options(), stream);
  check_launch("dpa1_graph_compress forward",
               dispatch_width(width, false, arguments, stream));
  return {descriptor, rotation, moment};
}

torch::Tensor dpa1_graph_compress_backward(
    torch::Tensor descriptor_gradient,
    std::optional<torch::Tensor> rotation_gradient,
    torch::Tensor moment,
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor average,
    torch::Tensor inverse_stddev,
    torch::Tensor degree_gain,
    torch::Tensor table,
    torch::Tensor gate_table,
    int64_t type_one_side,
    int64_t smooth,
    int64_t axis,
    bool canonical,
    double lower,
    double upper,
    double table_max,
    double stride0,
    double stride1,
    double rcut,
    double rcut_smooth,
    double protection,
    double neighbors) {
  const long node_count = atype.size(0);
  const int width = table_width_of(table);
  const int basis_dim = static_cast<int>(moment.size(1));
  validate_inputs(edge_vec, edge_index, edge_mask, destination_order,
                  destination_row_ptr, atype, average, inverse_stddev, table,
                  gate_table, width, static_cast<int>(axis));
#if DEEPMD_ENABLE_DPA1_HIGH_LMAX
  TORCH_CHECK(
      basis_dim == 4 || basis_dim == 9 || basis_dim == 16 || basis_dim == 25,
      "dpa1_graph_compress_backward: basis dimension must be 4, 9, "
      "16, or 25");
  TORCH_CHECK(
      basis_dim <= 9 || (width >= 16 && width <= 128),
      "dpa1_graph_compress_backward: basis dimensions 16 and 25 require "
      "width 16, 32, 64, or 128");
#else
  TORCH_CHECK(
      basis_dim == 4,
      "dpa1_graph_compress_backward: this build instantiates only lmax=1; "
      "rebuild with DEEPMD_ENABLE_DPA1_HIGH_LMAX=ON for lmax=2/3/4");
#endif
  if (node_count == 0) {
    return torch::zeros_like(edge_vec);
  }
  const int ntypes = gate_table_type_count(gate_table, type_one_side == 1);
  auto descriptor_gradient_float =
      descriptor_gradient.to(torch::kFloat32).contiguous();
  torch::Tensor rotation_gradient_float;
  const float* rotation_gradient_ptr = nullptr;
  if (rotation_gradient.has_value() && rotation_gradient->defined() &&
      rotation_gradient->numel() > 0) {
    rotation_gradient_float =
        rotation_gradient->to(torch::kFloat32).contiguous();
    rotation_gradient_ptr = rotation_gradient_float.data_ptr<float>();
  }
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  auto edge_gradient = torch::empty_like(edge_vec_float);
  const auto stream = at::cuda::getCurrentCUDAStream();
  Arguments arguments = make_common_arguments(
      node_count, basis_dim, ntypes, type_one_side == 1, type_one_side == 2,
      smooth != 0, static_cast<int>(axis), canonical,
      static_cast<float>(rcut),
      static_cast<float>(rcut_smooth), static_cast<float>(protection),
      static_cast<float>(1.0 / neighbors), static_cast<float>(lower),
      static_cast<float>(upper), static_cast<float>(table_max),
      static_cast<float>(stride0), static_cast<float>(stride1), edge_vec_float,
      edge_index, edge_mask, destination_order, destination_row_ptr, atype,
      average, inverse_stddev, degree_gain, table, gate_table);
  arguments.descriptor_stride =
      static_cast<int>(descriptor_gradient_float.size(1));
  arguments.descriptor_gradient = descriptor_gradient_float.data_ptr<float>();
  arguments.rotation_gradient = rotation_gradient_ptr;
  arguments.moment = moment.data_ptr<float>();
  arguments.edge_gradient = edge_gradient.data_ptr<float>();
  // The legacy backward keeps its pure pairwise scan (and its single-warp
  // contract): the folded / slotted family serves the forward and the
  // fixed-point fold, the production paths of the canonical chain.
  check_launch("dpa1_graph_compress backward",
               dispatch_width(width, true, arguments, stream));
  return edge_gradient.to(edge_vec.scalar_type());
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dpa1_canonical_compress(
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor type_embedding,
    torch::Tensor average,
    torch::Tensor inverse_stddev,
    torch::Tensor degree_gain,
    torch::Tensor table,
    torch::Tensor gate_table,
    int64_t type_one_side,
    int64_t concatenate_type_embedding,
    int64_t write_rotation,
    int64_t smooth,
    int64_t axis,
    double lower,
    double upper,
    double table_max,
    double stride0,
    double stride1,
    double rcut,
    double rcut_smooth,
    double protection,
    double neighbors,
    int64_t basis_dim) {
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_vec.size(0),
              "dpa1_canonical_compress: source and edge_vec storage must "
              "share the edge axis");
  TORCH_CHECK(destination_row_ptr.numel() == atype.size(0) + 1,
              "dpa1_canonical_compress: destination_row_ptr must have N + 1 "
              "entries");
  auto edge_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  auto destination_order = torch::empty({0}, source.options());
  return dpa1_graph_compress(
      edge_vec, source, edge_mask, destination_order, destination_row_ptr,
      atype, type_embedding, average, inverse_stddev, degree_gain, table,
      gate_table, type_one_side, concatenate_type_embedding, write_rotation,
      smooth, axis, true, lower, upper, table_max, stride0, stride1, rcut,
      rcut_smooth, protection, neighbors, basis_dim);
}

torch::Tensor dpa1_canonical_compress_backward(
    torch::Tensor descriptor_gradient,
    std::optional<torch::Tensor> rotation_gradient,
    torch::Tensor moment,
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor average,
    torch::Tensor inverse_stddev,
    torch::Tensor degree_gain,
    torch::Tensor table,
    torch::Tensor gate_table,
    int64_t type_one_side,
    int64_t smooth,
    int64_t axis,
    double lower,
    double upper,
    double table_max,
    double stride0,
    double stride1,
    double rcut,
    double rcut_smooth,
    double protection,
    double neighbors) {
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_vec.size(0),
              "dpa1_canonical_compress_backward: source and edge_vec storage "
              "must share the edge axis");
  TORCH_CHECK(destination_row_ptr.numel() == atype.size(0) + 1,
              "dpa1_canonical_compress_backward: destination_row_ptr must "
              "have N + 1 entries");
  auto edge_mask = torch::empty({0}, edge_vec.options().dtype(torch::kBool));
  auto destination_order = torch::empty({0}, source.options());
  return dpa1_graph_compress_backward(
      descriptor_gradient, rotation_gradient, moment, edge_vec, source,
      edge_mask, destination_order, destination_row_ptr, atype, average,
      inverse_stddev, degree_gain, table, gate_table, type_one_side, smooth,
      axis, true, lower, upper, table_max, stride0, stride1, rcut, rcut_smooth,
      protection, neighbors);
}

// Persistence of the runtime launch tuning (P2.3): a freeze-time pass dumps
// the measured configurations of the deployment device next to its artifact
// (dpa1_compress_tuning_table) and a deployment installs them
// (dpa1_compress_install_tuning_table), so the first evaluation of a frozen
// program runs with the configurations its freeze measured instead of
// re-timing. A table carries the fingerprint of its device; any other
// device ignores it and re-decides. The force-assembly routes (P3.9) ride
// the same table as an optional trailing section.
std::vector<int64_t> dpa1_compress_tuning_table(int64_t device) {
  return deepmd::dpa1_compress_tuning::dump_tuning_table(
      static_cast<int>(device));
}

int64_t dpa1_compress_install_tuning_table(
    std::vector<int64_t> table) {
  return deepmd::dpa1_compress_tuning::install_tuning_table(table);
}

// Force-assembly route of one evaluation (P3.9): fold (0) or gather (1),
// resolved from the installed per-device table and the dispatch rules; a
// deterministic request or a missing source CSR keeps the fold. Host-side
// and synchronous -- the python driver calls it once per evaluation, before
// it assembles the operator chain.
int64_t dpa1_force_route(int64_t device,
                         int64_t node_count,
                         int64_t multiprocessor_count,
                         bool has_source_csr,
                         bool deterministic) {
  return static_cast<int64_t>(deepmd::dpa1_compress_tuning::resolve_force_route(
      static_cast<int>(device), static_cast<long>(node_count),
      static_cast<int>(multiprocessor_count), has_source_csr, deterministic));
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  // Only the small-system routing/tuning operators are registered here; the
  // compress operators themselves are provided by the production
  // libdeepmd_op_pt (upstream master), so this fragment must not re-def them.
  library.def("dpa1_compress_tuning_table(int device) -> int[]",
              &dpa1_compress_tuning_table);
  library.def("dpa1_compress_install_tuning_table(int[] table) -> int",
              &dpa1_compress_install_tuning_table);
  library.def(
      "dpa1_force_route(int device, int node_count, int multiprocessor_count, "
      "bool has_source_csr, bool deterministic) -> int",
      &dpa1_force_route);
}
