// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Fixed-point force epilogue operators for the compact canonical compressed
// DPA1 deployment graph.
//
// The edge backward of the compressed descriptor computes one analytic
// gradient g_e per edge. Instead of materializing the (S, 3) edge-gradient
// tensor in HBM and reducing it with a second kernel over the destination
// and source CSR views, the force fold inside the backward kernel
// accumulates the force directly: the destination half of each row in
// registers, the source half through int64 atomicAdd of -g, both at a fixed
// point scale of 2^32 words per eV/A. Integer addition is associative, so
// the atomic arrival order cannot change a node total and the assembled
// force is bitwise reproducible run over run. The nine full-to-source
// virial terms -g (x) r_e are atomically accumulated in source-node words,
// and the epilogue reduces them to per-frame virials in a fixed
// deterministic order.
//
// The per-atom virial of the fold attributes every edge term to its source
// node, matching the dense and graph routes. The frame virial is the sum
// over those source-node contributions.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "dpa1_graph_compress_launch.h"
#include "graph_ops.h"

namespace {

using deepmd_dpa1_compress::Arguments;
using deepmd_dpa1_compress::IndexKind;

// The epilogue runs on a fixed grid so that the summation order of every
// frame total follows the launch geometry alone, independent of the device
// and of the number of resident blocks (the DPA4C energy/force epilogue
// pattern).
constexpr int kEpilogueBlocks = 512;
constexpr int kEpilogueThreads = 640;
constexpr int kEpilogueTotals = 10;  // 1 energy + 9 virial components.

__device__ __forceinline__ double fixed_nan() {
  return __longlong_as_double(0x7ff8000000000000LL);
}

// Convert the fixed-point accumulators to fp64 outputs and reduce the frame
// totals. One loop owns both passes: for every frame, every block converts
// the nodes of its slice (force words, per-node virial words, masked atom
// energy) and accumulates a partial; the last block of a frame -- decided by
// a ticket -- folds the 512 partials in ascending block order and, when any
// slice was guarded or non-finite, NaNs the whole frame (energy, virial and
// every force / atom-virial row of the frame) so an overflow cannot pass
// silently. The grid is fixed, so the summation order follows the launch
// geometry alone and the frame totals are reproducible across devices.
__global__ void canonical_fixed_epilogue_kernel(
    int frame_count,
    const long* __restrict__ frame_row_ptr,
    const double* __restrict__ energy_raw,
    const double* __restrict__ seed,
    const long long* __restrict__ force_fixed,
    const long long* __restrict__ node_virial_fixed,
    double* __restrict__ atom_energy,
    double* __restrict__ force,
    double* __restrict__ atom_virial,
    double* __restrict__ energy,
    double* __restrict__ virial,
    double* __restrict__ partial,  // (nf, 512, 10)
    unsigned int* __restrict__ ticket  // (nf,)
    ) {
  __shared__ double warp_sums[kEpilogueThreads / 32][kEpilogueTotals];
  __shared__ bool frame_bad_flag;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x / 32;

  for (int frame = 0; frame < frame_count; ++frame) {
    const long begin = frame_row_ptr[frame];
    const long end = frame_row_ptr[frame + 1];
    const long span = end - begin;
    const long chunk = (span + gridDim.x - 1) / gridDim.x;
    const long slice_begin = begin + static_cast<long>(blockIdx.x) * chunk;
    const long slice_end =
        slice_begin + chunk < end ? slice_begin + chunk : end;
    double energy_sum = 0.0;
    double virial_sum[9] = {};
    bool bad = false;
    if (tid == 0) {
      frame_bad_flag = false;
    }
    for (long node = slice_begin + tid; node < slice_end; node += blockDim.x) {
      const long long* words =
          force_fixed + node * deepmd_dpa1_compress::kForceWords;
      const bool force_bad =
          words[3] != 0 ||
          llabs(words[0]) >= deepmd_dpa1_compress::kForceWordLimit ||
          llabs(words[1]) >= deepmd_dpa1_compress::kForceWordLimit ||
          llabs(words[2]) >= deepmd_dpa1_compress::kForceWordLimit;
      bad = bad || force_bad;
      if (force_bad) {
        force[node * 3 + 0] = fixed_nan();
        force[node * 3 + 1] = fixed_nan();
        force[node * 3 + 2] = fixed_nan();
      } else {
        force[node * 3 + 0] = static_cast<double>(words[0]) *
                              deepmd_dpa1_compress::kForceFixedInverse;
        force[node * 3 + 1] = static_cast<double>(words[1]) *
                              deepmd_dpa1_compress::kForceFixedInverse;
        force[node * 3 + 2] = static_cast<double>(words[2]) *
                              deepmd_dpa1_compress::kForceFixedInverse;
      }
      if (energy_raw != nullptr) {
        const double value = energy_raw[node] * seed[node];
        energy_sum += value;
        atom_energy[node] = value;
        if (!isfinite(value)) {
          bad = true;
        }
      }
      const long long* terms = node_virial_fixed + node * 9;
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        if (llabs(terms[component]) >= deepmd_dpa1_compress::kForceWordLimit) {
          bad = true;
        }
      }
      if (atom_virial != nullptr) {
        bool virial_bad = force_bad;
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          virial_bad = virial_bad ||
                       llabs(terms[component]) >=
                           deepmd_dpa1_compress::kForceWordLimit;
        }
#pragma unroll
        for (int component = 0; component < 9; ++component) {
          atom_virial[node * 9 + component] =
              virial_bad
                  ? fixed_nan()
                  : static_cast<double>(terms[component]) *
                        deepmd_dpa1_compress::kForceFixedInverse;
        }
      }
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        virial_sum[component] +=
            static_cast<double>(terms[component]) *
            deepmd_dpa1_compress::kForceFixedInverse;
      }
    }
    // A guarded or non-finite node NaNs the whole frame through the energy
    // accumulator: NaN survives every reduction of the tree, so the flag
    // needs no separate OR-chain of its own.
    if (bad) {
      energy_sum = fixed_nan();
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      energy_sum += __shfl_down_sync(0xffffffffu, energy_sum, offset);
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        virial_sum[component] +=
            __shfl_down_sync(0xffffffffu, virial_sum[component], offset);
      }
    }
    if (lane == 0) {
      warp_sums[warp][0] = energy_sum;
#pragma unroll
      for (int component = 0; component < 9; ++component) {
        warp_sums[warp][1 + component] = virial_sum[component];
      }
    }
    __syncthreads();
    if (warp == 0) {
      double total[kEpilogueTotals];
#pragma unroll
      for (int component = 0; component < kEpilogueTotals; ++component) {
        total[component] = 0.0;
        for (int w = lane; w < warps; w += 32) {
          total[component] += warp_sums[w][component];
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int component = 0; component < kEpilogueTotals; ++component) {
          total[component] +=
              __shfl_down_sync(0xffffffffu, total[component], offset);
        }
      }
      if (lane == 0) {
        double* slot = partial +
                       (static_cast<long>(frame) * gridDim.x + blockIdx.x) *
                           kEpilogueTotals;
#pragma unroll
        for (int component = 0; component < kEpilogueTotals; ++component) {
          slot[component] = total[component];
        }
        // The partials of this frame are complete once every block has
        // written its slot; the fence orders them before the ticket.
        __threadfence();
        const unsigned int arrived = atomicAdd(ticket + frame, 1u);
        if (arrived == gridDim.x - 1) {
          double folded[kEpilogueTotals] = {};
          const double* frame_partial =
              partial + static_cast<long>(frame) * gridDim.x * kEpilogueTotals;
          for (int block = 0; block < static_cast<int>(gridDim.x); ++block) {
            const double* block_slot =
                frame_partial + static_cast<long>(block) * kEpilogueTotals;
#pragma unroll
            for (int component = 0; component < kEpilogueTotals; ++component) {
              folded[component] += block_slot[component];
            }
          }
          const bool frame_bad = isnan(folded[0]);
          if (energy != nullptr) {
            energy[frame] = frame_bad ? fixed_nan() : folded[0];
          }
#pragma unroll
          for (int component = 0; component < 9; ++component) {
            virial[static_cast<long>(frame) * 9 + component] =
                frame_bad ? fixed_nan() : folded[1 + component];
          }
          if (frame_bad) {
            // The whole block NaNs the frame below; a block only reaches
            // its ticket increment after finishing its own slice of this
            // frame, and the winner runs after all of them.
            frame_bad_flag = true;
          }
        }
      }
    }
    __syncthreads();
    if (frame_bad_flag) {
      // Frame-wide NaN: every force and atom-virial row of the frame,
      // written by the whole block. No race: every other block finished
      // this frame's slice before its ticket increment, and the winner
      // only raises the flag after the last increment.
      for (long node = begin + tid; node < end; node += blockDim.x) {
        force[node * 3 + 0] = fixed_nan();
        force[node * 3 + 1] = fixed_nan();
        force[node * 3 + 2] = fixed_nan();
        if (atom_virial != nullptr) {
#pragma unroll
          for (int component = 0; component < 9; ++component) {
            atom_virial[node * 9 + component] = fixed_nan();
          }
        }
        if (atom_energy != nullptr) {
          atom_energy[node] = fixed_nan();
        }
      }
    }
    __syncthreads();
  }
}

#define CANONICAL_CHECK_LAUNCH(what)                                        \
  do {                                                                      \
    const cudaError_t error = cudaGetLastError();                           \
    TORCH_CHECK(error == cudaSuccess, what, ": ", cudaGetErrorString(error)); \
  } while (0)

deepmd_dpa1_compress::IndexKind index_kind_of(const torch::Tensor& tensor) {
  switch (tensor.scalar_type()) {
    case torch::kInt32:
      return deepmd_dpa1_compress::IndexKind::kInt32;
    case torch::kUInt32:
      return deepmd_dpa1_compress::IndexKind::kUInt32;
    case torch::kInt64:
      return deepmd_dpa1_compress::IndexKind::kInt64;
    default:
      TORCH_CHECK(false,
                  "canonical source indices must be int32, uint32, or int64");
  }
}

// S1: the radial table's dtype is its format flag -- fp32 ``(S, 6 * width)``
// production rows or the packed uint8 ``(S', 16 * width)`` rows of the
// mixed-precision small table (see dpa1_graph_compress.cu).
int table_width_of(const torch::Tensor& table) {
  if (table.dim() == 4) {
    return static_cast<int>(table.size(3));
  }
  if (table.scalar_type() == torch::kUInt8) {
    return static_cast<int>(table.size(1) / 16);
  }
  return static_cast<int>(table.size(1) / 6);
}

const void* index_data_of(const torch::Tensor& tensor,
                          deepmd_dpa1_compress::IndexKind kind) {
  switch (kind) {
    case deepmd_dpa1_compress::IndexKind::kInt32:
      return static_cast<const void*>(tensor.data_ptr<int>());
    case deepmd_dpa1_compress::IndexKind::kUInt32:
      return static_cast<const void*>(tensor.data_ptr<std::uint32_t>());
    case deepmd_dpa1_compress::IndexKind::kInt64:
      return static_cast<const void*>(tensor.data_ptr<long>());
  }
  TORCH_CHECK(false, "canonical source indices have an unsupported dtype");
  return nullptr;
}

// The row pointer of the frames, [0, n_0, n_0 + n_1, ...], in one launch.
// A frame count is small next to the node axis -- one frame a step of a
// dynamics run -- so one warp walks the frames in chunks of thirty-two and
// scans each chunk through the shuffle. The torch composition this
// replaces (a zero, a device scan, a copy) paid four launches of a
// captured graph for a handful of words; the sums are integers, so the
// words are the same.
__global__ void frame_row_pointer_kernel(
    const long long* __restrict__ n_node_per_frame,
    long long* __restrict__ row_ptr,
    int frame_count) {
  const int lane = threadIdx.x & 31;
  long long base = 0;
  if (lane == 0) {
    row_ptr[0] = 0;
  }
  for (int begin = 0; begin < frame_count; begin += 32) {
    const int index = begin + lane;
    long long value =
        index < frame_count ? n_node_per_frame[index] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const long long carried = __shfl_up_sync(0xffffffffu, value, offset);
      if (lane >= offset) {
        value += carried;
      }
    }
    if (index < frame_count) {
      row_ptr[index + 1] = base + value;
    }
    base += __shfl_sync(0xffffffffu, value, 31);
  }
}

torch::Tensor frame_row_pointer(const torch::Tensor& n_node_per_frame) {
  const long frame_count = n_node_per_frame.size(0);
  auto row_ptr = torch::empty({frame_count + 1}, n_node_per_frame.options());
  frame_row_pointer_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const long long*>(n_node_per_frame.data_ptr<long>()),
      reinterpret_cast<long long*>(row_ptr.data_ptr<long>()),
      static_cast<int>(frame_count));
  CANONICAL_CHECK_LAUNCH("canonical frame row pointer");
  return row_ptr;
}

// The fixed-point accumulators of a call and the tickets of its epilogue in
// one zeroed allocation: a step's captured graph fills once for the three.
// The force words come first, contiguous rows of kForceWords; then the nine
// virial words of a node; then the int32 tickets of the frames, two to an
// int64 word.
struct FixedAccumulators {
  torch::Tensor storage;
  torch::Tensor force_fixed;        // (nodes, kForceWords), a view
  torch::Tensor node_virial_fixed;  // (nodes, 9), a view
  torch::Tensor ticket;             // (frames,) int32, a view
};

FixedAccumulators zero_fixed_accumulators(long node_count,
                                          int frame_count,
                                          const torch::TensorOptions& options) {
  // torch.zeros is a stream-ordered fill, so the operator stays
  // capture-safe and asynchronous.
  const long force_words =
      node_count * deepmd_dpa1_compress::kForceWords;
  const long virial_words = node_count * 9;
  const long ticket_words = (static_cast<long>(frame_count) + 1) / 2;
  FixedAccumulators accumulators;
  accumulators.storage = torch::zeros(
      {force_words + virial_words + ticket_words},
      options.dtype(torch::kInt64));
  accumulators.force_fixed =
      accumulators.storage.narrow(0, 0, force_words)
          .view({node_count, deepmd_dpa1_compress::kForceWords});
  accumulators.node_virial_fixed =
      accumulators.storage.narrow(0, force_words, virial_words)
          .view({node_count, 9});
  accumulators.ticket =
      accumulators.storage.narrow(0, force_words + virial_words, ticket_words)
          .view(torch::kInt32)
          .narrow(0, 0, frame_count);
  return accumulators;
}

// Fold backward of one run of rows. The same Arguments serve a whole-system
// call (node_begin 0) and one tile of the fused operator: descriptor,
// cotangent and moment are run-local while the accumulators are system-wide.
void launch_fold_backward(const Arguments& arguments,
                          int width,
                          cudaStream_t stream) {
  cudaError_t error = cudaErrorInvalidValue;
#define CANONICAL_FORCE_DISPATCH(kwidth)                                \
  if (width == kwidth) {                                                \
    error = deepmd_dpa1_compress::launch_backward_force_c##kwidth(      \
        arguments, stream);                                             \
  }
  CANONICAL_FORCE_DISPATCH(8)
  CANONICAL_FORCE_DISPATCH(16)
  CANONICAL_FORCE_DISPATCH(32)
  CANONICAL_FORCE_DISPATCH(64)
  CANONICAL_FORCE_DISPATCH(128)
  CANONICAL_FORCE_DISPATCH(256)
#undef CANONICAL_FORCE_DISPATCH
  TORCH_CHECK(error == cudaSuccess,
              "dpa1 canonical force fold: unsupported width ", width, " (",
              cudaGetErrorString(error), ")");
}

// Compute the per-graph type bitmap (P2b.2) for the canonical scans: the
// folded / slotted family reads it on the device and picks the slot bracket
// the system's type count serves. The returned tensor must outlive the
// launches that read it.
torch::Tensor maybe_fold_type_present(Arguments& arguments,
                                      const torch::TensorOptions& options,
                                      cudaStream_t stream) {
  torch::Tensor present;
  // A concat row already contains the type embedding. No gate bitmap.
  if (arguments.concat.intervals != 0) {
    return present;
  }
  if (deepmd_dpa1_compress::compress_env_flag("DP_COMPRESS_SCAN_VARIANTS",
                                              /*default_value=*/false) &&
      arguments.type_count >= 1 && arguments.type_count <= 32 &&
      arguments.node_count > 0) {
    present = torch::zeros({1}, options.dtype(torch::kInt32));
    deepmd_dpa1_compress::launch_type_present(
        arguments.node_count, arguments.atype,
        reinterpret_cast<unsigned int*>(present.data_ptr<int32_t>()),
        stream);
    arguments.type_present =
        reinterpret_cast<const unsigned int*>(present.data_ptr<int32_t>());
  }
  return present;
}

// Compress forward of one run of rows (canonical, unmasked).
void launch_canonical_forward(const Arguments& arguments,
                              int width,
                              cudaStream_t stream) {
  cudaError_t error = cudaErrorInvalidValue;
#define CANONICAL_FORWARD_DISPATCH(kwidth)                             \
  if (width == kwidth) {                                               \
    error = deepmd_dpa1_compress::launch_forward_c##kwidth(arguments,  \
                                                           stream);   \
  }
  CANONICAL_FORWARD_DISPATCH(8)
  CANONICAL_FORWARD_DISPATCH(16)
  CANONICAL_FORWARD_DISPATCH(32)
  CANONICAL_FORWARD_DISPATCH(64)
  CANONICAL_FORWARD_DISPATCH(128)
  CANONICAL_FORWARD_DISPATCH(256)
#undef CANONICAL_FORWARD_DISPATCH
  TORCH_CHECK(error == cudaSuccess,
              "dpa1 canonical compress forward: unsupported width ", width,
              " (", cudaGetErrorString(error), ")");
}

// Convert the fixed-point accumulators of the whole system to fp64 outputs
// and reduce the frame totals in a fixed deterministic order.
void launch_fixed_epilogue(long node_count,
                           int frame_count,
                           const torch::Tensor& frame_row_ptr,
                           const double* energy_raw,
                           const double* seed,
                           torch::Tensor& force_fixed,
                           torch::Tensor& node_virial_fixed,
                           double* atom_energy,
                           double* force,
                           double* atom_virial,
                           double* energy,
                           double* virial,
                           torch::Tensor& partial,
                           torch::Tensor& ticket,
                           cudaStream_t stream) {
  // The grid scales with the node count (capped at the fixed maximum) so a
  // small system does not pay the full 512-block reduction tree; the choice
  // is a pure function of the launch inputs, so the summation order stays
  // reproducible for a given system size.
  const int blocks = static_cast<int>(
      std::min<long>(kEpilogueBlocks, std::max<long>(1, (node_count + 127) / 128)));
  canonical_fixed_epilogue_kernel<<<blocks, kEpilogueThreads, 0,
                                    stream>>>(
      frame_count, frame_row_ptr.data_ptr<long>(), energy_raw, seed,
      reinterpret_cast<long long*>(force_fixed.data_ptr<int64_t>()),
      reinterpret_cast<long long*>(node_virial_fixed.data_ptr<int64_t>()),
      atom_energy, force, atom_virial, energy, virial,
      partial.data_ptr<double>(),
      reinterpret_cast<unsigned int*>(ticket.data_ptr<int32_t>()));
  CANONICAL_CHECK_LAUNCH("canonical fixed epilogue");
}

// Validate the tensors shared by every fold entry point and fill the plain
// launch bundle. The fold is a compact-canonical consumer: identity
// destination permutation, no edge mask. ``descriptor_gradient`` and
// ``moment`` stay null in the fused operator, which owns run-local buffers
// for them instead.
Arguments make_fold_arguments(
    const torch::Tensor& descriptor_gradient,
    const torch::Tensor& moment,
    int descriptor_stride,
    const torch::Tensor& edge_vec,
    const torch::Tensor& source,
    const torch::Tensor& destination_row_ptr,
    const torch::Tensor& atype,
    const torch::Tensor& average,
    const torch::Tensor& inverse_stddev,
    const torch::Tensor& degree_gain,
    const torch::Tensor& table,
    const torch::Tensor& gate_table,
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
    double neighbors,
    long node_count,
    int* width_out) {
  const torch::Device device = edge_vec.device();
  for (const torch::Tensor* tensor :
       {&edge_vec, &source, &destination_row_ptr, &atype, &average,
        &inverse_stddev, &table, &gate_table}) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == device &&
                    tensor->is_contiguous(),
                "dpa1 canonical force fold: inputs must be contiguous CUDA "
                "tensors on one device");
  }
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(1) == 3 &&
                  edge_vec.scalar_type() == torch::kFloat32,
              "dpa1 canonical force fold: edge_vec must be fp32 with shape "
              "(S, 3)");
  TORCH_CHECK(source.dim() == 1 && source.size(0) == edge_vec.size(0),
              "dpa1 canonical force fold: source and edge_vec must share the "
              "edge axis");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64 &&
                  destination_row_ptr.scalar_type() == torch::kInt64,
              "dpa1 canonical force fold: atype and destination_row_ptr must "
              "be int64");
  TORCH_CHECK(destination_row_ptr.numel() == node_count + 1,
              "dpa1 canonical force fold: destination_row_ptr must have N + 1 "
              "entries");
  if (descriptor_gradient.defined() && descriptor_gradient.numel() > 0) {
    TORCH_CHECK(descriptor_gradient.dim() == 2 &&
                    descriptor_gradient.size(0) == node_count &&
                    descriptor_gradient.scalar_type() == torch::kFloat32 &&
                    descriptor_gradient.is_cuda() &&
                    descriptor_gradient.is_contiguous(),
                "dpa1 canonical force fold: descriptor_gradient must be fp32 "
                "with shape (N, output_width)");
  }
  if (moment.defined() && moment.numel() > 0) {
    TORCH_CHECK(moment.dim() == 3 && moment.size(0) == node_count &&
                    moment.scalar_type() == torch::kFloat32 &&
                    moment.is_cuda() && moment.is_contiguous(),
                "dpa1 canonical force fold: moment must be fp32 with shape "
                "(N, basis, width)");
  }
  TORCH_CHECK(average.scalar_type() == torch::kFloat32 &&
                  inverse_stddev.scalar_type() == torch::kFloat32 &&
                  gate_table.scalar_type() == torch::kFloat32,
              "dpa1 canonical force fold: statistics and the gate table must "
              "be fp32");
  deepmd_dpa1_compress::ConcatGrid concat;
  if (table.dim() == 4) {
    // The concat artifact carries the original [T, intervals, 6, width]
    // coefficients. T counts neighbors or ordered pairs, as for strip.
    TORCH_CHECK(
        table.scalar_type() == torch::kFloat32 && table.size(0) > 0 &&
            table.size(1) > 0 && table.size(2) == 6 && table.size(3) > 0 &&
            table.size(3) <= 256 &&
            table.size(0) <= std::numeric_limits<int>::max() / table.size(1) &&
            gate_table.dim() == 2 && gate_table.size(0) == table.size(0) &&
            gate_table.size(1) == 0 &&
            (type_one_side == 0 || type_one_side == 1) && smooth == 0 &&
            average.dim() == 2 &&
            average.size(0) == deepmd_dpa1_compress::gate_table_type_count(
                                   table.size(0), type_one_side == 1) &&
            average.size(1) == 4 && inverse_stddev.sizes() == average.sizes(),
        "canonical concat requires fp32 [types, intervals, 6, width], "
        "matching statistics and an empty gate");
    const double fine = std::round(upper / stride0);
    TORCH_CHECK(
        lower == 0.0 && stride0 > 0.0 && stride1 > 0.0 &&
            std::isfinite(static_cast<float>(stride0)) &&
            std::isfinite(static_cast<float>(stride1)) &&
            std::isfinite(1.0f / static_cast<float>(stride0)) &&
            std::isfinite(1.0f / static_cast<float>(stride1)) &&
            std::isfinite(static_cast<float>(table_max)) && fine >= 1 &&
            fine <= table.size(1) && upper == fine * stride0 &&
            std::abs((table_max - upper) - (table.size(1) - fine) * stride1) <=
                4 * std::numeric_limits<double>::epsilon() * table_max,
        "invalid canonical concat table grid");
    concat = {static_cast<int>(table.size(1)), static_cast<int>(fine)};
  } else {
    TORCH_CHECK(
        table.dim() == 2 && (table.scalar_type() == torch::kFloat32 ||
                             table.scalar_type() == torch::kUInt8),
        "dpa1 canonical force fold: the radial table must be fp32 (S, 6 * "
        "width) or the packed uint8 small table (S, 16 * width)");
  }
  TORCH_CHECK(degree_gain.numel() == 0 ||
                  (degree_gain.is_cuda() &&
                   degree_gain.device() == device &&
                   degree_gain.is_contiguous() &&
                   degree_gain.scalar_type() == torch::kFloat32),
              "dpa1 canonical force fold: degree_gain must be fp32 or empty");

  const int width = table_width_of(table);
  const int basis_dim = moment.defined() && moment.numel() > 0
                            ? static_cast<int>(moment.size(1))
                            : 4;
  if (moment.defined() && moment.numel() > 0) {
    TORCH_CHECK(moment.size(2) == width,
                "dpa1 canonical force fold: moment width does not match the "
                "table");
    TORCH_CHECK(basis_dim == 4,
                "dpa1 canonical force fold: this build instantiates only "
                "lmax=1 (basis_dim 4)");
  }
  TORCH_CHECK(axis > 0 && axis <= deepmd_dpa1_compress::kMaxAxis &&
                  axis <= width,
              "dpa1 canonical force fold: axis must be in [1, min(",
              deepmd_dpa1_compress::kMaxAxis, ", width)]");
  // P3.6: the pair stride follows the gate table's row count alone (the
  // shared gate_table_type_count), as in the compress forward and backward.
  const int ntypes = deepmd_dpa1_compress::gate_table_type_count(
      gate_table.size(0), type_one_side == 1);
  TORCH_CHECK(ntypes > 0,
              "dpa1 canonical force fold: the gate table must hold T "
              "(one-sided) or T^2 (type-pair) rows, got ",
              gate_table.size(0));
  const int device_index = edge_vec.get_device();
  const cudaDeviceProp* properties =
      at::cuda::getDeviceProperties(device_index);
  TORCH_CHECK(properties != nullptr,
              "dpa1 canonical force fold: cannot query CUDA device "
              "properties");

  Arguments arguments;
  arguments.concat = concat;
  arguments.node_count = node_count;
  arguments.edge_count = edge_vec.size(0);
  arguments.device = device_index;
  arguments.device_major = properties->major;
  arguments.multiprocessor_count = properties->multiProcessorCount;
  arguments.basis_dim = basis_dim;
  arguments.type_count = ntypes;
  arguments.axis = static_cast<int>(axis);
  arguments.descriptor_stride = descriptor_stride;
  arguments.one_side = type_one_side == 1;
  arguments.apumd = type_one_side == 2;
  arguments.smooth = smooth != 0;
  arguments.canonical = true;
  arguments.masked = false;
  arguments.index_kind = index_kind_of(source);
  arguments.prefetch_bonds = deepmd_dpa1_compress::compress_prefetches_bonds(
      /*canonical_unmasked=*/true, edge_vec.size(0),
      static_cast<long>(properties->l2CacheSize));
  arguments.rcut = static_cast<float>(rcut);
  arguments.rcut_smooth = static_cast<float>(rcut_smooth);
  arguments.protection = static_cast<float>(protection);
  arguments.inverse_neighbors = static_cast<float>(1.0 / neighbors);
  arguments.lower = static_cast<float>(lower);
  arguments.upper = static_cast<float>(upper);
  arguments.table_max = static_cast<float>(table_max);
  arguments.stride0 = static_cast<float>(stride0);
  arguments.stride1 = static_cast<float>(stride1);
  arguments.edge_vec = edge_vec.data_ptr<float>();
  arguments.edge_index = index_data_of(source, arguments.index_kind);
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
  arguments.gate_table =
      concat.intervals ? nullptr : gate_table.data_ptr<float>();
  if (descriptor_gradient.defined() && descriptor_gradient.numel() > 0) {
    arguments.descriptor_gradient = descriptor_gradient.data_ptr<float>();
  }
  if (moment.defined() && moment.numel() > 0) {
    arguments.moment = moment.data_ptr<float>();
  }
  *width_out = width;
  return arguments;
}

}  // namespace

// Force and virial of one compressed inference step, assembled from the
// descriptor cotangent in 2^32 fixed point without materializing the
// per-edge gradient or walking the source CSR. This is the P1.2 epilogue of
// the compact canonical chain: dpa1_canonical_compress ->
// graph_fitting_energy_gradient -> dpa1_canonical_force_virial.
//
// The returned force is bitwise reproducible: every contribution is an
// integer word and the totals do not depend on atomic arrival order. The
// per-atom virial attributes each edge term to its source node, matching the
// dense and graph routes.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa1_canonical_force_virial(torch::Tensor descriptor_gradient,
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
                            double neighbors,
                            torch::Tensor n_node,
                            bool want_atom_virial) {
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  const int frame_count = static_cast<int>(n_node.size(0));
  TORCH_CHECK(n_node.is_cuda() && n_node.is_contiguous() &&
                  n_node.scalar_type() == torch::kInt64,
              "dpa1_canonical_force_virial: n_node must be a contiguous CUDA "
              "int64 tensor");
  auto f64 = edge_vec.options().dtype(torch::kFloat64);
  auto force = torch::empty({node_count, 3}, f64);
  // The epilogue writes the virial of every frame (a frame without nodes
  // gets the zeros of the partial sums every block writes for it), so the
  // tensor is zeroed only on the return below, which no epilogue follows.
  auto virial = torch::empty({frame_count, 9}, f64);
  auto atom_virial =
      torch::empty({want_atom_virial ? node_count : 0, 9}, f64);
  if (node_count == 0 || frame_count == 0) {
    if (frame_count > 0) {
      virial.zero_();
    }
    return {force, virial, atom_virial};
  }
  const torch::Tensor n_node_c = n_node.contiguous();
  // The frames must cover the node axis exactly; checking that here would
  // force a device synchronization, so the contract belongs to the caller
  // (the same invariant the legacy frame reductions assume).
  auto frame_row_ptr = frame_row_pointer(n_node_c);
  int width = 0;
  TORCH_CHECK(table.dim() == 2,
              "the standalone force fold requires a strip table");
  Arguments arguments = make_fold_arguments(
      descriptor_gradient, moment,
      static_cast<int>(descriptor_gradient.size(1)), edge_vec, source,
      destination_row_ptr, atype, average, inverse_stddev, degree_gain, table,
      gate_table, type_one_side, smooth, axis, lower, upper, table_max,
      stride0, stride1, rcut, rcut_smooth, protection, neighbors, node_count,
      &width);
  FixedAccumulators accumulators = zero_fixed_accumulators(
      node_count, frame_count, edge_vec.options());
  auto partial = torch::empty(
      {static_cast<long>(frame_count), kEpilogueBlocks, kEpilogueTotals}, f64);
  arguments.force_fixed = reinterpret_cast<long long*>(
      accumulators.force_fixed.data_ptr<int64_t>());
  arguments.node_virial_fixed = reinterpret_cast<long long*>(
      accumulators.node_virial_fixed.data_ptr<int64_t>());
  // Folded / slotted scan selection (P2b.2): the per-graph type bitmap the
  // fold's scans read to pick their slot bracket, computed on the device so
  // the choice never leaves it.
  const torch::Tensor type_present = maybe_fold_type_present(
      arguments, edge_vec.options(), at::cuda::getCurrentCUDAStream());
  launch_fold_backward(arguments, width, at::cuda::getCurrentCUDAStream());
  launch_fixed_epilogue(node_count, frame_count, frame_row_ptr,
                        /*energy_raw=*/nullptr, /*seed=*/nullptr,
                        accumulators.force_fixed,
                        accumulators.node_virial_fixed,
                        /*atom_energy=*/nullptr, force.data_ptr<double>(),
                        want_atom_virial ? atom_virial.data_ptr<double>()
                                         : nullptr,
                        /*energy=*/nullptr, virial.data_ptr<double>(), partial,
                        accumulators.ticket, at::cuda::getCurrentCUDAStream());
  return {force, virial, atom_virial};
}

// Energy, force and virials of one compressed canonical inference step in a
// single operator (P1.3): prologue (fixed-point accumulators zeroed) ->
// compress forward -> fused fitting (energy + cotangent, per tile) ->
// compress backward with the fixed-point force fold -> fp64 epilogue.
//
// The fitting pass of each tile runs the fused panel kernel of P2.1 where
// the device and the run size admit it (bitwise the per-layer SIMT path) and
// takes its route from ``route_table``, a freeze-time measurement on the
// deployment device that departs from the dispatch rules only where the
// measurement found a win; an empty or foreign-fingerprint table leaves the
// choice to the rules.
//
// Destination-sorted CSR gives a run of consecutive nodes a contiguous span
// of the edge axis and assigns every edge to exactly one destination row, so
// node tiles partition the work without splitting any reduction. A tile
// retires its descriptor, its cotangent and its moment state before the next
// tile starts -- only the graph and the fixed-point accumulators live at
// system scale -- and nothing is recomputed because the fitting cotangent
// seed (the ownership mask) is known before the forward runs. The loop lives
// here rather than in Python because its trip count follows a dynamic node
// count, which export cannot trace.
//
// The outputs match the four-operator chain bit for bit where the chain is
// itself deterministic (force words, per-node virial words, tile-local
// arithmetic); the frame totals reduce in this operator's fixed grid rather
// than the frame-segment kernel's, which agrees to fp64 rounding.
// The body of the two energy-force operators below. ``pad_moment`` is the
// per-type moment row of the empty neighbor slots of the TF backend, or an
// undefined tensor for the operator that predates it.
namespace {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
canonical_energy_force_impl(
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
    int64_t basis_dim,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act,
    torch::Tensor seed,
    torch::Tensor n_node,
    int64_t tile,
    bool want_atom_virial,
    std::vector<int64_t> route_table,
                            const torch::Tensor& pad_moment) {
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  const int frame_count = static_cast<int>(n_node.size(0));
  TORCH_CHECK(edge_vec.is_cuda() && edge_vec.dim() == 2 &&
                  edge_vec.size(1) == 3 &&
                  edge_vec.scalar_type() == torch::kFloat32 &&
                  edge_vec.is_contiguous(),
              "dpa1_canonical_energy_force: edge_vec must be contiguous CUDA "
              "fp32 with shape (S, 3)");
  TORCH_CHECK(source.dim() == 1 && source.numel() == edge_vec.size(0),
              "dpa1_canonical_energy_force: source and edge_vec must share "
              "the edge axis");
  TORCH_CHECK(destination_row_ptr.numel() == node_count + 1 &&
                  destination_row_ptr.scalar_type() == torch::kInt64,
              "dpa1_canonical_energy_force: destination_row_ptr must be int64 "
              "with N + 1 entries");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64,
              "dpa1_canonical_energy_force: atype must be int64");
  TORCH_CHECK(n_node.is_cuda() && n_node.is_contiguous() &&
                  n_node.scalar_type() == torch::kInt64,
              "dpa1_canonical_energy_force: n_node must be a contiguous CUDA "
              "int64 tensor");
  TORCH_CHECK(basis_dim == 4,
              "dpa1_canonical_energy_force: this build instantiates only "
              "lmax=1 (basis_dim 4)");
  TORCH_CHECK(type_embedding.is_cuda() && type_embedding.is_contiguous() &&
                  type_embedding.scalar_type() == torch::kFloat32,
              "dpa1_canonical_energy_force: type_embedding must be "
              "contiguous CUDA fp32");

  auto f64 = edge_vec.options().dtype(torch::kFloat64);
  auto atom_energy = torch::empty({node_count, 1}, f64);
  auto force = torch::empty({node_count, 3}, f64);
  // The epilogue writes the energy and the virial of every frame (a frame
  // without nodes gets the zeros of the partial sums every block writes for
  // it), so the two tensors are zeroed only on the return below, which no
  // epilogue follows.
  auto energy = torch::empty({frame_count, 1}, f64);
  auto virial = torch::empty({frame_count, 9}, f64);
  auto atom_virial =
      torch::empty({want_atom_virial ? node_count : 0, 9}, f64);
  if (node_count == 0 || frame_count == 0) {
    if (frame_count > 0) {
      energy.zero_();
      virial.zero_();
    }
    return {energy, atom_energy, force, virial, atom_virial};
  }

  const int width = table_width_of(table);
  TORCH_CHECK(axis > 0 && axis <= deepmd_dpa1_compress::kMaxAxis &&
                  axis <= width,
              "dpa1_canonical_energy_force: axis must be in [1, min(",
              deepmd_dpa1_compress::kMaxAxis, ", width)]");
  const int type_embedding_dim = static_cast<int>(type_embedding.size(1));
  const int output_dim = width * static_cast<int>(axis) +
                         (concatenate_type_embedding ? type_embedding_dim : 0);
  const FittingLayerPlan plan = fitting_layer_plan(ws);
  TORCH_CHECK(plan.n_layer > 0 && ws[0].dim() == 2 &&
                  ws[0].size(0) == output_dim,
              "dpa1_canonical_energy_force: the first fitting weight must "
              "match the descriptor width");
  auto seed_c = seed.contiguous();
  TORCH_CHECK(seed_c.numel() == node_count &&
                  seed_c.scalar_type() == torch::kFloat64 &&
                  seed_c.is_cuda() && seed_c.device() == edge_vec.device(),
              "dpa1_canonical_energy_force: seed must be CUDA fp64 with one "
              "entry per node on the device of edge_vec");

  const torch::Tensor n_node_c = n_node.contiguous();
  // The frames must cover the node axis exactly; the caller owns that
  // invariant (checking it would force a device synchronization).
  auto frame_row_ptr = frame_row_pointer(n_node_c);
  int fold_width = 0;
  // The fused operator owns run-local descriptor and moment buffers, so the
  // common bundle is built without them and the tile loop fills the two
  // pointers (descriptor doubles as the cotangent after the fitting
  // backward overwrites it in place).
  Arguments arguments = make_fold_arguments(
      torch::Tensor(), torch::Tensor(), output_dim, edge_vec, source,
      destination_row_ptr, atype, average, inverse_stddev, degree_gain, table,
      gate_table, type_one_side, smooth, axis, lower, upper, table_max,
      stride0, stride1, rcut, rcut_smooth, protection, neighbors, node_count,
      &fold_width);
  TORCH_CHECK(fold_width == width, "internal: table width disagreement");
  // Every tile of the loop below hands the fold a node count of its own,
  // while the source nodes of its rows span the whole system.
  arguments.system_node_count = node_count;
  // The empty neighbor slots of the TF backend: the forward of every tile
  // adds ``neighbors - row length`` copies of the center type's row to the
  // moment, before the descriptor epilogue reads it and before it is stored
  // for the fold, which needs no change: the term has no coordinate
  // derivative.
  if (arguments.concat.intervals) {
    TORCH_CHECK(!pad_moment.defined() && type_embedding.dim() == 2 &&
                    type_embedding.size(0) >= arguments.type_count &&
                    type_embedding.device() == edge_vec.device(),
                "invalid canonical concat type embedding or pad moment");
  }
  if (pad_moment.defined()) {
    TORCH_CHECK(
        arguments.canonical && !arguments.masked,
        "dpa1_canonical_energy_force_pad: the empty-slot term is served "
        "for compact canonical graphs only");
    TORCH_CHECK(
        pad_moment.is_cuda() && pad_moment.is_contiguous() &&
            pad_moment.scalar_type() == torch::kFloat32 &&
            pad_moment.dim() == 3 &&
            pad_moment.size(0) >= arguments.type_count &&
            pad_moment.size(1) == basis_dim && pad_moment.size(2) == width &&
            pad_moment.device() == edge_vec.device(),
        "dpa1_canonical_energy_force_pad: pad_moment must be contiguous CUDA "
        "fp32 with shape (types, basis, width) on the device of edge_vec");
    arguments.pad_moment = pad_moment.data_ptr<float>();
    arguments.neighbor_slots = static_cast<float>(neighbors);
  }

  // Prologue: the fixed-point accumulators, with the tickets of the
  // epilogue, in one zeroed allocation.
  FixedAccumulators accumulators = zero_fixed_accumulators(
      node_count, frame_count, edge_vec.options());
  auto partial = torch::empty(
      {static_cast<long>(frame_count), kEpilogueBlocks, kEpilogueTotals}, f64);
  auto energy_raw = torch::empty({node_count, 1}, f64);

  const auto stream = at::cuda::getCurrentCUDAStream();
  const long run =
      tile > 0 ? std::max<long>(1, std::min<long>(tile, node_count))
               : node_count;
  auto f32 = edge_vec.options().dtype(torch::kFloat32);
  auto descriptor = torch::empty({run, output_dim}, f32);
  auto moment = torch::empty({run, basis_dim, width}, f32);
  auto saved = torch::empty({run * plan.saved_width()}, f32);
  // Fitted panels (P2.1): the route of the call follows the fitting-route
  // table where the freeze-time measurement departed from the rules -- a
  // device whose rules serve a run through the per-layer kernels while a
  // fused panel nevertheless wins it, which is what the table exists for.
  // An empty table reproduces the rules exactly. The tile loop holds either
  // the transposed weight sheets the panels stream or the activation
  // ping-pong of the per-layer path, never both, and a run routed to the
  // fused network finds a shape for each of its (shorter) tiles as well.
  const bool fused_fitting =
      fitting_route(plan, ws, run, route_table) != kFittingPerLayer;
  torch::Tensor transposed;
  torch::Tensor scratch;
  float* slot[2] = {nullptr, nullptr};
  if (fused_fitting) {
    transposed = torch::empty({fitting_fused_transposed_floats(ws)}, f32);
    fitting_fused_transpose(stream, plan, ws, transposed.data_ptr<float>());
  } else {
    const int slots = plan.n_layer > 1 ? 2 : 1;
    scratch = torch::empty({slots, run, plan.width_max}, f32);
    slot[0] = scratch[0].data_ptr<float>();
    slot[1] =
        slots > 1 ? scratch[1].data_ptr<float>() : scratch[0].data_ptr<float>();
  }

  // Only the paired calls below consume this private scratch. The Volta
  // path takes 256 descriptor inputs plus eight type channels and three
  // hidden widths of 256 (their sum attains three times the maximum).
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const bool save_tanh_slope =
      !fused_fitting && props->major == 7 && props->minor == 0 && act == 0 &&
      run >= 8192 && width * axis == 256 && output_dim == 264 &&
      plan.n_layer == 3 && plan.width_max == 256 && plan.saved_width() == 768;

  // Folded / slotted scan selection (P2b.2): one bitmap per call -- the
  // whole graph's types, so every tile's scans agree on the slot bracket --
  // computed on the device before the first tile and carried by the tile
  // bundle the copy below takes.
  const torch::Tensor type_present =
      maybe_fold_type_present(arguments, edge_vec.options(), stream);
  Arguments tile_arguments = arguments;
  // Adjacent channels in the exported table belong to adjacent lanes.
  // Interleave the four channels owned by each lane for vector loads.
  // Pack once per call on the current stream, outside the node-tile loop.
  // Bound the extra storage and avoid a large copy for small systems.
  torch::Tensor concat_pack;
  if (arguments.concat.intervals && width == 64 && props->major == 7 &&
      props->minor == 0 && node_count >= 8192 && table.numel() <= (1 << 24) &&
      deepmd_dpa1_compress::compress_env_flag("DP_DPA1_CONCAT_PACK",
                                              /*default_value=*/true)) {
    concat_pack = table.view({-1, 4, 16}).transpose(1, 2).contiguous();
    // Concat has no separate type gate. Use the vacant gate slot for
    // this optional table, keeping the existing launch ABI.
    tile_arguments.gate_table = concat_pack.data_ptr<float>();
  }
  tile_arguments.concatenate_type_embedding = concatenate_type_embedding != 0;
  tile_arguments.type_embedding_dim = type_embedding_dim;
  tile_arguments.type_embedding = type_embedding.data_ptr<float>();
  tile_arguments.descriptor = descriptor.data_ptr<float>();
  tile_arguments.moment_out = moment.data_ptr<float>();
  tile_arguments.rotation = nullptr;
  tile_arguments.write_rotation = false;
  tile_arguments.descriptor_gradient = descriptor.data_ptr<float>();
  tile_arguments.descriptor_stride = output_dim;
  tile_arguments.moment = moment.data_ptr<float>();
  tile_arguments.force_fixed = reinterpret_cast<long long*>(
      accumulators.force_fixed.data_ptr<int64_t>());
  tile_arguments.node_virial_fixed = reinterpret_cast<long long*>(
      accumulators.node_virial_fixed.data_ptr<int64_t>());

  for (long begin = 0; begin < node_count; begin += run) {
    const long count = std::min(run, node_count - begin);
    tile_arguments.node_count = count;
    tile_arguments.node_begin = begin;
    tile_arguments.destination_row_ptr =
        destination_row_ptr.data_ptr<long>() + begin;
    launch_canonical_forward(tile_arguments, width, stream);
    if (fused_fitting) {
      // The route of this tile by its own size under the freeze-time table;
      // a table that would send the smaller tail of the call to the
      // per-layer kernels keeps it on the rules instead, which the serves
      // decision above guarantees a shape for.
      int64_t route = fitting_route(plan, ws, count, route_table);
      if (route == kFittingPerLayer) {
        route = kFittingRules;
      }
      fitting_energy_gradient_range(
          stream, plan, descriptor.data_ptr<float>(), output_dim,
          atype.data_ptr<long>() + begin, ws, bs, resnets, w_head, b_head,
          bias_atom_e, act, transposed.data_ptr<float>(),
          seed_c.data_ptr<double>() + begin, count,
          saved.data_ptr<float>(), energy_raw.data_ptr<double>() + begin,
          descriptor.data_ptr<float>(), route);
    } else {
      fitting_forward_range(
          stream, plan, descriptor.data_ptr<float>(), output_dim,
          atype.data_ptr<long>() + begin, ws, bs, resnets, w_head, b_head,
          bias_atom_e, act, count, saved.data_ptr<float>(), slot,
          energy_raw.data_ptr<double>() + begin, save_tanh_slope);
      // The fold consumes only the descriptor prefix. The appended type
      // embedding is independent of coordinates, so its cotangent need
      // not be computed. Keep the full descriptor stride in both kernels.
      fitting_backward_range(
          stream, plan, seed_c.data_ptr<double>() + begin,
          saved.data_ptr<float>(), ws, bs, resnets, w_head, act, count, slot[0],
          plan.n_layer > 1 ? slot[1] : nullptr, descriptor.data_ptr<float>(),
          save_tanh_slope ? width * static_cast<int>(axis) : output_dim,
          save_tanh_slope);
    }
    launch_fold_backward(tile_arguments, width, stream);
  }
  launch_fixed_epilogue(node_count, frame_count, frame_row_ptr,
                        energy_raw.data_ptr<double>(),
                        seed_c.data_ptr<double>(), accumulators.force_fixed,
                        accumulators.node_virial_fixed,
                        atom_energy.data_ptr<double>(),
                        force.data_ptr<double>(),
                        want_atom_virial ? atom_virial.data_ptr<double>()
                                         : nullptr,
                        energy.data_ptr<double>(), virial.data_ptr<double>(),
                        partial, accumulators.ticket, stream);
  return {energy, atom_energy, force, virial, atom_virial};
}

}  // namespace

template <bool Concat>
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
dpa1_canonical_energy_force(torch::Tensor edge_vec,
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
                            int64_t basis_dim,
                            std::vector<torch::Tensor> ws,
                            std::vector<torch::Tensor> bs,
                            std::vector<int64_t> resnets,
                            torch::Tensor w_head,
                            torch::Tensor b_head,
                            torch::Tensor bias_atom_e,
                            int64_t act,
                            torch::Tensor seed,
                            torch::Tensor n_node,
                            int64_t tile,
                            bool want_atom_virial,
                            std::vector<int64_t> route_table) {
  TORCH_CHECK(table.dim() == (Concat ? 4 : 2),
              "unexpected canonical energy-force table rank");
  return canonical_energy_force_impl(
      edge_vec, source, destination_row_ptr, atype, type_embedding, average,
      inverse_stddev, degree_gain, table, gate_table, type_one_side,
      concatenate_type_embedding, smooth, axis, lower, upper, table_max,
      stride0, stride1, rcut, rcut_smooth, protection, neighbors, basis_dim,
      ws, bs, resnets, w_head, b_head, bias_atom_e, act, seed, n_node, tile,
      want_atom_virial, route_table,
      torch::Tensor());
}

// The energy-force operator of a model converted from the TF backend: the
// same evaluation, with every empty neighbor slot contributing its row of
// ``pad_moment`` to the moment of its center.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
dpa1_canonical_energy_force_pad(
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
    int64_t basis_dim,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act,
    torch::Tensor seed,
    torch::Tensor n_node,
    int64_t tile,
    bool want_atom_virial,
    std::vector<int64_t> route_table,
    torch::Tensor pad_moment) {
  return canonical_energy_force_impl(
      edge_vec, source, destination_row_ptr, atype, type_embedding, average,
      inverse_stddev, degree_gain, table, gate_table, type_one_side,
      concatenate_type_embedding, smooth, axis, lower, upper, table_max,
      stride0, stride1, rcut, rcut_smooth, protection, neighbors, basis_dim,
      ws, bs, resnets, w_head, b_head, bias_atom_e, act, seed, n_node, tile,
      want_atom_virial, route_table,
      pad_moment);
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def(
      "dpa1_canonical_force_virial(Tensor descriptor_gradient, Tensor "
      "moment, Tensor edge_vec, Tensor source, Tensor "
      "destination_row_ptr, Tensor atype, Tensor average, Tensor "
      "inverse_stddev, Tensor degree_gain, Tensor table, Tensor "
      "gate_table, int type_one_side, int smooth, int axis, float lower, "
      "float upper, float table_max, float stride0, float stride1, float "
      "rcut, float rcut_smooth, float protection, float neighbors, Tensor "
      "n_node, bool want_atom_virial) -> (Tensor force, Tensor virial, "
      "Tensor atom_virial)");
  library.impl("dpa1_canonical_force_virial", torch::kCUDA,
               &dpa1_canonical_force_virial);
  // Separate operator names keep a concat package from silently running a
  // strip-only kernel on an older runtime. The frozen argument ABI is shared.
  const std::string energy_force_schema =
      "(Tensor edge_vec, Tensor source, Tensor "
      "destination_row_ptr, Tensor atype, Tensor type_embedding, Tensor "
      "average, Tensor inverse_stddev, Tensor degree_gain, Tensor table, "
      "Tensor gate_table, int type_one_side, int concatenate_type_embedding, "
      "int smooth, int axis, float lower, float upper, float table_max, "
      "float stride0, float stride1, float rcut, float rcut_smooth, float "
      "protection, float neighbors, int basis_dim, Tensor[] ws, Tensor[] bs, "
      "int[] resnets, Tensor w_head, Tensor b_head, Tensor bias_atom_e, "
      "int act, Tensor seed, Tensor n_node, int tile, bool want_atom_virial, "
      "int[] route_table) "
      "-> (Tensor energy, Tensor atom_energy, Tensor force, Tensor virial, "
      "Tensor atom_virial)";
  library.def(("dpa1_canonical_energy_force" + energy_force_schema).c_str());
  library.impl("dpa1_canonical_energy_force", torch::kCUDA,
               &dpa1_canonical_energy_force<false>);
  library.def(
      ("dpa1_canonical_energy_force_concat" + energy_force_schema).c_str());
  library.impl("dpa1_canonical_energy_force_concat", torch::kCUDA,
               &dpa1_canonical_energy_force<true>);
  // The variant with the empty neighbor slots of the TF backend. A name of
  // its own keeps every package frozen before it on the operator it names.
  library.def(
      "dpa1_canonical_energy_force_pad(Tensor edge_vec, Tensor source, "
      "Tensor destination_row_ptr, Tensor atype, Tensor type_embedding, "
      "Tensor average, Tensor inverse_stddev, Tensor degree_gain, Tensor "
      "table, Tensor gate_table, int type_one_side, int "
      "concatenate_type_embedding, int smooth, int axis, float lower, float "
      "upper, float table_max, float stride0, float stride1, float rcut, "
      "float rcut_smooth, float protection, float neighbors, int basis_dim, "
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, Tensor "
      "b_head, Tensor bias_atom_e, int act, Tensor seed, Tensor n_node, "
      "int tile, bool want_atom_virial, int[] route_table, Tensor "
      "pad_moment) "
      "-> (Tensor energy, Tensor atom_energy, Tensor force, Tensor virial, "
      "Tensor atom_virial)");
  library.impl("dpa1_canonical_energy_force_pad", torch::kCUDA,
               &dpa1_canonical_energy_force_pad);
}
