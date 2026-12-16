// SPDX-License-Identifier: LGPL-3.0-or-later
//
// ZBL switch operators of the compact canonical DP+ZBL deployment graph.
//
// A DP+ZBL model gives every atom the switched energy
//
//     E_i = (1 - c_i) E_dp,i + c_i E_z,i ,
//
// with c_i a polynomial switch of the soft minimum sigma_i of the lengths of
// the atom's edges and E_z,i a tabulated pair energy summed over them. The
// single fused DPA1 operator evaluates the learned term: it multiplies the
// per-node seed into every atomic energy, so seeding it with own (1 - c_i)
// yields the energy and the force of (1 - c_i) E_dp,i at a frozen weight.
// The two operators here add the rest on the same compact edge stream and
// materialize no per-edge tensor:
//
//   zbl_switch_prepare  the two seeds and the tabulated energy of a node;
//   zbl_switch_force    d/dr [ c_i E_z,i + (E_z,i - E_dp,i) c_i ] , folded
//                       in the fixed-point convention of the DPA1 force fold.
//
// One warp owns one destination row. The destination half of the force
// accumulates in registers and the source half through int64 atomics, so the
// assembled force is bitwise reproducible run over run; the nine
// source-attributed virial terms follow the dense and graph-route convention.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

#include "dpa1_graph_compress_launch.h"

namespace {

using deepmd_dpa1_compress::kForceFixedInverse;
using deepmd_dpa1_compress::kForceGuardLimit;
using deepmd_dpa1_compress::kForceWordLimit;
using deepmd_dpa1_compress::kForceWords;

constexpr int kWarpsPerBlock = 8;
constexpr double kFixedScale = 4294967296.0;  // 2^32 words per unit.

__device__ __forceinline__ double fixed_nan() {
  return __longlong_as_double(0x7ff8000000000000LL);
}

// One fixed-point word of a force or virial contribution, under the rule of
// the DPA1 force fold: a magnitude that reaches 2^30, or a non-finite value,
// refuses to convert and flags the caller.
__device__ __forceinline__ long long fixed_word(double value, bool& guarded) {
  if (!(fabs(value) < static_cast<double>(kForceGuardLimit))) {
    guarded = true;
    return 0LL;
  }
  return __double2ll_rn(value * kFixedScale);
}

template <typename T>
__device__ __forceinline__ T warp_total(T value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

struct Edge {
  double x;
  double y;
  double z;
  double rr;
};

__device__ __forceinline__ Edge read_edge(
    const float* __restrict__ edge_vec, long edge) {
  const double x = edge_vec[edge * 3];
  const double y = edge_vec[edge * 3 + 1];
  const double z = edge_vec[edge * 3 + 2];
  return {x, y, z, sqrt(x * x + y * y + z * z)};
}

// ZBL weight of a soft minimum.
__device__ __forceinline__ double switch_coef_of(double sigma,
                                                double sw_rmin,
                                                double sw_rmax) {
  if (sigma < sw_rmin) {
    return 1.0;
  }
  if (sigma >= sw_rmax) {
    return 0.0;
  }
  const double u = (sigma - sw_rmin) / (sw_rmax - sw_rmin);
  const double u2 = u * u;
  const double u3 = u2 * u;
  return -6.0 * u2 * u3 + 15.0 * u3 * u - 10.0 * u3 + 1.0;
}

// Derivative of the ZBL weight with respect to the soft minimum: zero outside
// the switch interval, where the weight is constant.
__device__ __forceinline__ double switch_slope_of(double sigma,
                                                  double sw_rmin,
                                                  double sw_rmax) {
  if (!(sigma >= sw_rmin && sigma < sw_rmax)) {
    return 0.0;
  }
  const double u = (sigma - sw_rmin) / (sw_rmax - sw_rmin);
  return -30.0 * u * u * (1.0 - u) * (1.0 - u) / (sw_rmax - sw_rmin);
}

struct TableGeometry {
  double rmin;
  double inverse_hh;
  double table_end;
};

__device__ __forceinline__ TableGeometry table_geometry(
    const double* __restrict__ table_info, int nspline) {
  const double rmin = table_info[0];
  const double hh = table_info[1];
  return {rmin, 1.0 / hh, rmin + nspline * hh};
}

struct TabulatedPair {
  double energy;
  double derivative;  // with respect to the distance
};

// Cubic-spline pair energy of one edge and its radial derivative. The dense
// route zeroes the pair at the cutoff and beyond the end of the table, and
// extrapolates below the start of the table with the first spline.
__device__ __forceinline__ TabulatedPair tabulated_pair(
    const double* __restrict__ table_data,
    long i_type,
    long j_type,
    int ntype,
    int nspline,
    double rr,
    const TableGeometry& geometry,
    double rcut) {
  if (!(rr < rcut && rr < geometry.table_end)) {
    return {0.0, 0.0};
  }
  const double uu = (rr - geometry.rmin) * geometry.inverse_hh;
  int index = static_cast<int>(uu);
  index = std::min(std::max(index, 0), nspline - 1);
  const double t = uu - index;
  const double* coefficient =
      table_data + ((i_type * ntype + j_type) * nspline + index) * 4;
  return {
      ((coefficient[0] * t + coefficient[1]) * t + coefficient[2]) * t +
          coefficient[3],
      ((3.0 * coefficient[0] * t + 2.0 * coefficient[1]) * t +
       coefficient[2]) *
          geometry.inverse_hh};
}

// Seeds and tabulated energy of every node.
template <typename Index>
__global__ void zbl_switch_prepare_kernel(
    long node_count,
    const float* __restrict__ edge_vec,
    const Index* __restrict__ source,
    const long* __restrict__ destination_row_ptr,
    const long* __restrict__ atype,
    const bool* __restrict__ ownership,
    const double* __restrict__ table_info,
    const double* __restrict__ table_data,
    int ntype,
    int nspline,
    double smin_alpha,
    double sw_rmin,
    double sw_rmax,
    double rcut,
    double* __restrict__ dp_seed,
    double* __restrict__ zbl_seed,
    double* __restrict__ zbl_energy) {
  const int lane = threadIdx.x & 31;
  const TableGeometry geometry = table_geometry(table_info, nspline);
  const long stride = static_cast<long>(gridDim.x) * kWarpsPerBlock;
  for (long node = static_cast<long>(blockIdx.x) * kWarpsPerBlock +
                   (threadIdx.x >> 5);
       node < node_count; node += stride) {
    const long begin = destination_row_ptr[node];
    const long end = destination_row_ptr[node + 1];
    const long i_type = atype[node];
    double numerator = 0.0;
    double denominator = 0.0;
    double energy = 0.0;
    for (long edge = begin + lane; edge < end; edge += 32) {
      const Edge e = read_edge(edge_vec, edge);
      const double weight = exp(-e.rr / smin_alpha);
      numerator += e.rr * weight;
      denominator += weight;
      const TabulatedPair pair = tabulated_pair(
          table_data, i_type, atype[static_cast<long>(source[edge])], ntype,
          nspline, e.rr, geometry, rcut);
      energy += 0.5 * pair.energy;
    }
    numerator = warp_total(numerator);
    denominator = warp_total(denominator);
    energy = warp_total(energy);
    if (lane == 0) {
      // An atom without an edge keeps the full weight of the learned model.
      const double coef =
          denominator > 0.0
              ? switch_coef_of(numerator / denominator, sw_rmin, sw_rmax)
              : 0.0;
      const double own = ownership[node] ? 1.0 : 0.0;
      dp_seed[node] = own * (1.0 - coef);
      zbl_seed[node] = own * coef;
      zbl_energy[node] = energy;
    }
  }
}

// Switched ZBL force of every node, in fixed-point words.
template <typename Index>
__global__ void zbl_switch_force_kernel(
    long node_count,
    const float* __restrict__ edge_vec,
    const Index* __restrict__ source,
    const long* __restrict__ destination_row_ptr,
    const long* __restrict__ atype,
    const double* __restrict__ table_info,
    const double* __restrict__ table_data,
    int ntype,
    int nspline,
    const double* __restrict__ dp_seed,
    const double* __restrict__ zbl_seed,
    const double* __restrict__ zbl_energy,
    const double* __restrict__ dp_atom_energy,
    double smin_alpha,
    double sw_rmin,
    double sw_rmax,
    double rcut,
    long long* __restrict__ force_fixed,
    long long* __restrict__ node_virial_fixed) {
  const int lane = threadIdx.x & 31;
  const TableGeometry geometry = table_geometry(table_info, nspline);
  const long stride = static_cast<long>(gridDim.x) * kWarpsPerBlock;
  for (long node = static_cast<long>(blockIdx.x) * kWarpsPerBlock +
                   (threadIdx.x >> 5);
       node < node_count; node += stride) {
    const long begin = destination_row_ptr[node];
    const long end = destination_row_ptr[node + 1];
    const long i_type = atype[node];
    double numerator = 0.0;
    double denominator = 0.0;
    for (long edge = begin + lane; edge < end; edge += 32) {
      const double rr = read_edge(edge_vec, edge).rr;
      const double weight = exp(-rr / smin_alpha);
      numerator += rr * weight;
      denominator += weight;
    }
    numerator = warp_total(numerator);
    denominator = warp_total(denominator);
    // The soft minimum is 0/0, hence NaN, for a row without an edge; the
    // switch slope is then zero and the switch term never reads it.
    const double sigma = numerator / denominator;
    const double slope = switch_slope_of(sigma, sw_rmin, sw_rmax);
    // The learned operator carries own (1 - c) E_dp at a frozen weight; the
    // raw learned energy behind its atomic energy drives the gradient of the
    // switch. Both seeds vanish together on a halo node.
    const double dp_weight = dp_seed[node];
    const double zbl_weight = zbl_seed[node];
    const double own = (dp_weight + zbl_weight) > 0.0 ? 1.0 : 0.0;
    const double learned_energy =
        dp_weight > 0.0 ? dp_atom_energy[node] / dp_weight : 0.0;
    const double switch_gain =
        own * (zbl_energy[node] - learned_energy) * slope;
    const double pair_gain = zbl_weight;
    long long words[3] = {0LL, 0LL, 0LL};
    bool guarded = false;
    for (long edge = begin + lane; edge < end; edge += 32) {
      const Edge e = read_edge(edge_vec, edge);
      if (!(e.rr > 0.0)) {
        continue;
      }
      double gain = 0.0;
      if (pair_gain != 0.0) {
        const TabulatedPair pair = tabulated_pair(
            table_data, i_type, atype[static_cast<long>(source[edge])], ntype,
            nspline, e.rr, geometry, rcut);
        gain += pair_gain * 0.5 * pair.derivative;
      }
      if (switch_gain != 0.0) {
        // d sigma / dr = (w / D) [(1 - r / alpha) + sigma / alpha]
        const double weight = exp(-e.rr / smin_alpha);
        gain += switch_gain * (weight / denominator) *
                ((1.0 - e.rr / smin_alpha) + sigma / smin_alpha);
      }
      if (gain == 0.0) {
        continue;
      }
      const double gradient[3] = {gain * e.x / e.rr, gain * e.y / e.rr,
                                  gain * e.z / e.rr};
      const double position[3] = {e.x, e.y, e.z};
      long long edge_words[12];
      bool edge_guarded = false;
      for (int direction = 0; direction < 3; ++direction) {
        edge_words[direction] = fixed_word(gradient[direction], edge_guarded);
        for (int component = 0; component < 3; ++component) {
          edge_words[3 + direction * 3 + component] =
              fixed_word(-gradient[direction] * position[component],
                         edge_guarded);
        }
      }
      if (edge_guarded) {
        guarded = true;
        continue;
      }
      words[0] += edge_words[0];
      words[1] += edge_words[1];
      words[2] += edge_words[2];
      const long source_node = static_cast<long>(source[edge]);
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 0),
                static_cast<unsigned long long>(-edge_words[0]));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 1),
                static_cast<unsigned long long>(-edge_words[1]));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 2),
                static_cast<unsigned long long>(-edge_words[2]));
#pragma unroll
      for (int term = 0; term < 9; ++term) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      node_virial_fixed + source_node * 9 + term),
                  static_cast<unsigned long long>(edge_words[3 + term]));
      }
    }
    words[0] = warp_total(words[0]);
    words[1] = warp_total(words[1]);
    words[2] = warp_total(words[2]);
    guarded = __any_sync(0xffffffffu, guarded);
    if (lane == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + node * kForceWords + 0),
                static_cast<unsigned long long>(words[0]));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + node * kForceWords + 1),
                static_cast<unsigned long long>(words[1]));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + node * kForceWords + 2),
                static_cast<unsigned long long>(words[2]));
      if (guarded) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + node * kForceWords + 3),
                  1ULL);
      }
    }
  }
}

constexpr int kEpilogueBlocks = 512;
constexpr int kEpilogueThreads = 256;
constexpr int kEpilogueTotals = 10;  // 1 energy + 9 virial components.

// Convert the fixed-point accumulators to fp64 outputs and reduce the frame
// totals, after the scheme of the DPA1 epilogue: a fixed grid, one partial
// per block and frame, and the last block of a frame folding the partials in
// ascending block order, so the frame totals are reproducible. A guarded or
// non-finite node NaNs the whole frame, so an overflow cannot pass silently.
__global__ void zbl_switch_epilogue_kernel(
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
    double* __restrict__ partial,  // (nf, grid, 10)
    unsigned int* __restrict__ ticket) {
  __shared__ double warp_sums[kEpilogueThreads / 32][kEpilogueTotals];
  __shared__ bool frame_bad_flag;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x / 32;

  for (int frame = 0; frame < frame_count; ++frame) {
    const long begin = frame_row_ptr[frame];
    const long end = frame_row_ptr[frame + 1];
    const long chunk = (end - begin + gridDim.x - 1) / gridDim.x;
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
      const long long* words = force_fixed + node * kForceWords;
      const bool force_bad = words[3] != 0 ||
                             llabs(words[0]) >= kForceWordLimit ||
                             llabs(words[1]) >= kForceWordLimit ||
                             llabs(words[2]) >= kForceWordLimit;
      bad = bad || force_bad;
      for (int direction = 0; direction < 3; ++direction) {
        force[node * 3 + direction] =
            force_bad ? fixed_nan()
                      : static_cast<double>(words[direction]) *
                            kForceFixedInverse;
      }
      const double value = energy_raw[node] * seed[node];
      energy_sum += value;
      atom_energy[node] = value;
      bad = bad || !isfinite(value);
      const long long* terms = node_virial_fixed + node * 9;
      for (int component = 0; component < 9; ++component) {
        const bool overflow = llabs(terms[component]) >= kForceWordLimit;
        bad = bad || overflow;
        const double converted =
            overflow ? 0.0
                     : static_cast<double>(terms[component]) *
                           kForceFixedInverse;
        virial_sum[component] += converted;
        if (atom_virial != nullptr) {
          atom_virial[node * 9 + component] =
              (force_bad || overflow) ? fixed_nan() : converted;
        }
      }
    }
    // NaN survives every reduction of the tree, so the flag needs no OR-chain.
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
        double* slot =
            partial +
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
              partial +
              static_cast<long>(frame) * gridDim.x * kEpilogueTotals;
          for (int block = 0; block < static_cast<int>(gridDim.x); ++block) {
            const double* block_slot =
                frame_partial + static_cast<long>(block) * kEpilogueTotals;
#pragma unroll
            for (int component = 0; component < kEpilogueTotals;
                 ++component) {
              folded[component] += block_slot[component];
            }
          }
          // Every other block finished its slice of this frame before its
          // ticket increment, and this block runs past the last one.
          const bool frame_bad = isnan(folded[0]);
          energy[frame] = frame_bad ? fixed_nan() : folded[0];
#pragma unroll
          for (int component = 0; component < 9; ++component) {
            virial[static_cast<long>(frame) * 9 + component] =
                frame_bad ? fixed_nan() : folded[1 + component];
          }
          if (frame_bad) {
            frame_bad_flag = true;
          }
        }
      }
    }
    __syncthreads();
    if (frame_bad_flag) {
      // Frame-wide NaN, written by the whole block: every force and per-node
      // virial row of the frame and every atomic energy.
      for (long node = begin + tid; node < end; node += blockDim.x) {
        for (int direction = 0; direction < 3; ++direction) {
          force[node * 3 + direction] = fixed_nan();
        }
        if (atom_virial != nullptr) {
          for (int component = 0; component < 9; ++component) {
            atom_virial[node * 9 + component] = fixed_nan();
          }
        }
        atom_energy[node] = fixed_nan();
      }
    }
    __syncthreads();
  }
}

#define ZBL_SWITCH_CHECK_LAUNCH(what)                                        \
  do {                                                                       \
    const cudaError_t error = cudaGetLastError();                            \
    TORCH_CHECK(error == cudaSuccess, what, ": ", cudaGetErrorString(error)); \
  } while (0)

long row_blocks(long node_count) {
  return std::min<long>(
      1LL << 20,
      std::max<long>(1, (node_count + kWarpsPerBlock - 1) / kWarpsPerBlock));
}

torch::Tensor frame_row_pointer(const torch::Tensor& n_node) {
  return torch::cat({torch::zeros({1}, n_node.options()),
                     torch::cumsum(n_node, 0)})
      .to(torch::kInt64)
      .contiguous();
}

void check_switch_graph(const torch::Tensor& edge_vec,
                        const torch::Tensor& source,
                        const torch::Tensor& destination_row_ptr,
                        const torch::Tensor& atype,
                        const torch::Tensor& table_info,
                        const torch::Tensor& table_data) {
  TORCH_CHECK(edge_vec.is_cuda() && edge_vec.dim() == 2 &&
                  edge_vec.size(1) == 3 &&
                  edge_vec.scalar_type() == torch::kFloat32 &&
                  edge_vec.is_contiguous(),
              "zbl switch: edge_vec must be contiguous CUDA fp32 with shape "
              "(S, 3)");
  TORCH_CHECK(
      source.numel() == edge_vec.size(0) &&
          (source.scalar_type() == torch::kInt32 ||
           source.scalar_type() == torch::kUInt32 ||
           source.scalar_type() == torch::kInt64),
      "zbl switch: source must be int32, uint32, or int64 with one entry per "
      "edge");
  TORCH_CHECK(destination_row_ptr.numel() == atype.size(0) + 1 &&
                  destination_row_ptr.scalar_type() == torch::kInt64,
              "zbl switch: destination_row_ptr must be int64 with N + 1 "
              "entries");
  TORCH_CHECK(atype.scalar_type() == torch::kInt64,
              "zbl switch: atype must be int64");
  TORCH_CHECK(table_info.is_cuda() && table_info.is_contiguous() &&
                  table_info.scalar_type() == torch::kFloat64 &&
                  table_info.numel() >= 2,
              "zbl switch: table_info must be a contiguous CUDA fp64 vector "
              "of at least two entries, the table start and its stride");
  TORCH_CHECK(table_data.is_cuda() && table_data.is_contiguous() &&
                  table_data.scalar_type() == torch::kFloat64 &&
                  table_data.dim() == 4 && table_data.size(0) >= 1 &&
                  table_data.size(0) == table_data.size(1) &&
                  table_data.size(2) >= 1 && table_data.size(3) == 4,
              "zbl switch: table_data must be a contiguous CUDA fp64 table of "
              "shape (ntype, ntype, nspline, 4)");
  const torch::Device device = edge_vec.device();
  TORCH_CHECK(source.device() == device &&
                  destination_row_ptr.device() == device &&
                  atype.device() == device &&
                  table_info.device() == device &&
                  table_data.device() == device,
              "zbl switch: every tensor must sit on the device of edge_vec");
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> zbl_switch_prepare(
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table_info,
    torch::Tensor table_data,
    torch::Tensor ownership,
    double smin_alpha,
    double sw_rmin,
    double sw_rmax,
    double rcut) {
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  check_switch_graph(edge_vec, source, destination_row_ptr, atype, table_info,
                     table_data);
  const torch::Tensor source_c = source.contiguous();
  const torch::Tensor row_ptr = destination_row_ptr.contiguous();
  const torch::Tensor atype_c = atype.contiguous();
  const torch::Tensor info = table_info.contiguous();
  const torch::Tensor table = table_data.contiguous();
  TORCH_CHECK(ownership.is_cuda() && ownership.is_contiguous() &&
                  ownership.scalar_type() == torch::kBool &&
                  ownership.numel() == node_count &&
                  ownership.device() == edge_vec.device(),
              "zbl_switch_prepare: ownership must be a contiguous CUDA bool "
              "tensor with one entry per node");
  const torch::Tensor own = ownership.contiguous();
  auto f64 = edge_vec.options().dtype(torch::kFloat64);
  auto dp_seed = torch::empty({node_count, 1}, f64);
  auto zbl_seed = torch::empty({node_count, 1}, f64);
  auto zbl_energy = torch::empty({node_count, 1}, f64);
  if (node_count == 0) {
    return {dp_seed, zbl_seed, zbl_energy};
  }
  const int ntype = static_cast<int>(table.size(0));
  const int nspline = static_cast<int>(table.size(2));
  const unsigned int blocks = static_cast<unsigned int>(row_blocks(node_count));
  const auto stream = at::cuda::getCurrentCUDAStream();
#define ZBL_SWITCH_LAUNCH_PREPARE(Index)                                     \
  zbl_switch_prepare_kernel<Index><<<blocks, kWarpsPerBlock * 32, 0, stream>>>( \
      node_count, edge_vec.data_ptr<float>(), source_c.data_ptr<Index>(),     \
      row_ptr.data_ptr<long>(), atype_c.data_ptr<long>(),                    \
      own.data_ptr<bool>(), info.data_ptr<double>(),                         \
      table.data_ptr<double>(), ntype, nspline, smin_alpha, sw_rmin,         \
      sw_rmax, rcut, dp_seed.data_ptr<double>(),                             \
      zbl_seed.data_ptr<double>(), zbl_energy.data_ptr<double>())
  switch (source_c.scalar_type()) {
    case torch::kInt32:
      ZBL_SWITCH_LAUNCH_PREPARE(int32_t);
      break;
    case torch::kUInt32:
      ZBL_SWITCH_LAUNCH_PREPARE(uint32_t);
      break;
    default:
      ZBL_SWITCH_LAUNCH_PREPARE(int64_t);
      break;
  }
#undef ZBL_SWITCH_LAUNCH_PREPARE
  ZBL_SWITCH_CHECK_LAUNCH("zbl switch prepare");
  return {dp_seed, zbl_seed, zbl_energy};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
zbl_switch_force(
    torch::Tensor edge_vec,
    torch::Tensor source,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table_info,
    torch::Tensor table_data,
    torch::Tensor dp_seed,
    torch::Tensor zbl_seed,
    torch::Tensor zbl_energy,
    torch::Tensor dp_atom_energy,
    double smin_alpha,
    double sw_rmin,
    double sw_rmax,
    double rcut,
    torch::Tensor n_node,
    bool want_atom_virial) {
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  const long node_count = atype.size(0);
  check_switch_graph(edge_vec, source, destination_row_ptr, atype, table_info,
                     table_data);
  TORCH_CHECK(n_node.is_cuda() && n_node.is_contiguous() &&
                  n_node.scalar_type() == torch::kInt64,
              "zbl_switch_force: n_node must be a contiguous CUDA int64 "
              "tensor");
  const long frame_count = n_node.size(0);
  auto f64 = edge_vec.options().dtype(torch::kFloat64);
  auto energy = torch::zeros({frame_count, 1}, f64);
  auto atom_energy = torch::empty({node_count, 1}, f64);
  auto force = torch::empty({node_count, 3}, f64);
  auto virial = torch::zeros({frame_count, 9}, f64);
  auto atom_virial =
      torch::empty({want_atom_virial ? node_count : 0, 9}, f64);
  if (node_count == 0 || frame_count == 0) {
    return {energy, atom_energy, force, virial, atom_virial};
  }
  for (const torch::Tensor& column :
       {dp_seed, zbl_seed, zbl_energy, dp_atom_energy}) {
    TORCH_CHECK(column.is_cuda() && column.is_contiguous() &&
                    column.scalar_type() == torch::kFloat64 &&
                    column.numel() == node_count &&
                    column.device() == edge_vec.device(),
                "zbl_switch_force: the seeds and the learned atomic energy "
                "must be contiguous CUDA fp64 with one entry per node");
  }
  const torch::Tensor source_c = source.contiguous();
  const torch::Tensor row_ptr = destination_row_ptr.contiguous();
  const torch::Tensor atype_c = atype.contiguous();
  const torch::Tensor info = table_info.contiguous();
  const torch::Tensor table = table_data.contiguous();
  const torch::Tensor dp_seed_c = dp_seed.contiguous();
  const torch::Tensor zbl_seed_c = zbl_seed.contiguous();
  const torch::Tensor zbl_energy_c = zbl_energy.contiguous();
  const torch::Tensor learned_c = dp_atom_energy.contiguous();
  const int ntype = static_cast<int>(table.size(0));
  const int nspline = static_cast<int>(table.size(2));
  const unsigned int blocks = static_cast<unsigned int>(row_blocks(node_count));
  const auto stream = at::cuda::getCurrentCUDAStream();
  // torch.zeros is a stream-ordered memset, so the operator stays
  // capture-safe and asynchronous.
  auto words = edge_vec.options().dtype(torch::kInt64);
  auto force_fixed = torch::zeros({node_count, kForceWords}, words);
  auto node_virial_fixed = torch::zeros({node_count, 9}, words);
#define ZBL_SWITCH_LAUNCH_FORCE(Index)                                       \
  zbl_switch_force_kernel<Index><<<blocks, kWarpsPerBlock * 32, 0, stream>>>( \
      node_count, edge_vec.data_ptr<float>(), source_c.data_ptr<Index>(),    \
      row_ptr.data_ptr<long>(), atype_c.data_ptr<long>(),                    \
      info.data_ptr<double>(), table.data_ptr<double>(), ntype, nspline,     \
      dp_seed_c.data_ptr<double>(), zbl_seed_c.data_ptr<double>(),           \
      zbl_energy_c.data_ptr<double>(), learned_c.data_ptr<double>(),         \
      smin_alpha, sw_rmin, sw_rmax, rcut,                                    \
      reinterpret_cast<long long*>(force_fixed.data_ptr<int64_t>()),         \
      reinterpret_cast<long long*>(node_virial_fixed.data_ptr<int64_t>()))
  switch (source_c.scalar_type()) {
    case torch::kInt32:
      ZBL_SWITCH_LAUNCH_FORCE(int32_t);
      break;
    case torch::kUInt32:
      ZBL_SWITCH_LAUNCH_FORCE(uint32_t);
      break;
    default:
      ZBL_SWITCH_LAUNCH_FORCE(int64_t);
      break;
  }
#undef ZBL_SWITCH_LAUNCH_FORCE
  ZBL_SWITCH_CHECK_LAUNCH("zbl switch force");

  // The grid scales with the node count, capped at the fixed maximum, so a
  // small system does not pay the whole reduction tree; for a given system
  // size the summation order stays reproducible.
  const torch::Tensor frame_row_ptr = frame_row_pointer(n_node);
  const unsigned int epilogue_blocks = static_cast<unsigned int>(
      std::min<long>(kEpilogueBlocks, std::max<long>(1, (node_count + 127) / 128)));
  auto partial = torch::empty({frame_count, epilogue_blocks, kEpilogueTotals}, f64);
  auto ticket =
      torch::zeros({frame_count}, frame_row_ptr.options().dtype(torch::kInt32));
  zbl_switch_epilogue_kernel<<<epilogue_blocks, kEpilogueThreads, 0, stream>>>(
      static_cast<int>(frame_count), frame_row_ptr.data_ptr<long>(),
      zbl_energy_c.data_ptr<double>(), zbl_seed_c.data_ptr<double>(),
      reinterpret_cast<const long long*>(force_fixed.data_ptr<int64_t>()),
      reinterpret_cast<const long long*>(node_virial_fixed.data_ptr<int64_t>()),
      atom_energy.data_ptr<double>(), force.data_ptr<double>(),
      want_atom_virial ? atom_virial.data_ptr<double>() : nullptr,
      energy.data_ptr<double>(), virial.data_ptr<double>(),
      partial.data_ptr<double>(),
      reinterpret_cast<unsigned int*>(ticket.data_ptr<int32_t>()));
  ZBL_SWITCH_CHECK_LAUNCH("zbl switch epilogue");
  return {energy, atom_energy, force, virial, atom_virial};
}

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def(
      "zbl_switch_prepare(Tensor edge_vec, Tensor source, Tensor "
      "destination_row_ptr, Tensor atype, Tensor table_info, Tensor "
      "table_data, Tensor ownership, float smin_alpha, float sw_rmin, float "
      "sw_rmax, float rcut) -> (Tensor dp_seed, Tensor zbl_seed, Tensor "
      "zbl_energy)");
  library.impl("zbl_switch_prepare", torch::kCUDA, &zbl_switch_prepare);
  library.def(
      "zbl_switch_force(Tensor edge_vec, Tensor source, Tensor "
      "destination_row_ptr, Tensor atype, Tensor table_info, Tensor "
      "table_data, Tensor dp_seed, Tensor zbl_seed, Tensor zbl_energy, Tensor "
      "dp_atom_energy, float smin_alpha, float sw_rmin, float sw_rmax, float "
      "rcut, Tensor n_node, bool want_atom_virial) -> (Tensor energy, Tensor "
      "atom_energy, Tensor force, Tensor virial, Tensor atom_virial)");
  library.impl("zbl_switch_force", torch::kCUDA, &zbl_switch_force);
}
