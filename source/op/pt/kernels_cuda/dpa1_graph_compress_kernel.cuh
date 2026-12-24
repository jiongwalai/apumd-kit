// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA kernels of the geometrically compressed DPA1 graph descriptor.
//
// This header is included by exactly one translation unit per channel width,
// which lets the expensive basis, topology, index, and resource-policy
// specializations compile in parallel.
//
// A warp owns one center node. Widths from 16 through 64 use two 16-lane
// sub-warps on alternating edges; each lane evaluates one or more spline
// channels. Wider tables retain one edge per warp to bound register pressure.
// The node moment and its Gram contraction remain in the same kernel.
//
// The backward recomputes the inexpensive spline value/derivative, contracts
// the descriptor gradient into the four environment channels, and writes each
// edge gradient exactly once. It is inference-oriented (one backward); the
// registered Python autograd bridge continues to expose the edge-vector
// gradient for the level-1 graph path.
//
// Every specialization has balanced (two CTA/SM launch bound) and occupancy
// (four CTA/SM launch bound) resource variants. The first uncaptured call times
// 128- and 256-thread launches on a bounded node sample and caches the selected
// variant per device and workload class. Device-family defaults remain valid
// when timing is disabled or CUDA Graph capture is active.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "dpa1_graph_compress_launch.h"

#ifndef DEEPMD_ENABLE_DPA1_HIGH_LMAX
#define DEEPMD_ENABLE_DPA1_HIGH_LMAX 0
#endif

#include "dpa1_graph_compress_tuning.h"
#include "dpa1_moment_basis.cuh"

// The lmax=2/3/4 compressed kernels are retained below as an experimental
// implementation, but their template instances are disabled by default.
// Current DPA1 production artifacts use lmax=1; the CMake option can restore
// the higher-degree binary specializations without recovering deleted code.

namespace deepmd_dpa1_compress {
namespace {

using deepmd::dpa1_compress_tuning::DeviceProperties;
using deepmd::dpa1_compress_tuning::KernelDirection;
using deepmd::dpa1_compress_tuning::architecture_fallback;
using deepmd::dpa1_compress_tuning::LaunchConfig;
using deepmd::dpa1_compress_tuning::ResourcePolicy;
using deepmd::dpa1_compress_tuning::select_launch_config;
using deepmd::dpa1_compress_tuning::tuning_cache;
using deepmd::dpa1_compress_tuning::tuning_cache_mutex;
using deepmd::dpa1_compress_tuning::TuningKey;
using deepmd::dpa1_compress_tuning::type_count_class;
using deepmd::dpa1_compress_tuning::workload_degree_class;
using deepmd::dpa1_compress_tuning::workload_size_class;

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;

// The batched fold and its register budget have only been tuned for SM70.
// Keep the original scan and launch bounds on every other target.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
constexpr bool kVoltaBatch = true;
#else
constexpr bool kVoltaBatch = false;
#endif

template <bool Concat, int Width, bool FoldForce, int RowSplit>
constexpr bool kVoltaBatchFold =
    kVoltaBatch && Concat && Width == 64 && FoldForce && RowSplit == 1;

// The gate value whose row marks an excluded type pair (P3.3): the
// freeze writes exactly -1 into every channel of an excluded pair's
// gate row, and every scan treats the pair's embedding (and each
// derivative of it) as identically zero -- the contribution the
// eager pair exclusion zeroes through the environment row. A
// legitimate gate of exactly -1 makes 1 + gate zero as well, so the
// sentinel changes no value it does not share the semantics of.
constexpr float kExcludedGate = -1.0f;

__device__ __forceinline__ float switch_value(float radius,
                                              float lower,
                                              float upper) {
  const float coordinate =
      __fdividef(fminf(fmaxf(radius, lower), upper) - lower, upper - lower);
  const float square = coordinate * coordinate;
  return square * coordinate * (-6.0f * square + 15.0f * coordinate - 10.0f) +
         1.0f;
}

__device__ __forceinline__ float switch_derivative(float radius,
                                                   float lower,
                                                   float upper) {
  if (radius <= lower || radius >= upper) {
    return 0.0f;
  }
  const float coordinate = __fdividef(radius - lower, upper - lower);
  const float square = coordinate * coordinate;
  return __fdividef(
      -30.0f * square * square + 60.0f * square * coordinate - 30.0f * square,
      upper - lower);
}

struct TableLocation {
  int index;
  float coordinate;
  float extrapolation;
  float inverse_step = 0.0f;  // du/ds of the normalized concat polynomial
};

__device__ __forceinline__ int high_tail_index(
    float lower, float upper, float table_max, float stride0, float stride1) {
  const float boundary = nextafterf(table_max, lower);
  const int first_stride = static_cast<int>(__fdividef(upper - lower, stride0));
  return first_stride + static_cast<int>(__fdividef(boundary - upper, stride1));
}

__device__ __forceinline__ TableLocation locate_table(float radial,
                                                      float lower,
                                                      float upper,
                                                      float table_max,
                                                      float stride0,
                                                      float stride1) {
  TableLocation location;
  location.coordinate = radial;
  location.extrapolation = 0.0f;
  if (radial < lower) {
    location.index = 0;
    location.coordinate = 0.0f;
    location.extrapolation = radial - lower;
  } else if (radial < upper) {
    location.index = static_cast<int>(__fdividef(radial - lower, stride0));
    location.coordinate -= location.index * stride0 + lower;
  } else if (radial < table_max) {
    const int first_stride =
        static_cast<int>(__fdividef(upper - lower, stride0));
    location.index =
        first_stride + static_cast<int>(__fdividef(radial - upper, stride1));
    location.coordinate -= (location.index - first_stride) * stride1 + upper;
  } else {
    const int first_stride =
        static_cast<int>(__fdividef(upper - lower, stride0));
    location.index = high_tail_index(lower, upper, table_max, stride0, stride1);
    location.coordinate =
        table_max - ((location.index - first_stride) * stride1 + upper);
    location.extrapolation = radial - table_max;
  }
  return location;
}

__device__ __forceinline__ void load_coefficients(const float* table,
                                                  const TableLocation& location,
                                                  int channel,
                                                  int width,
                                                  float2& c01,
                                                  float2& c23,
                                                  float2& c45) {
  const long offset = static_cast<long>(location.index) * width * 6 +
                      static_cast<long>(channel) * 6;
  c01 = __ldg(reinterpret_cast<const float2*>(table + offset));
  c23 = __ldg(reinterpret_cast<const float2*>(table + offset + 2));
  c45 = __ldg(reinterpret_cast<const float2*>(table + offset + 4));
}

__device__ __forceinline__ float evaluate_table_forward(
    const float* table, const TableLocation& location, int channel, int width) {
  float2 c01, c23, c45;
  load_coefficients(table, location, channel, width, c01, c23, c45);
  const float value =
      c01.x + (c01.y + (c23.x + (c23.y + (c45.x + c45.y * location.coordinate) *
                                             location.coordinate) *
                                    location.coordinate) *
                           location.coordinate) *
                  location.coordinate;
  if (location.extrapolation == 0.0f) {
    return value;
  }
  const float derivative =
      c01.y +
      (2.0f * c23.x +
       (3.0f * c23.y + (4.0f * c45.x + 5.0f * c45.y * location.coordinate) *
                           location.coordinate) *
           location.coordinate) *
          location.coordinate;
  return value + derivative * location.extrapolation;
}

__device__ __forceinline__ float2 evaluate_table_backward(
    const float* table, const TableLocation& location, int channel, int width) {
  float2 c01, c23, c45;
  load_coefficients(table, location, channel, width, c01, c23, c45);
  float value = c45.y;
  float derivative = 0.0f;
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c45.x);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c23.y);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c23.x);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c01.y);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c01.x);
  return make_float2(value + derivative * location.extrapolation, derivative);
}

// ---------------------------------------------------------------------------
// S1 small radial table (mixed-precision packed rows).
//
// The coarsened table stores each (row, channel) slot as one 16-byte word:
// c0 and c1 stay fp32 (the value and slope terms dominate the evaluation
// error, so halving them would break the compression envelope), c2 through
// c5 are fp16 (their h^2..h^5 scaling keeps the fp16 rounding at the E0
// level; the python-side criteria measured 1.5e-6 end to end, tighter than
// the production fp32 table's 7.8e-6). One __ldg of an aligned uint4 serves
// a channel, and the lanes of a scan read consecutive channels of one row,
// so the 16-byte words coalesce the same way the gate rows do.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_small_coefficients(
    const uint4* table, const TableLocation& location, int channel, int width,
    float2& c01, float2& c23, float2& c45) {
  const long offset = static_cast<long>(location.index) * width + channel;
  const uint4 raw = __ldg(table + offset);
  c01 = make_float2(__int_as_float(raw.x), __int_as_float(raw.y));
  const __half2 low_bits = reinterpret_cast<const __half2&>(raw.z);
  const __half2 high_bits = reinterpret_cast<const __half2&>(raw.w);
  const float2 low = __half22float2(low_bits);
  const float2 high = __half22float2(high_bits);
  c23 = make_float2(low.x, low.y);
  c45 = make_float2(high.x, high.y);
}

__device__ __forceinline__ float evaluate_small_forward(
    const uint4* table, const TableLocation& location, int channel,
    int width) {
  float2 c01, c23, c45;
  load_small_coefficients(table, location, channel, width, c01, c23, c45);
  const float value =
      c01.x + (c01.y + (c23.x + (c23.y + (c45.x + c45.y * location.coordinate) *
                                             location.coordinate) *
                                    location.coordinate) *
                           location.coordinate) *
                  location.coordinate;
  if (location.extrapolation == 0.0f) {
    return value;
  }
  const float derivative =
      c01.y +
      (2.0f * c23.x +
       (3.0f * c23.y + (4.0f * c45.x + 5.0f * c45.y * location.coordinate) *
                           location.coordinate) *
           location.coordinate) *
          location.coordinate;
  return value + derivative * location.extrapolation;
}

__device__ __forceinline__ float2 evaluate_small_backward(
    const uint4* table, const TableLocation& location, int channel, int width) {
  float2 c01, c23, c45;
  load_small_coefficients(table, location, channel, width, c01, c23, c45);
  float value = c45.y;
  float derivative = 0.0f;
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c45.x);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c23.y);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c23.x);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c01.y);
  derivative = fmaf(derivative, location.coordinate, value);
  value = fmaf(value, location.coordinate, c01.x);
  return make_float2(value + derivative * location.extrapolation, derivative);
}

// The leader chooses the neighbor-specific interval once per edge. Unlike
// strip, concat holds the boundary value outside the grid. Only the radial
// derivative of the embedding vanishes there, not the basis derivative.
template <bool Concat>
__device__ __forceinline__ TableLocation locate_embedding(float radial,
                                                          int neighbor,
                                                          int types,
                                                          int row,
                                                          ConcatGrid grid,
                                                          float lower,
                                                          float upper,
                                                          float table_max,
                                                          float stride0,
                                                          float stride1) {
  if constexpr (!Concat) {
    return locate_table(radial, lower, upper, table_max, stride0, stride1);
  }
  TableLocation loc{};
  if (neighbor < 0 || neighbor >= types) {
    loc.index = -1;
    return loc;
  }
  const float s = fminf(fmaxf(radial, 0.0f), table_max);
  const bool coarse = s >= upper && grid.fine < grid.intervals;
  const int offset = coarse ? grid.fine : 0;
  const float base = coarse ? upper : 0.0f;
  const float step = coarse ? stride1 : stride0;
  const float inv = 1.0f / step;
  const int i = min(static_cast<int>((s - base) * inv),
                    (coarse ? grid.intervals : grid.fine) - offset - 1);
  loc.index = row * grid.intervals + offset + i;
  const float u = (s - fmaf(static_cast<float>(i), step, base)) * inv;
  loc.coordinate = fminf(fmaxf(u, 0.0f), 1.0f);
  loc.inverse_step = radial >= 0.0f && radial <= table_max ? inv : 0.0f;
  return loc;
}

// Native concat layout [type or pair, interval, power, channel]. Lanes read
// adjacent channels of each coefficient. The forward specialization drops the
// slope.
template <bool Backward>
__device__ __forceinline__ float2 evaluate_concat(const float* table,
                                                  const TableLocation& loc,
                                                  int channel,
                                                  int width) {
  if (loc.index < 0) {
    return make_float2(0.0f, 0.0f);
  }
  const float* p = table + static_cast<long>(loc.index) * 6 * width + channel;
  float value = __ldg(p + 5 * width);
  float slope = 0.0f;
#pragma unroll
  for (int j = 4; j >= 0; --j) {
    if constexpr (Backward) {
      slope = fmaf(slope, loc.coordinate, value);
    }
    value = fmaf(value, loc.coordinate, __ldg(p + j * width));
  }
  return make_float2(value, slope * loc.inverse_step);
}

// The packed table contains channels lane + 16*i in the i-th
// component. Retain the scalar Horner and gradient reduction orders.
// The caller zero-initializes the results for excluded neighbors.
__device__ __forceinline__ void evaluate_interleaved_concat(
    const float* packed,
    const TableLocation& loc,
    int half_lane,
    float2 (&values)[4]) {
  if (loc.index < 0) {
    return;
  }
  const float4* p = reinterpret_cast<const float4*>(packed) +
                    static_cast<long>(loc.index) * 6 * 16 + half_lane;
  const float4 first = __ldg(p + 5 * 16);
  float value[4] = {first.x, first.y, first.z, first.w};
  float deriv[4] = {};
#pragma unroll
  for (int j = 4; j >= 0; --j) {
    const float4 coeff = __ldg(p + j * 16);
    const float a[4] = {coeff.x, coeff.y, coeff.z, coeff.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      deriv[i] = fmaf(deriv[i], loc.coordinate, value[i]);
      value[i] = fmaf(value[i], loc.coordinate, a[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = make_float2(value[i], deriv[i] * loc.inverse_step);
  }
}

// A C64 row consists of six groups of sixteen aligned float4 words.
// For native tables lane 4*q+r owns channels 16*r+4*q+j so that
// each group of four lanes needs just one register transpose per row.
__device__ __forceinline__ float4 evaluate_concat64_forward(
    const float* table, const TableLocation& loc, int word) {
  if (loc.index < 0) {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  const float4* p = reinterpret_cast<const float4*>(table) +
                    static_cast<long>(loc.index) * 6 * 16 + word;
  float4 value = __ldg(p + 5 * 16);
#pragma unroll
  for (int j = 4; j >= 0; --j) {
    const float4 c = __ldg(p + j * 16);
    value.x = fmaf(value.x, loc.coordinate, c.x);
    value.y = fmaf(value.y, loc.coordinate, c.y);
    value.z = fmaf(value.z, loc.coordinate, c.z);
    value.w = fmaf(value.w, loc.coordinate, c.w);
  }
  return value;
}

// Exchange one bit of the register index with the matching lane bit.
// Only the register whose bit differs from the lane needs to move.
template <int Bit>
__device__ __forceinline__ void transpose_concat_pair(float& low,
                                                      float& high,
                                                      int lane) {
  const bool upper = (lane & Bit) != 0;
  const float peer = __shfl_xor_sync(0xffffffffu, upper ? low : high, Bit);
  if (upper) {
    low = peer;
  } else {
    high = peer;
  }
}

template <int BasisDim>
struct EdgeEnvironment {
  float radial;
  float basis[BasisDim];
  float switch_factor;
  float gate_switch_factor;
  float gate_switch_gradient;
  float x;
  float y;
  float z;
  float radius;
  int pair_index;
  // Source node type of the edge (P2b.2): the slot maps fold it into the
  // cached gate rows instead of the pairwise type-pair lookup.
  int neighbor_type;
};

template <int BasisDim, typename index_t>
__device__ __forceinline__ EdgeEnvironment<BasisDim> load_environment(
    long edge,
    int center_type,
    int ntypes,
    bool one_side,
    bool apumd,
    float rcut,
    float rcut_smooth,
    float protection,
    float inverse_neighbors,
    const float* edge_vec,
    const index_t* edge_index,
    const long* atype,
    const float* average,
    const float* inverse_stddev) {
  EdgeEnvironment<BasisDim> environment;
  const long source = static_cast<long>(edge_index[edge]);
  const int neighbor_type = static_cast<int>(atype[source]);
  environment.neighbor_type = neighbor_type;
  environment.x = edge_vec[edge * 3 + 0];
  environment.y = edge_vec[edge * 3 + 1];
  environment.z = edge_vec[edge * 3 + 2];
  const float square_length = environment.x * environment.x +
                              environment.y * environment.y +
                              environment.z * environment.z;
  environment.radius =
      square_length > 0.0f ? square_length * rsqrtf(square_length) : 0.0f;
  const float denominator = environment.radius + protection;
  environment.switch_factor =
      switch_value(environment.radius, rcut_smooth, rcut);
  const float inverse_denominator = __fdividef(1.0f, denominator);
  const float radial_scale =
      environment.switch_factor * inverse_denominator * inverse_denominator;
  const float* center_average = average + static_cast<long>(center_type) * 4;
  const float* center_inverse_stddev =
      inverse_stddev + static_cast<long>(center_type) * 4;
  environment.radial =
      (environment.switch_factor * inverse_denominator - center_average[0]) *
      center_inverse_stddev[0];
  environment.gate_switch_factor = environment.switch_factor;
  environment.gate_switch_gradient =
      switch_derivative(environment.radius, rcut_smooth, rcut);
  if (apumd) {
    const float recovered =
        environment.radial / center_inverse_stddev[0] + center_average[0];
    const float argument = 1.0f - rcut_smooth * recovered;
    const float value = 1.0f - argument * argument * argument;
    if (value <= 0.0f || value >= 1.0f) {
      environment.gate_switch_factor = value <= 0.0f ? 0.0f : 1.0f;
      environment.gate_switch_gradient = 0.0f;
    } else {
      const float radial_derivative =
          switch_derivative(environment.radius, rcut_smooth, rcut) *
              inverse_denominator -
          environment.switch_factor * inverse_denominator * inverse_denominator;
      environment.gate_switch_factor = value;
      environment.gate_switch_gradient =
          3.0f * rcut_smooth * argument * argument * radial_derivative;
    }
  }
  environment.basis[0] = environment.radial * inverse_neighbors;
  environment.basis[1] = (environment.x * radial_scale - center_average[1]) *
                         center_inverse_stddev[1] * inverse_neighbors;
  environment.basis[2] = (environment.y * radial_scale - center_average[2]) *
                         center_inverse_stddev[2] * inverse_neighbors;
  environment.basis[3] = (environment.z * radial_scale - center_average[3]) *
                         center_inverse_stddev[3] * inverse_neighbors;
  if constexpr (BasisDim > 4) {
    const float vx = environment.x * inverse_denominator;
    const float vy = environment.y * inverse_denominator;
    const float vz = environment.z * inverse_denominator;
    const float radial = environment.radius > 0.0f
                             ? environment.switch_factor * inverse_denominator *
                                   center_inverse_stddev[0] * inverse_neighbors
                             : 0.0f;
    deepmd::dpa1::fill_angular_basis<BasisDim>(environment.basis, vx, vy, vz,
                                               radial);
  }
  environment.pair_index =
      one_side ? neighbor_type : center_type * ntypes + neighbor_type;
  return environment;
}

template <int BasisDim>
__device__ __forceinline__ EdgeEnvironment<BasisDim> broadcast_environment(
    EdgeEnvironment<BasisDim> value, int source_lane, unsigned mask) {
  value.radial = __shfl_sync(mask, value.radial, source_lane);
#pragma unroll
  for (int k = 0; k < BasisDim; ++k) {
    value.basis[k] = __shfl_sync(mask, value.basis[k], source_lane);
  }
  value.switch_factor = __shfl_sync(mask, value.switch_factor, source_lane);
  value.gate_switch_factor =
      __shfl_sync(mask, value.gate_switch_factor, source_lane);
  value.gate_switch_gradient =
      __shfl_sync(mask, value.gate_switch_gradient, source_lane);
  value.x = __shfl_sync(mask, value.x, source_lane);
  value.y = __shfl_sync(mask, value.y, source_lane);
  value.z = __shfl_sync(mask, value.z, source_lane);
  value.radius = __shfl_sync(mask, value.radius, source_lane);
  value.pair_index = __shfl_sync(mask, value.pair_index, source_lane);
  value.neighbor_type = __shfl_sync(mask, value.neighbor_type, source_lane);
  return value;
}

__device__ __forceinline__ TableLocation broadcast_location(TableLocation value,
                                                            int source_lane,
                                                            unsigned mask) {
  value.index = __shfl_sync(mask, value.index, source_lane);
  value.coordinate = __shfl_sync(mask, value.coordinate, source_lane);
  value.extrapolation = __shfl_sync(mask, value.extrapolation, source_lane);
  value.inverse_step = __shfl_sync(mask, value.inverse_step, source_lane);
  return value;
}

// The C64 concat fold has no strip gate. Only the half-warp leader needs
// the radial environment for the force derivative. Its virial lanes also
// need the displacement, while all lanes read the same basis and interval.
template <bool Backward>
__device__ __forceinline__ void broadcast_concat_edge(
    EdgeEnvironment<4>& environment,
    TableLocation& location,
    int leader,
    unsigned mask) {
  location.index = __shfl_sync(mask, location.index, leader);
  location.coordinate = __shfl_sync(mask, location.coordinate, leader);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    environment.basis[k] = __shfl_sync(mask, environment.basis[k], leader);
  }
  if constexpr (Backward) {
    location.inverse_step = __shfl_sync(mask, location.inverse_step, leader);
    environment.x = __shfl_sync(mask, environment.x, leader);
    environment.y = __shfl_sync(mask, environment.y, leader);
    environment.z = __shfl_sync(mask, environment.z, leader);
  }
}

// Per-graph type slots (P2b.2). The scans that fold the type-pair gate
// loading read the type bitmap the prologue kernel wrote and map every node
// type to its slot -- the present types in increasing order, a function of
// the bitmap alone, so every warp of a launch agrees on it without a host
// readback (the launch sequence stays fixed for CUDA-graph replay).
//
// A scan of ``Slots`` slots serves a system whose type count falls in its
// bracket: one slot is the folded scan of a single-type system, four and
// eight the slotted scans of two-to-four and five-to-eight types (AgI-H2O's
// four and TaNbWMoV's five fall in them). A wider system keeps the pairwise
// per-edge lookup.
struct TypeSlots {
  /// Types present in the graph (the bitmap's popcount, which can exceed
  /// ``Slots``; such a system is not served by this scan).
  int count;
  /// Byte ``s`` holds the node type of slot ``s``.
  unsigned types;
};

template <int Slots>
__device__ __forceinline__ TypeSlots load_type_slots(
    const unsigned int* present) {
  TypeSlots slots = {0, 0u};
  for (unsigned bits = __ldg(present); bits != 0u; bits &= bits - 1u) {
    const unsigned type = __ffs(bits) - 1u;
    if (slots.count < Slots) {
      slots.types |= type << (8 * slots.count);
    }
    ++slots.count;
  }
  return slots;
}

/// Whether a scan of ``Slots`` slots serves a system whose bitmap holds
/// ``count`` types. Exactly one bracket serves every count, and the pairwise
/// scan (no slots) covers the rest.
template <int Slots>
__device__ __forceinline__ bool slots_serve(int count) {
  if constexpr (Slots == 1) {
    return count == 1;
  } else if constexpr (Slots == 4) {
    return count >= 2 && count <= 4;
  } else {
    static_assert(Slots == 8, "gate slots come in one, four, or eight");
    return count >= 5 && count <= 8;
  }
}

/// Slot of ``type``, a node type of the system served by ``slots``: the
/// number of slot types below it (its own slot, because they are sorted).
template <int Slots>
__device__ __forceinline__ int slot_of_type(const TypeSlots& slots, int type) {
  int slot = 0;
#pragma unroll
  for (int index = 1; index < Slots; ++index) {
    if (index < slots.count) {
      slot += type >= static_cast<int>((slots.types >> (8 * index)) & 0xFFu);
    }
  }
  return slot;
}

/// Whether the folded / slotted family serves a graph whose bitmap holds
/// ``count`` types: the pairwise scan retires in that case, so exactly one
/// scan of the family walks the graph whatever its types turn out to be.
__device__ __forceinline__ bool slot_family_serves(int count) {
  return count >= 1 && count <= 8;
}

/// Read ``cache[slot][group]`` for a runtime ``slot`` through an unrolled
/// select, so the cached gate rows stay in registers -- a runtime-indexed
/// register array would spill to local memory and cost more than the
/// per-edge lookup it replaces.
template <int Slots, int Groups>
__device__ __forceinline__ float cached_gate(
    const float (&cache)[Slots > 0 ? Slots : 1][Groups], int slot, int group) {
  float value = 0.0f;
#pragma unroll
  for (int index = 0; index < Slots; ++index) {
    if (index == slot) {
      value = cache[index][group];
    }
  }
  return value;
}

/// Request the 128-byte lines that hold ``count`` floats from ``base`` into
/// L2 (P2b.3), dealing the lines to ``width`` lanes from ``lane``. An empty
/// range requests nothing; a cache hint cannot change a result.
__device__ __forceinline__ void prefetch_lines_l2(const float* base,
                                                  long count,
                                                  int lane,
                                                  int width) {
  if (count <= 0) {
    return;
  }
  const auto first =
      reinterpret_cast<std::uintptr_t>(base) & ~std::uintptr_t{127};
  const auto last = reinterpret_cast<std::uintptr_t>(base + count - 1);
  const long lines = static_cast<long>((last - first) / 128) + 1;
  for (long line = lane; line < lines; line += width) {
    const auto address = first + line * 128ull;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
  }
}

// The gate row a scan of ``Slots`` slots caches for slot ``slot``: the
// type-pair row of the row's center type and the slot's type, or the slot's
// own row for a one-sided gate.
template <int Slots>
__device__ __forceinline__ long slot_gate_pair(const TypeSlots& slots,
                                               int slot,
                                               int center_type,
                                               int ntypes,
                                               bool one_side) {
  const int slot_type =
      static_cast<int>((slots.types >> (8 * slot)) & 0xFFu);
  return one_side ? static_cast<long>(slot_type)
                  : static_cast<long>(center_type) * ntypes + slot_type;
}

// The per-edge energy gradient g_e = dE/dr_e in device memory layout free
// form. Both epilogues (the legacy HBM store and the fixed-point force fold)
// consume the identical arithmetic sequence, so the legacy edge_gradient
// tensor and the folded int64 force stay consistent edge by edge.
template <int BasisDim>
__device__ __forceinline__ void edge_gradient_components(
    const EdgeEnvironment<BasisDim>& environment,
    const float (&partial_basis)[BasisDim],
    float partial_radial,
    float partial_switch,
    float inverse_neighbors,
    float inverse_stddev0,
    float inverse_stddev1,
    float inverse_stddev2,
    float inverse_stddev3,
    float rcut,
    float rcut_smooth,
    float protection,
    float& output_x,
    float& output_y,
    float& output_z) {
  const float inverse_denominator =
      __fdividef(1.0f, environment.radius + protection);
  const float inverse_length =
      environment.radius > 0.0f ? __fdividef(1.0f, environment.radius) : 0.0f;
  const float switch_gradient =
      switch_derivative(environment.radius, rcut_smooth, rcut);
  const float gradient_radial =
      (partial_basis[0] * inverse_neighbors + partial_radial) * inverse_stddev0;
  const float gradient_x =
      partial_basis[1] * inverse_neighbors * inverse_stddev1;
  const float gradient_y =
      partial_basis[2] * inverse_neighbors * inverse_stddev2;
  const float gradient_z =
      partial_basis[3] * inverse_neighbors * inverse_stddev3;
  const float directional = gradient_x * environment.x +
                            gradient_y * environment.y +
                            gradient_z * environment.z;
  const float coefficient =
      (gradient_radial * inverse_denominator *
           (switch_gradient - environment.switch_factor * inverse_denominator) +
       directional * inverse_denominator * inverse_denominator *
           (switch_gradient -
            2.0f * environment.switch_factor * inverse_denominator) +
       partial_switch * environment.gate_switch_gradient) *
      inverse_length;
  const float vector_scale =
      environment.switch_factor * inverse_denominator * inverse_denominator;
  output_x = coefficient * environment.x + vector_scale * gradient_x;
  output_y = coefficient * environment.y + vector_scale * gradient_y;
  output_z = coefficient * environment.z + vector_scale * gradient_z;
  if constexpr (BasisDim > 4) {
    deepmd::dpa1::add_angular_edge_gradient<BasisDim>(
        partial_basis, inverse_neighbors, environment.x, environment.y,
        environment.z, environment.radius, inverse_denominator, inverse_stddev0,
        environment.switch_factor, switch_gradient, output_x, output_y,
        output_z);
  }
}

template <int BasisDim>
__device__ __forceinline__ void store_edge_gradient(
    long edge,
    const EdgeEnvironment<BasisDim>& environment,
    const float (&partial_basis)[BasisDim],
    float partial_radial,
    float partial_switch,
    float inverse_neighbors,
    float inverse_stddev0,
    float inverse_stddev1,
    float inverse_stddev2,
    float inverse_stddev3,
    float rcut,
    float rcut_smooth,
    float protection,
    float* edge_gradient) {
  float output_x;
  float output_y;
  float output_z;
  edge_gradient_components<BasisDim>(
      environment, partial_basis, partial_radial, partial_switch,
      inverse_neighbors, inverse_stddev0, inverse_stddev1, inverse_stddev2,
      inverse_stddev3, rcut, rcut_smooth, protection, output_x, output_y,
      output_z);
  edge_gradient[edge * 3 + 0] = output_x;
  edge_gradient[edge * 3 + 1] = output_y;
  edge_gradient[edge * 3 + 2] = output_z;
}

// One fixed-point word of a force or virial contribution. A magnitude that
// reaches the 2^30 guard limit (or a non-finite input) refuses to convert and
// flags the node's guard word through the caller, mirroring the DPA4C rule
// that a contribution above 2^30 sets the range word.
__device__ __forceinline__ long long force_fixed_word(float value,
                                                      bool& guarded) {
  if (!(fabsf(value) < kForceGuardLimit)) {
    guarded = true;
    return 0LL;
  }
  return __float2ll_rn(value * kForceFixedScale);
}

// Fold one edge gradient into the fixed-point accumulators. The destination
// half accumulates in the caller's registers (the row's warp is the edge's
// unique destination writer, so its register sum is deterministic) while the
// source half, which any row may hit, uses one integer atomic per component;
// integer addition is associative, so the total is arrival-order free and the
// force is bitwise reproducible. The nine source-attributed virial terms
// -g (x) r spread one component per lane of the (half-)warp and use integer
// atomics on the source node, preserving the dense and graph-route convention.
template <bool HalfWarp, int BasisDim>
__device__ __forceinline__ void fold_edge_force(
    long global_node,
    long source_node,
    float gradient_x,
    float gradient_y,
    float gradient_z,
    const EdgeEnvironment<BasisDim>& environment,
    unsigned mask,
    int leader,
    int lane,
    long long& destination_x,
    long long& destination_y,
    long long& destination_z,
    long long* force_fixed,
    long long* node_virial_fixed) {
  const float gx = __shfl_sync(mask, gradient_x, leader);
  const float gy = __shfl_sync(mask, gradient_y, leader);
  const float gz = __shfl_sync(mask, gradient_z, leader);
  const int half_lane = HalfWarp ? (lane & 15) : lane;
  if (half_lane == 0) {
    bool guarded = false;
    const long long wx = force_fixed_word(gradient_x, guarded);
    const long long wy = force_fixed_word(gradient_y, guarded);
    const long long wz = force_fixed_word(gradient_z, guarded);
    destination_x += wx;
    destination_y += wy;
    destination_z += wz;
    if (guarded) {
      // The unsigned-word atomic (the CSR builder's pattern) carries the
      // two's-complement bits exactly; the counter only needs to become
      // non-zero.
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + global_node * kForceWords + 3),
                1ULL);
    } else {
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 0),
                static_cast<unsigned long long>(-wx));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 1),
                static_cast<unsigned long long>(-wy));
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 2),
                static_cast<unsigned long long>(-wz));
    }
  }
  if (half_lane < 9) {
    const int component = half_lane % 3;
    const int direction = half_lane / 3;
    const float g = direction == 0
                        ? gx
                        : (direction == 1 ? gy : gz);
    const float r = component == 0
                        ? environment.x
                        : (component == 1 ? environment.y : environment.z);
    bool guarded = false;
    const long long word = force_fixed_word(-g * r, guarded);
    if (guarded) {
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    force_fixed + source_node * kForceWords + 3),
                1ULL);
    } else {
      atomicAdd(reinterpret_cast<unsigned long long*>(
                    node_virial_fixed + source_node * 9 + half_lane),
                static_cast<unsigned long long>(word));
    }
  }
}

template <int Width>
struct ChannelPolicy {
  static constexpr bool use_half_warp = Width >= 16 && Width <= 64;
  static constexpr int accumulation_groups =
      use_half_warp ? Width / 16 : (Width + 31) / 32;
  static constexpr int gradient_groups = (Width + 31) / 32;
};

template <bool Canonical, typename index_t>
__device__ __forceinline__ long edge_at_csr_position(
    long position, const index_t* destination_order) {
  if constexpr (Canonical) {
    return position;
  }
  return static_cast<long>(destination_order[position]);
}

template <bool Masked>
__device__ __forceinline__ bool edge_is_active(long edge,
                                               const bool* edge_mask) {
  if constexpr (Masked) {
    return edge_mask[edge];
  }
  return true;
}

// Stage the first ``axis`` moment columns of one warp's row in the warp's
// slice of the launch's dynamic shared memory (P3.1). The descriptor
// epilogue contracts every channel against these columns; reading them
// through a shuffle bound the contraction to the thirty-two lanes (sixteen
// for the half-warp widths, whose first group holds the low channels), which
// capped ``axis_neuron`` at sixteen. The staging sheet lifts the cap: a
// channel lives wherever its group put it, and the sheet hands it to every
// lane. The staged words are exactly the register (forward) or global
// (backward) sums the shuffle moved, so the contraction keeps its bits.
__device__ __forceinline__ float* warp_axis_stage(float* base,
                                                  int warp,
                                                  int BasisDim,
                                                  int axis) {
  return base + static_cast<long>(warp) * BasisDim * axis;
}

// Forward staging: each lane of the row's leader warp holds the final sums
// of the channels its groups own (the low half for the half-warp widths,
// whose halves reduced with the xor fold), so it writes those channels of
// the sheet and a warp barrier publishes them.
template <int Width, int BasisDim, int kGroups>
__device__ __forceinline__ void stage_forward_axis(
    const float (&accumulator)[BasisDim][kGroups],
    float* stage,
    int lane,
    int axis) {
  constexpr int kLaneChannels =
      ChannelPolicy<Width>::use_half_warp ? 16 : 32;
  if (lane < kLaneChannels) {
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
      const int channel = group * kLaneChannels + lane;
      if (channel < axis) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          stage[k * axis + channel] = accumulator[k][group];
        }
      }
    }
  }
  __syncwarp();
}

// Backward staging: the moment tensor is in global memory; the lanes pull
// the first ``axis`` columns of the row into the sheet in one pass.
template <int BasisDim>
__device__ __forceinline__ void stage_backward_axis(
    const float* __restrict__ moment_row,
    float* stage,
    int lane,
    int axis,
    int width) {
  for (int channel = lane; channel < axis; channel += kWarpSize) {
#pragma unroll
    for (int k = 0; k < BasisDim; ++k) {
      stage[k * axis + channel] =
          __ldg(moment_row + k * width + channel);
    }
  }
  __syncwarp();
}

template <int Width,
          int BasisDim,
          bool Canonical,
          bool Masked,
          typename index_t,
          int MinimumBlocks,
          int RowSplit = 1,
          int GateSlots = 0,
          bool SmallTable = false,
          bool Concat = false>
__global__
__launch_bounds__(kThreads, MinimumBlocks) void compressed_forward_kernel(
    long node_count,
    int ntypes,
    bool one_side,
    bool apumd,
    bool smooth,
    int axis,
    bool concatenate_type_embedding,
    bool write_rotation,
    int type_embedding_dim,
    float rcut,
    float rcut_smooth,
    float protection,
    float inverse_neighbors,
    float lower,
    float upper,
    float table_max,
    float stride0,
    float stride1,
    const float* __restrict__ edge_vec,
    const index_t* __restrict__ edge_index,
    const bool* __restrict__ edge_mask,
    const index_t* __restrict__ destination_order,
    const long* __restrict__ destination_row_ptr,
    const long* __restrict__ atype,
    const float* __restrict__ type_embedding,
    const float* __restrict__ average,
    const float* __restrict__ inverse_stddev,
    const float* __restrict__ table,
    const uint4* __restrict__ small_table,
    const float* __restrict__ gate_table,
    const float* __restrict__ degree_gain_raw,
    float* __restrict__ descriptor,
    float* __restrict__ rotation,
    float* __restrict__ moment,
    long node_begin,
    const unsigned int* __restrict__ type_present,
    bool prefetch_bonds,
    const float* __restrict__ pad_moment,
    float neighbor_slots,
    ConcatGrid concat) {
  static_assert(!Concat || (Canonical && !Masked && !SmallTable &&
                            GateSlots == 0 && BasisDim == 4));
  constexpr unsigned kWarpMask = 0xffffffffu;
  constexpr int kGroups = ChannelPolicy<Width>::accumulation_groups;
  static_assert(RowSplit == 1 || ChannelPolicy<Width>::use_half_warp,
                "row splitting serves the half-warp widths");
  static_assert(
      RowSplit < 8 ||
          sizeof(float) * RowSplit * 32 * BasisDim *
                  ChannelPolicy<Width>::accumulation_groups <=
              32 * 1024,
      "the eight-warp split merge sheet must stay within a small static "
      "allocation");
  static_assert(GateSlots == 0 || GateSlots == 1 || GateSlots == 4 ||
                    GateSlots == 8,
                "gate slots come in none, one, four, or eight");
  // Folded / slotted gate loading (P2b.2): a candidate scan picks itself on
  // the device, as the DPA4C retire_unless selection does. The bitmap is
  // uniform across the launch, so a candidate the system's type count does
  // not serve retires whole -- every block, with all its barriers -- and the
  // launch sequence stays fixed for CUDA-graph replay. The pairwise scan is
  // the family's fallback and retires when a slot bracket serves, so exactly
  // one scan of the family runs.
  [[maybe_unused]] TypeSlots gate_slots = {0, 0u};
  if constexpr (GateSlots > 0) {
    if (type_present == nullptr) {
      return;
    }
    gate_slots = load_type_slots<GateSlots>(type_present);
    if (!slots_serve<GateSlots>(gate_slots.count)) {
      return;
    }
  } else {
    if (type_present != nullptr &&
        slot_family_serves(__popc(__ldg(type_present)))) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x / kWarpSize;
  // P3.1: the descriptor epilogue's staging sheet for the first M_2 moment
  // columns, one BasisDim * axis slice per warp of the launch.
  extern __shared__ float axis_stage[];
  // Row splitting (P2.3): ``RowSplit`` warps share one destination row,
  // each taking every RowSplit-th edge of its half's alternating sequence,
  // which shortens the row scan of a small system that leaves the device
  // partly idle. The per-split register partials merge in shared memory in
  // ascending split order, so the moment is a fixed reorder of the
  // single-warp sums -- deterministic for a launch configuration, like the
  // fixed-point force. RowSplit of one keeps the register path and the bits
  // of the unsplit kernel.
  const long node =
      (static_cast<long>(blockIdx.x) * warps_per_block + warp) / RowSplit;
  // Padding warps past the row axis must still reach the shared-memory
  // barriers of the split merge, so they walk the last row and drop their
  // results instead of returning early (RowSplit of one keeps the early
  // return, and the bits, of the unsplit kernel).
  const bool row_active = node < node_count;
  const long row = row_active ? node : node_count - 1;
  const int split = warp % RowSplit;
  // The row's slot within its block (never straddles a block boundary
  // because the launch keeps whole rows per block) and the sheet bound: the
  // tuning offers 128- or 256-thread blocks, so at most kThreads warps hold
  // at most this many rows.
  constexpr int kMaxBlockRows = RowSplit > 1 ? kThreads / 32 / RowSplit : 1;
  const int row_slot = (warp % warps_per_block) / RowSplit;
  const bool row_leader = RowSplit == 1 || split == 0;
  if (!row_active && RowSplit == 1) {
    return;
  }
  // Rows are tile-local for a fused tiled caller; source lookups through
  // edge_index address the system-wide type table with absolute node ids.
  const long global_node = node_begin + row;

  float accumulator[BasisDim][kGroups] = {};
  int center_type = lane == 0 ? static_cast<int>(atype[global_node]) : 0;
  center_type = __shfl_sync(kWarpMask, center_type, 0);
  const long begin = destination_row_ptr[row];
  const long end = destination_row_ptr[row + 1];
  if constexpr (Canonical) {
    // L2 prefetch of the row's bond vectors (P2b.3): a canonical graph's
    // destination rows are contiguous spans of the edge axis, and a launch
    // whose edge storage exceeds the device's L2 streams them -- requesting
    // the row's lines ahead of the walk overlaps the fetch with the scan.
    // The row's split warps divide the lines; a cache hint cannot change a
    // result.
    if (prefetch_bonds) {
      prefetch_lines_l2(edge_vec + 3 * begin, 3 * (end - begin),
                        split * kWarpSize + lane, RowSplit * kWarpSize);
    }
  }

  if constexpr (ChannelPolicy<Width>::use_half_warp) {
    constexpr bool kConcat64 = Concat && Width == 64;
    const int half = lane >> 4;
    const int half_lane = lane & 15;
    const int leader = half * 16;
    const unsigned half_mask = half == 0 ? 0x0000ffffu : 0xffff0000u;
    // The gate rows of the present types, cached once per row (P2b.2): each
    // lane holds its own channel of every slot's row, and the per-edge
    // type-pair lookup becomes a register read of the edge's slot. The
    // cached words are the same values the pairwise scan loads per edge and
    // feed the same arithmetic, so the scan's outputs keep the bits of the
    // pairwise path.
    float gate_cache[GateSlots > 0 ? GateSlots : 1][kGroups];
    if constexpr (GateSlots > 0) {
      for (int slot = 0; slot < GateSlots; ++slot) {
        if (slot < gate_slots.count) {
          const long pair =
              slot_gate_pair<GateSlots>(gate_slots, slot, center_type, ntypes,
                                        one_side);
#pragma unroll
          for (int group = 0; group < kGroups; ++group) {
            gate_cache[slot][group] =
                __ldg(gate_table + pair * Width + (group * 16 + half_lane));
          }
        }
      }
    }
    // Read four adjacent channels per lane. Input views with a nonzero
    // storage offset can be contiguous yet not float4-aligned.
    // When a concat table has a second layout, the otherwise unused
    // gate pointer carries that layout on both passes.
    const bool interleaved = kConcat64 && gate_table != nullptr;
    const bool packed =
        kVoltaBatch && kConcat64 && RowSplit == 1 &&
        (interleaved ||
         reinterpret_cast<std::uintptr_t>(table) % alignof(float4) == 0);
    if constexpr (kVoltaBatch && kConcat64 && RowSplit == 1) {
      if (packed) {
        const float* coefficients = interleaved ? gate_table : table;
        const int word =
            interleaved ? half_lane : (half_lane & 3) * 4 + (half_lane >> 2);
        for (long tile = begin; tile < end; tile += 32) {
          const long edge = tile + 2 * half_lane + half;
          EdgeEnvironment<4> local{};
          TableLocation interval{};
          if (edge < end) {
            local = load_environment<4>(edge, center_type, ntypes, one_side,
                                        false, rcut, rcut_smooth, protection,
                                        inverse_neighbors, edge_vec, edge_index,
                                        atype, average, inverse_stddev);
            interval = locate_embedding<true>(
                local.radial, local.neighbor_type, ntypes, local.pair_index,
                concat, lower, upper, table_max, stride0, stride1);
          }
          // The even and odd halves keep their original edge order.
          const long remaining = end - tile;
          const int count = remaining >= 32
                                ? 16
                                : (static_cast<int>(remaining) + 1 - half) / 2;
#pragma unroll 1
          for (int slot = 0; slot < count; ++slot) {
            EdgeEnvironment<4> env = local;
            TableLocation loc = interval;
            broadcast_concat_edge<false>(env, loc, leader + slot, half_mask);
            const float4 v = evaluate_concat64_forward(coefficients, loc, word);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float b = env.basis[k];
              accumulator[k][0] = fmaf(b, v.x, accumulator[k][0]);
              accumulator[k][1] = fmaf(b, v.y, accumulator[k][1]);
              accumulator[k][2] = fmaf(b, v.z, accumulator[k][2]);
              accumulator[k][3] = fmaf(b, v.w, accumulator[k][3]);
            }
          }
        }
        // Interleaved words already hold all four outputs in lane order.
        if (!interleaved) {
          // Exchange channel bits with register bits once per row, before
          // the common half-warp merge and Gram epilogue.
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            auto& a = accumulator[k];
            transpose_concat_pair<1>(a[0], a[1], lane);
            transpose_concat_pair<1>(a[2], a[3], lane);
            transpose_concat_pair<2>(a[0], a[2], lane);
            transpose_concat_pair<2>(a[1], a[3], lane);
          }
        }
      }
    }
    for (long position = packed ? end : begin + 2 * split + half;
         position < end; position += 2 * RowSplit) {
      const long edge =
          edge_at_csr_position<Canonical>(position, destination_order);
      if (!edge_is_active<Masked>(edge, edge_mask)) {
        continue;
      }
      EdgeEnvironment<BasisDim> environment{};
      TableLocation location{};
      if (half_lane == 0) {
        environment = load_environment<BasisDim>(
            edge, center_type, ntypes, one_side, !kConcat64 && apumd, rcut,
            rcut_smooth, protection, inverse_neighbors, edge_vec, edge_index,
            atype, average, inverse_stddev);
        location = locate_embedding<Concat>(
            environment.radial, environment.neighbor_type, ntypes,
            environment.pair_index, concat, lower, upper, table_max, stride0,
            stride1);
      }
      if constexpr (kConcat64) {
        broadcast_concat_edge<false>(environment, location, leader, half_mask);
      } else {
        environment =
            broadcast_environment<BasisDim>(environment, leader, half_mask);
        location = broadcast_location(location, leader, half_mask);
      }
      // The edge's slot is a property of the edge, not of a channel group;
      // reading it through an unrolled select keeps the cached rows in
      // registers (a runtime-indexed array would spill them to local
      // memory, which costs more than the lookup it saves).
      [[maybe_unused]] const int gate_slot =
          GateSlots > 0
              ? slot_of_type<GateSlots>(gate_slots,
                                        environment.neighbor_type)
              : 0;
#pragma unroll
      for (int group = 0; group < kGroups; ++group) {
        const int channel = group * 16 + half_lane;
        // S1: the table format is a template parameter, so the legacy
        // instantiation compiles exactly the production arithmetic and the
        // small instantiation pays only its own loads.
        const float table_value =
            Concat ? evaluate_concat<false>(table, location, channel, Width).x
                   : (SmallTable ? evaluate_small_forward(small_table, location,
                                                          channel, Width)
                                 : evaluate_table_forward(table, location,
                                                          channel, Width));
        float gate;
        if constexpr (Concat) {
          gate = 0.0f;
        } else if constexpr (GateSlots > 0) {
          gate = cached_gate<GateSlots>(gate_cache, gate_slot, group);
        } else {
          gate = __ldg(gate_table +
                       static_cast<long>(environment.pair_index) * Width +
                       channel);
        }
        // P3.3: the -1 sentinel of an excluded pair. Only the smooth arm
        // needs the explicit test -- without the switch scaling 1 + gate
        // is exactly zero for the sentinel, so the plain product already
        // vanishes and the production (smooth = 0) scan keeps the exact
        // arithmetic of the pre-sentinel kernel.
        const float embedding =
            !kConcat64 && smooth
                ? (gate == kExcludedGate
                       ? 0.0f
                       : table_value *
                             (1.0f + gate * environment.gate_switch_factor))
                : table_value * (1.0f + gate);
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          accumulator[k][group] =
              fmaf(environment.basis[k], embedding, accumulator[k][group]);
        }
      }
    }
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
#pragma unroll
      for (int k = 0; k < BasisDim; ++k) {
        accumulator[k][group] +=
            __shfl_xor_sync(kWarpMask, accumulator[k][group], 16);
      }
    }
    if constexpr (RowSplit > 1) {
      // Merge the splits' partial moments in ascending split order through
      // shared memory; the leader warp keeps the row totals. A block holds
      // several rows when it holds several warps, so the sheet is indexed by
      // the row's slot within the block as well -- every row's splits merge
      // from slots no other row of the block touches.
      __shared__ float split_sums[kMaxBlockRows][RowSplit][32]
                                 [BasisDim * kGroups];
#pragma unroll
      for (int k = 0; k < BasisDim; ++k) {
#pragma unroll
        for (int group = 0; group < kGroups; ++group) {
          split_sums[row_slot][split][lane][k * kGroups + group] =
              accumulator[k][group];
        }
      }
      __syncthreads();
#pragma unroll
      for (int other = 1; other < RowSplit; ++other) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
#pragma unroll
          for (int group = 0; group < kGroups; ++group) {
            accumulator[k][group] +=
                split_sums[row_slot][other][lane][k * kGroups + group];
          }
        }
      }
      __syncthreads();
    }
  } else {
    // Gate rows of the present types, cached once per row (P2b.2), as in
    // the half-warp path; each lane holds its own channel of every slot.
    float gate_cache[GateSlots > 0 ? GateSlots : 1][kGroups];
    if constexpr (GateSlots > 0) {
      for (int slot = 0; slot < GateSlots; ++slot) {
        if (slot < gate_slots.count) {
          const long pair =
              slot_gate_pair<GateSlots>(gate_slots, slot, center_type, ntypes,
                                        one_side);
#pragma unroll
          for (int group = 0; group < kGroups; ++group) {
            gate_cache[slot][group] =
                __ldg(gate_table + pair * Width + (group * 32 + lane));
          }
        }
      }
    }
    for (long position = begin + split; position < end; position += RowSplit) {
      const long edge =
          edge_at_csr_position<Canonical>(position, destination_order);
      if (!edge_is_active<Masked>(edge, edge_mask)) {
        continue;
      }
      EdgeEnvironment<BasisDim> environment{};
      TableLocation location{};
      if (lane == 0) {
        environment = load_environment<BasisDim>(
            edge, center_type, ntypes, one_side, apumd, rcut, rcut_smooth,
            protection,
            inverse_neighbors, edge_vec, edge_index, atype, average,
            inverse_stddev);
        location = locate_embedding<Concat>(
            environment.radial, environment.neighbor_type, ntypes,
            environment.pair_index, concat, lower, upper, table_max, stride0,
            stride1);
      }
      environment = broadcast_environment<BasisDim>(environment, 0, kWarpMask);
      location = broadcast_location(location, 0, kWarpMask);
      // As in the half-warp path: the slot belongs to the edge, and the
      // cached rows are read through an unrolled select to stay in
      // registers.
      [[maybe_unused]] const int gate_slot =
          GateSlots > 0
              ? slot_of_type<GateSlots>(gate_slots,
                                        environment.neighbor_type)
              : 0;
#pragma unroll
      for (int group = 0; group < kGroups; ++group) {
        const int channel = group * 32 + lane;
        if (channel < Width) {
          const float table_value =
              Concat ? evaluate_concat<false>(table, location, channel, Width).x
                     : (SmallTable ? evaluate_small_forward(
                                         small_table, location, channel, Width)
                                   : evaluate_table_forward(table, location,
                                                            channel, Width));
          float gate;
          if constexpr (Concat) {
            gate = 0.0f;
          } else if constexpr (GateSlots > 0) {
            gate = cached_gate<GateSlots>(gate_cache, gate_slot, group);
          } else {
            gate = __ldg(
                gate_table +
                static_cast<long>(environment.pair_index) * Width + channel);
          }
          const float embedding =
              smooth
                  ? (gate == kExcludedGate
                         ? 0.0f
                         : table_value *
                               (1.0f + gate * environment.gate_switch_factor))
                  : table_value * (1.0f + gate);
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            accumulator[k][group] =
                fmaf(environment.basis[k], embedding, accumulator[k][group]);
          }
        }
      }
    }
    if constexpr (RowSplit > 1) {
      __shared__ float split_sums[kMaxBlockRows][RowSplit][32]
                                 [BasisDim * kGroups];
#pragma unroll
      for (int k = 0; k < BasisDim; ++k) {
#pragma unroll
        for (int group = 0; group < kGroups; ++group) {
          split_sums[row_slot][split][lane][k * kGroups + group] =
              accumulator[k][group];
        }
      }
      __syncthreads();
#pragma unroll
      for (int other = 1; other < RowSplit; ++other) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
#pragma unroll
          for (int group = 0; group < kGroups; ++group) {
            accumulator[k][group] +=
                split_sums[row_slot][other][lane][k * kGroups + group];
          }
        }
      }
      __syncthreads();
    }
  }
  // The empty neighbor slots of the TF backend: every slot of the row
  // beyond its edges adds the center type's row. One addend per row
  // whatever the split -- the merge above left the whole row sum in every
  // split, and only the leader goes on -- and before the stored moment
  // and the descriptor epilogue read the accumulators, so both carry it.
  if constexpr (Canonical && !Masked) {
    if (pad_moment != nullptr) {
      const float empty_slots =
          neighbor_slots - static_cast<float>(end - begin);
      const float* pad_row =
          pad_moment + static_cast<long>(center_type) * BasisDim * Width;
      if constexpr (ChannelPolicy<Width>::use_half_warp) {
        if (lane < 16) {
#pragma unroll
          for (int group = 0; group < kGroups; ++group) {
            const int channel = group * 16 + lane;
#pragma unroll
            for (int k = 0; k < BasisDim; ++k) {
              accumulator[k][group] =
                  fmaf(empty_slots, pad_row[k * Width + channel],
                       accumulator[k][group]);
            }
          }
        }
      } else {
#pragma unroll
        for (int group = 0; group < kGroups; ++group) {
          const int channel = group * 32 + lane;
          if (channel < Width) {
#pragma unroll
            for (int k = 0; k < BasisDim; ++k) {
              accumulator[k][group] =
                  fmaf(empty_slots, pad_row[k * Width + channel],
                       accumulator[k][group]);
            }
          }
        }
      }
    }
  }
  if (!row_leader || !row_active) {
    return;
  }

  const long moment_base = row * BasisDim * Width;
  if constexpr (ChannelPolicy<Width>::use_half_warp) {
    if (lane < 16) {
#pragma unroll
      for (int group = 0; group < kGroups; ++group) {
        const int channel = group * 16 + lane;
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          moment[moment_base + k * Width + channel] = accumulator[k][group];
        }
      }
    }
  } else {
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
      const int channel = group * 32 + lane;
      if (channel < Width) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          moment[moment_base + k * Width + channel] = accumulator[k][group];
        }
      }
    }
  }

  const int output_dim =
      Width * axis + (concatenate_type_embedding ? type_embedding_dim : 0);
  float* output = descriptor + row * output_dim;
  // P3.1: an axis above the shuffle's lane reach stages the first M_2
  // moment columns in the warp's shared slice (see stage_forward_axis);
  // the production axes keep the lane shuffle of the original epilogue,
  // bit for bit -- the staging is a capability for the wider axes, not a
  // cost the narrow ones should pay.
  const bool staged_axis = axis > 16;
  if (staged_axis) {
    stage_forward_axis<Width, BasisDim, kGroups>(
        accumulator, warp_axis_stage(axis_stage, warp, BasisDim, axis), lane,
        axis);
  }
  if constexpr (ChannelPolicy<Width>::use_half_warp) {
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
      const int channel = group * 16 + (lane & 15);
      for (int axis_channel = 0; axis_channel < axis; ++axis_channel) {
        float value = 0.0f;
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          const int paired_channel = (channel + axis_channel) % Width;
          float axis_value =
              staged_axis
                  ? axis_stage[warp * BasisDim * axis + k * axis +
                               axis_channel]
                  : __shfl_sync(kWarpMask, accumulator[k][0], axis_channel);
          if (apumd) {
            axis_value = 0.0f;
#pragma unroll
            for (int paired_group = 0; paired_group < kGroups;
                 ++paired_group) {
              const float candidate =
                  __shfl_sync(kWarpMask, accumulator[k][paired_group],
                              paired_channel % 16);
              if (paired_channel / 16 == paired_group) {
                axis_value = candidate;
              }
            }
          }
          const float weight =
              BasisDim == 4 ? 1.0f
                            : deepmd::dpa1::degree_weight(k, degree_gain_raw);
          value = fmaf(accumulator[k][group] * weight, axis_value, value);
        }
        if (lane < 16) {
          output[channel * axis + axis_channel] = value;
        }
      }
      if (write_rotation && lane < 16) {
        float* rotation_row = rotation + (row * Width + channel) * 3;
        rotation_row[0] = accumulator[1][group];
        rotation_row[1] = accumulator[2][group];
        rotation_row[2] = accumulator[3][group];
      }
    }
  } else {
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
      const int channel = group * 32 + lane;
      for (int axis_channel = 0; axis_channel < axis; ++axis_channel) {
        float value = 0.0f;
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          const int paired_channel = (channel + axis_channel) % Width;
          float axis_value =
              staged_axis
                  ? axis_stage[warp * BasisDim * axis + k * axis +
                               axis_channel]
                  : __shfl_sync(kWarpMask, accumulator[k][0], axis_channel);
          if (apumd) {
            axis_value = 0.0f;
#pragma unroll
            for (int paired_group = 0; paired_group < kGroups;
                 ++paired_group) {
              const float candidate =
                  __shfl_sync(kWarpMask, accumulator[k][paired_group],
                              paired_channel % 32);
              if (paired_channel / 32 == paired_group) {
                axis_value = candidate;
              }
            }
          }
          const float weight =
              BasisDim == 4 ? 1.0f
                            : deepmd::dpa1::degree_weight(k, degree_gain_raw);
          value = fmaf(accumulator[k][group] * weight, axis_value, value);
        }
        if (channel < Width) {
          output[channel * axis + axis_channel] = value;
        }
      }
      if (write_rotation && channel < Width) {
        float* rotation_row = rotation + (row * Width + channel) * 3;
        rotation_row[0] = accumulator[1][group];
        rotation_row[1] = accumulator[2][group];
        rotation_row[2] = accumulator[3][group];
      }
    }
  }
  if (concatenate_type_embedding) {
    for (int channel = lane; channel < type_embedding_dim; channel += 32) {
      output[Width * axis + channel] =
          type_embedding[static_cast<long>(center_type) * type_embedding_dim +
                         channel];
    }
  }
}

template <int Width,
          int BasisDim,
          bool Canonical,
          bool Masked,
          typename index_t,
          int MinimumBlocks,
          bool FoldForce = false,
          int RowSplit = 1,
          int GateSlots = 0,
          bool SmallTable = false,
          bool Concat = false>
// The batched C64 contraction keeps an environment per lane. Its
// occupancy variant targets three blocks so the table reads can stay
// in registers on Volta. The other launch families keep their policy.
__global__
__launch_bounds__(kThreads, (kVoltaBatchFold<Concat, Width, FoldForce, RowSplit> && MinimumBlocks == 4 ? 3 : MinimumBlocks)) void compressed_backward_kernel(
    long node_count,
    long edge_count,
    int ntypes,
    bool one_side,
    bool apumd,
    bool smooth,
    int axis,
    int descriptor_stride,
    float rcut,
    float rcut_smooth,
    float protection,
    float inverse_neighbors,
    float lower,
    float upper,
    float table_max,
    float stride0,
    float stride1,
    const float* __restrict__ descriptor_gradient,
    const float* __restrict__ rotation_gradient,
    const float* __restrict__ moment,
    const float* __restrict__ edge_vec,
    const index_t* __restrict__ edge_index,
    const bool* __restrict__ edge_mask,
    const index_t* __restrict__ destination_order,
    const long* __restrict__ destination_row_ptr,
    const long* __restrict__ atype,
    const float* __restrict__ average,
    const float* __restrict__ inverse_stddev,
    const float* __restrict__ table,
    const uint4* __restrict__ small_table,
    const float* __restrict__ gate_table,
    const float* __restrict__ degree_gain_raw,
    float* __restrict__ edge_gradient,
    long node_begin,
    long long* __restrict__ force_fixed,
    long long* __restrict__ node_virial_fixed,
    const unsigned int* __restrict__ type_present,
    bool prefetch_bonds,
    ConcatGrid concat) {
  static_assert(!Concat || (Canonical && !Masked && !SmallTable &&
                            GateSlots == 0 && BasisDim == 4));
  constexpr unsigned kWarpMask = 0xffffffffu;
  constexpr int kGradientGroups = ChannelPolicy<Width>::gradient_groups;
  constexpr int kEdgeGroups = ChannelPolicy<Width>::accumulation_groups;
  static_assert(RowSplit == 1 || ChannelPolicy<Width>::use_half_warp,
                "row splitting serves the half-warp widths");
  static_assert(RowSplit == 1 || FoldForce,
                "row splitting serves the fixed-point fold backward");
  static_assert(GateSlots == 0 || GateSlots == 1 || GateSlots == 4 ||
                    GateSlots == 8,
                "gate slots come in none, one, four, or eight");
  // Folded / slotted gate loading (P2b.2), as in the forward: the device
  // picks the scan the system's type count serves, and a candidate that
  // retires does so whole, launch-uniformly; the pairwise fallback retires
  // when a slot bracket serves.
  [[maybe_unused]] TypeSlots gate_slots = {0, 0u};
  if constexpr (GateSlots > 0) {
    if (type_present == nullptr) {
      return;
    }
    gate_slots = load_type_slots<GateSlots>(type_present);
    if (!slots_serve<GateSlots>(gate_slots.count)) {
      return;
    }
  } else {
    if (type_present != nullptr &&
        slot_family_serves(__popc(__ldg(type_present)))) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x / kWarpSize;
  // Row splitting (P2.3), as in the forward: RowSplit warps per destination
  // row merge their register force partials through shared memory in a fixed
  // (split, half) order. Virial terms use source-node integer atomics.
  // Padding warps walk the last row to keep the block's barriers whole and
  // drop their results.
  const long node =
      (static_cast<long>(blockIdx.x) * warps_per_block + warp) / RowSplit;
  const bool row_active = node < node_count;
  const long row = row_active ? node : node_count - 1;
  const int split = warp % RowSplit;
  constexpr int kMaxBlockRows = RowSplit > 1 ? kThreads / 32 / RowSplit : 1;
  const int row_slot = (warp % warps_per_block) / RowSplit;
  const bool row_leader = RowSplit == 1 || split == 0;
  if (!row_active && RowSplit == 1) {
    return;
  }
  // Row-local state (moment, cotangent) is tile-local when a fused caller
  // runs node tiles; the type table stays system-wide because source lookups
  // index it with absolute node ids.
  const long global_node = node_begin + row;

  float gradient[BasisDim][kGradientGroups] = {};
  const long moment_base = row * BasisDim * Width;
  const float* node_descriptor_gradient =
      descriptor_gradient + row * descriptor_stride;
  // P3.1: an axis above the shuffle's lane reach stages the first M_2
  // moment columns in the warp's shared slice (see stage_backward_axis);
  // the production axes keep the lane shuffle of the original epilogue,
  // bit for bit.
  const bool staged_axis = axis > 16;
  float axis_moment[BasisDim] = {};
  extern __shared__ float axis_stage[];
  float* stage = warp_axis_stage(axis_stage, warp, BasisDim, axis);
  if (staged_axis) {
    stage_backward_axis<BasisDim>(moment + moment_base, stage, lane, axis,
                                  Width);
  } else if (lane < Width) {
#pragma unroll
    for (int k = 0; k < BasisDim; ++k) {
      axis_moment[k] = __ldg(moment + moment_base + k * Width + lane);
    }
  }

#pragma unroll
  for (int group = 0; group < kGradientGroups; ++group) {
    const int channel = group * 32 + lane;
    if (apumd) {
      if (channel < Width) {
        for (int axis_channel = 0; axis_channel < axis; ++axis_channel) {
          const int next_channel = (channel + axis_channel) % Width;
          const int previous_channel =
              (channel - axis_channel + Width) % Width;
          const float next_gradient =
              __ldg(node_descriptor_gradient +
                    channel * axis + axis_channel);
          const float previous_gradient =
              __ldg(node_descriptor_gradient +
                    previous_channel * axis + axis_channel);
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            gradient[k][group] =
                fmaf(next_gradient,
                     __ldg(moment + moment_base + k * Width + next_channel),
                     gradient[k][group]);
            gradient[k][group] =
                fmaf(previous_gradient,
                     __ldg(moment + moment_base + k * Width + previous_channel),
                     gradient[k][group]);
          }
        }
      }
    } else {
      for (int axis_channel = 0; axis_channel < axis; ++axis_channel) {
        float axis_value[BasisDim];
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          axis_value[k] =
              staged_axis
                  ? stage[k * axis + axis_channel]
                  : __shfl_sync(kWarpMask, axis_moment[k], axis_channel);
        }
        if (channel < Width) {
          const float value =
              __ldg(node_descriptor_gradient + channel * axis + axis_channel);
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            gradient[k][group] = fmaf(value, axis_value[k], gradient[k][group]);
          }
        }
      }
      if (channel < axis) {
        for (int input = 0; input < Width; ++input) {
          const float value =
              __ldg(node_descriptor_gradient + input * axis + channel);
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            gradient[k][group] =
                fmaf(value, __ldg(moment + moment_base + k * Width + input),
                     gradient[k][group]);
          }
        }
      }
    }
    if constexpr (BasisDim > 4) {
#pragma unroll
      for (int k = 0; k < BasisDim; ++k) {
        if (!apumd) {
          gradient[k][group] *= deepmd::dpa1::degree_weight(k, degree_gain_raw);
        }
      }
    }
    if (rotation_gradient != nullptr && channel < Width) {
      const long rotation_offset = (node * Width + channel) * 3;
      gradient[1][group] += __ldg(rotation_gradient + rotation_offset + 0);
      gradient[2][group] += __ldg(rotation_gradient + rotation_offset + 1);
      gradient[3][group] += __ldg(rotation_gradient + rotation_offset + 2);
    }
  }

  int center_type =
      lane == 0 ? static_cast<int>(atype[global_node]) : 0;
  center_type = __shfl_sync(kWarpMask, center_type, 0);
  const float inverse_stddev0 =
      __ldg(inverse_stddev + static_cast<long>(center_type) * 4 + 0);
  const float inverse_stddev1 =
      __ldg(inverse_stddev + static_cast<long>(center_type) * 4 + 1);
  const float inverse_stddev2 =
      __ldg(inverse_stddev + static_cast<long>(center_type) * 4 + 2);
  const float inverse_stddev3 =
      __ldg(inverse_stddev + static_cast<long>(center_type) * 4 + 3);
  const long begin = destination_row_ptr[row];
  const long end = destination_row_ptr[row + 1];

  if constexpr (ChannelPolicy<Width>::use_half_warp) {
    constexpr bool kConcat64 = Concat && Width == 64;
    const int half = lane >> 4;
    const int half_lane = lane & 15;
    const int leader = half * 16;
    const unsigned half_mask = half == 0 ? 0x0000ffffu : 0xffff0000u;
    if constexpr (Canonical) {
      // L2 prefetch of the row's bond vectors (P2b.3), as in the forward: a
      // cache hint cannot change a result.
      if (prefetch_bonds) {
        prefetch_lines_l2(edge_vec + 3 * begin, 3 * (end - begin),
                          split * kWarpSize + lane, RowSplit * kWarpSize);
      }
    }
    float edge_moment_gradient[BasisDim][kEdgeGroups] = {};
    [[maybe_unused]] long long fold_destination_x = 0;
    [[maybe_unused]] long long fold_destination_y = 0;
    [[maybe_unused]] long long fold_destination_z = 0;
#pragma unroll
    for (int group = 0; group < kEdgeGroups; ++group) {
      const int channel = group * 16 + half_lane;
      const int owner_group = channel / 32;
      const int owner_lane = channel & 31;
#pragma unroll
      for (int k = 0; k < BasisDim; ++k) {
        edge_moment_gradient[k][group] =
            __shfl_sync(kWarpMask, gradient[k][owner_group], owner_lane);
      }
    }

    // A padding warp (RowSplit above one) walks the clamped last row only to
    // keep the block's barriers whole; its edge work must not run, or the
    // fold's source atomics would count that row's edges a second time.
    const long scan_end = row_active ? end : begin;
    if constexpr (kVoltaBatchFold<Concat, Width, FoldForce, RowSplit>) {
      // Stage 32 edges entirely in the warp. Each lane prepares one edge
      // and folds its force and virial once the half-warp has contracted
      // that edge's 64 channels. Only the channel contraction runs in the
      // inner loop. The halves visit alternating edges to balance a tail.
      for (long tile = begin; tile < scan_end; tile += 32) {
        const long edge = tile + 2 * half_lane + half;
        EdgeEnvironment<4> local{};
        TableLocation interval{};
        if (edge < scan_end) {
          local = load_environment<4>(edge, center_type, ntypes, one_side,
                                      false, rcut, rcut_smooth, protection,
                                      inverse_neighbors, edge_vec, edge_index,
                                      atype, average, inverse_stddev);
          interval = locate_embedding<true>(
              local.radial, local.neighbor_type, ntypes, local.pair_index,
              concat, lower, upper, table_max, stride0, stride1);
        }
        float basis[4] = {};
        float radial = 0.0f;
        // All lanes in this half participate up to its last valid owner.
        // In particular, a padding lane must still process its channels.
        const long remaining = scan_end - tile;
        const int count =
            remaining >= 32 ? 16 : (static_cast<int>(remaining) + 1 - half) / 2;
#pragma unroll 1
        for (int slot = 0; slot < count; ++slot) {
          const int owner = leader + slot;
          EdgeEnvironment<4> env = local;
          TableLocation loc = interval;
          broadcast_concat_edge<false>(env, loc, owner, half_mask);
          loc.inverse_step =
              __shfl_sync(half_mask, interval.inverse_step, owner);
          float partial[4] = {};
          float slope = 0.0f;
          float2 values[4] = {};
          if (gate_table != nullptr) {
            evaluate_interleaved_concat(gate_table, loc, half_lane, values);
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              values[i] =
                  evaluate_concat<true>(table, loc, i * 16 + half_lane, 64);
            }
          }
#pragma unroll
          for (int group = 0; group < 4; ++group) {
            const float2 value = values[group];
            float product = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float adj = edge_moment_gradient[k][group];
              product = fmaf(env.basis[k], adj, product);
              partial[k] = fmaf(value.x, adj, partial[k]);
            }
            slope = fmaf(product, value.y, slope);
          }
          // XOR makes the original 8,4,2,1 addition tree available to
          // every owner, without broadcasting five results from lane 0.
#pragma unroll
          for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              partial[k] += __shfl_xor_sync(half_mask, partial[k], offset, 16);
            }
            slope += __shfl_xor_sync(half_mask, slope, offset, 16);
          }
          if (half_lane == slot) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              basis[k] = partial[k];
            }
            radial = slope;
          }
        }
        // Reduce this tile before advancing. Keeping three 64-bit sums
        // live across the spline loop would occupy six registers per lane.
        unsigned long long word[3] = {};
        if (edge < scan_end) {
          const long source = static_cast<long>(edge_index[edge]);
          float g[3];
          edge_gradient_components<4>(
              local, basis, radial, 0.0f, inverse_neighbors, inverse_stddev0,
              inverse_stddev1, inverse_stddev2, inverse_stddev3, rcut,
              rcut_smooth, protection, g[0], g[1], g[2]);
          // Keep the source-node attribution, range guards and fixed-point
          // quantization of fold_edge_force. Accumulate destination words
          // modulo 2^64, just like the unsigned source atomics.
          bool guarded = false;
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            word[i] = force_fixed_word(g[i], guarded);
          }
          if (guarded) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          force_fixed + global_node * kForceWords + 3),
                      1ULL);
          } else {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
              atomicAdd(reinterpret_cast<unsigned long long*>(
                            force_fixed + source * kForceWords + i),
                        0ULL - word[i]);
            }
          }
          const float r[3] = {local.x, local.y, local.z};
          // Invalid terms already convert to zero. Combine the guard
          // increments, keeping the exact counter and source allocation.
          unsigned int failures = 0;
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            bool invalid = false;
            const long long component =
                force_fixed_word(-g[i / 3] * r[i % 3], invalid);
            failures += invalid;
            atomicAdd(reinterpret_cast<unsigned long long*>(node_virial_fixed +
                                                            source * 9 + i),
                      static_cast<unsigned long long>(component));
          }
          if (failures) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          force_fixed + source * kForceWords + 3),
                      static_cast<unsigned long long>(failures));
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            word[i] += __shfl_down_sync(kWarpMask, word[i], offset);
          }
        }
        if (lane == 0) {
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                          force_fixed + global_node * kForceWords + i),
                      word[i]);
          }
        }
      }
      return;
    }
    // Gate rows of the present types, cached once per row (P2b.2): the
    // backward reads the gate twice per edge (the embedding and the smooth
    // switch's partial), both served from the register copy.
    float gate_cache[GateSlots > 0 ? GateSlots : 1][kEdgeGroups];
    if constexpr (GateSlots > 0) {
      for (int slot = 0; slot < GateSlots; ++slot) {
        if (slot < gate_slots.count) {
          const long pair =
              slot_gate_pair<GateSlots>(gate_slots, slot, center_type, ntypes,
                                        one_side);
#pragma unroll
          for (int group = 0; group < kEdgeGroups; ++group) {
            gate_cache[slot][group] =
                __ldg(gate_table + pair * Width + (group * 16 + half_lane));
          }
        }
      }
    }
    for (long position = begin + 2 * split + half; position < scan_end;
         position += 2 * RowSplit) {
      const long edge =
          edge_at_csr_position<Canonical>(position, destination_order);
      if (!edge_is_active<Masked>(edge, edge_mask)) {
        if constexpr (!FoldForce) {
          if (half_lane == 0) {
            edge_gradient[edge * 3 + 0] = 0.0f;
            edge_gradient[edge * 3 + 1] = 0.0f;
            edge_gradient[edge * 3 + 2] = 0.0f;
          }
        }
        continue;
      }
      EdgeEnvironment<BasisDim> environment{};
      TableLocation location{};
      if (half_lane == 0) {
        environment = load_environment<BasisDim>(
            edge, center_type, ntypes, one_side, !kConcat64 && apumd, rcut,
            rcut_smooth, protection, inverse_neighbors, edge_vec, edge_index,
            atype, average, inverse_stddev);
        location = locate_embedding<Concat>(
            environment.radial, environment.neighbor_type, ntypes,
            environment.pair_index, concat, lower, upper, table_max, stride0,
            stride1);
      }
      if constexpr (kConcat64) {
        broadcast_concat_edge<true>(environment, location, leader, half_mask);
      } else {
        environment =
            broadcast_environment<BasisDim>(environment, leader, half_mask);
        location = broadcast_location(location, leader, half_mask);
      }
      // The edge's slot, hoisted out of the channel groups and read
      // through an unrolled select so the cached rows stay in registers.
      [[maybe_unused]] const int gate_slot =
          GateSlots > 0
              ? slot_of_type<GateSlots>(gate_slots,
                                        environment.neighbor_type)
              : 0;
      float partial_basis[BasisDim] = {};
      float partial_radial = 0.0f;
      float partial_switch = 0.0f;
#pragma unroll
      for (int group = 0; group < kEdgeGroups; ++group) {
        const int channel = group * 16 + half_lane;
        float descriptor_product = 0.0f;
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          descriptor_product =
              fmaf(environment.basis[k], edge_moment_gradient[k][group],
                   descriptor_product);
        }
        const float2 table_value =
            Concat ? evaluate_concat<true>(table, location, channel, Width)
                   : (SmallTable ? evaluate_small_backward(
                                       small_table, location, channel, Width)
                                 : evaluate_table_backward(table, location,
                                                           channel, Width));
        float gate;
        if constexpr (Concat) {
          gate = 0.0f;
        } else if constexpr (GateSlots > 0) {
          gate = cached_gate<GateSlots>(gate_cache, gate_slot, group);
        } else {
          gate = __ldg(gate_table +
                       static_cast<long>(environment.pair_index) * Width +
                       channel);
        }
        // P3.3: an excluded pair contributes no derivative either -- the
        // sentinel zeroes the embedding and both of its partials, exactly
        // what the eager pair exclusion's zeroed environment row gives.
        // Without the smooth scaling the factors are exactly zero for the
        // sentinel (1 + gate == 0), so the production (smooth = 0) scan
        // keeps the pre-sentinel arithmetic and pays no test.
        const bool smooth_gate = !kConcat64 && smooth;
        const float effective_gate =
            smooth_gate ? gate * environment.gate_switch_factor : gate;
        const bool excluded = smooth_gate && gate == kExcludedGate;
        const float embedding =
            excluded ? 0.0f : table_value.x * (1.0f + effective_gate);
        if (smooth_gate) {
          partial_switch =
              fmaf(descriptor_product * table_value.x,
                   excluded ? 0.0f : gate, partial_switch);
        }
        partial_radial = fmaf(
            descriptor_product * (excluded ? 0.0f : (1.0f + effective_gate)),
            table_value.y, partial_radial);
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          partial_basis[k] =
              fmaf(embedding, edge_moment_gradient[k][group], partial_basis[k]);
        }
      }
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          partial_basis[k] +=
              __shfl_down_sync(half_mask, partial_basis[k], offset, 16);
        }
        partial_radial +=
            __shfl_down_sync(half_mask, partial_radial, offset, 16);
        if constexpr (!kConcat64) {
          partial_switch +=
              __shfl_down_sync(half_mask, partial_switch, offset, 16);
        }
      }
      float output_x = 0.0f;
      float output_y = 0.0f;
      float output_z = 0.0f;
      if (half_lane == 0) {
        edge_gradient_components<BasisDim>(
            environment, partial_basis, partial_radial, partial_switch,
            inverse_neighbors, inverse_stddev0, inverse_stddev1,
            inverse_stddev2, inverse_stddev3, rcut, rcut_smooth, protection,
            output_x, output_y, output_z);
        if constexpr (!FoldForce) {
          edge_gradient[edge * 3 + 0] = output_x;
          edge_gradient[edge * 3 + 1] = output_y;
          edge_gradient[edge * 3 + 2] = output_z;
        }
      }
      if constexpr (FoldForce) {
        // Every lane of the half joins: the fold's shuffles broadcast the
        // leader's gradient to the nine virial lanes, which requires the
        // whole half-warp to participate in the exchange.
        fold_edge_force<true, BasisDim>(
            global_node, static_cast<long>(edge_index[edge]), output_x,
            output_y, output_z, environment, half_mask, leader, lane,
            fold_destination_x, fold_destination_y, fold_destination_z,
            force_fixed, node_virial_fixed);
      }
    }
    if constexpr (FoldForce && RowSplit > 1) {
      // Merge the splits' partials in a fixed (split, half) order through
      // shared memory; the leader warp issues the row's destination force
      // atomics. Virial words were atomically attributed to each edge source.
      __shared__ long long split_fold[kMaxBlockRows][RowSplit][6];
      if (half_lane == 0) {
        split_fold[row_slot][split][half * 3 + 0] = fold_destination_x;
        split_fold[row_slot][split][half * 3 + 1] = fold_destination_y;
        split_fold[row_slot][split][half * 3 + 2] = fold_destination_z;
      }
      __syncthreads();
      if (row_leader && row_active) {
        if (lane == 0) {
          long long total_x = 0;
          long long total_y = 0;
          long long total_z = 0;
          for (int other = 0; other < RowSplit; ++other) {
#pragma unroll
            for (int half_index = 0; half_index < 2; ++half_index) {
              total_x += split_fold[row_slot][other][half_index * 3 + 0];
              total_y += split_fold[row_slot][other][half_index * 3 + 1];
              total_z += split_fold[row_slot][other][half_index * 3 + 2];
            }
          }
          atomicAdd(reinterpret_cast<unsigned long long*>(
                        force_fixed + global_node * kForceWords + 0),
                    static_cast<unsigned long long>(total_x));
          atomicAdd(reinterpret_cast<unsigned long long*>(
                        force_fixed + global_node * kForceWords + 1),
                    static_cast<unsigned long long>(total_y));
          atomicAdd(reinterpret_cast<unsigned long long*>(
                        force_fixed + global_node * kForceWords + 2),
                    static_cast<unsigned long long>(total_z));
        }
      }
      __syncthreads();
    }
    if constexpr (FoldForce && RowSplit == 1) {
      // Merge the two half-warps' destination-force partials. Each half owns
      // a disjoint half of the row's edges, while source virials were already
      // accumulated with integer atomics.
      if (half_lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 0),
                  static_cast<unsigned long long>(fold_destination_x));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 1),
                  static_cast<unsigned long long>(fold_destination_y));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 2),
                  static_cast<unsigned long long>(fold_destination_z));
      }
    }
  } else {
    [[maybe_unused]] long long fold_destination_x = 0;
    [[maybe_unused]] long long fold_destination_y = 0;
    [[maybe_unused]] long long fold_destination_z = 0;
    // Gate rows of the present types, cached once per row (P2b.2), as in
    // the half-warp path; the wide fold scans take it here.
    float gate_cache[GateSlots > 0 ? GateSlots : 1][kEdgeGroups];
    if constexpr (GateSlots > 0) {
      for (int slot = 0; slot < GateSlots; ++slot) {
        if (slot < gate_slots.count) {
          const long pair =
              slot_gate_pair<GateSlots>(gate_slots, slot, center_type, ntypes,
                                        one_side);
#pragma unroll
          for (int group = 0; group < kEdgeGroups; ++group) {
            gate_cache[slot][group] =
                __ldg(gate_table + pair * Width + (group * 32 + lane));
          }
        }
      }
    }
    for (long position = begin; position < end; ++position) {
      const long edge =
          edge_at_csr_position<Canonical>(position, destination_order);
      if (!edge_is_active<Masked>(edge, edge_mask)) {
        if constexpr (!FoldForce) {
          if (lane == 0) {
            edge_gradient[edge * 3 + 0] = 0.0f;
            edge_gradient[edge * 3 + 1] = 0.0f;
            edge_gradient[edge * 3 + 2] = 0.0f;
          }
        }
        continue;
      }
      EdgeEnvironment<BasisDim> environment{};
      TableLocation location{};
      if (lane == 0) {
        environment = load_environment<BasisDim>(
            edge, center_type, ntypes, one_side, apumd, rcut, rcut_smooth,
            protection,
            inverse_neighbors, edge_vec, edge_index, atype, average,
            inverse_stddev);
        location = locate_embedding<Concat>(
            environment.radial, environment.neighbor_type, ntypes,
            environment.pair_index, concat, lower, upper, table_max, stride0,
            stride1);
      }
      environment = broadcast_environment<BasisDim>(environment, 0, kWarpMask);
      location = broadcast_location(location, 0, kWarpMask);
      // The edge's slot, hoisted and read through an unrolled select so the
      // cached rows stay in registers.
      [[maybe_unused]] const int gate_slot =
          GateSlots > 0
              ? slot_of_type<GateSlots>(gate_slots,
                                        environment.neighbor_type)
              : 0;
      float partial_basis[BasisDim] = {};
      float partial_radial = 0.0f;
      float partial_switch = 0.0f;
#pragma unroll
      for (int group = 0; group < kGradientGroups; ++group) {
        const int channel = group * 32 + lane;
        if (channel < Width) {
          float descriptor_product = 0.0f;
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            descriptor_product = fmaf(environment.basis[k], gradient[k][group],
                                      descriptor_product);
          }
          const float2 table_value =
              Concat ? evaluate_concat<true>(table, location, channel, Width)
                     : (SmallTable ? evaluate_small_backward(
                                         small_table, location, channel, Width)
                                   : evaluate_table_backward(table, location,
                                                             channel, Width));
          float gate;
          if constexpr (Concat) {
            gate = 0.0f;
          } else if constexpr (GateSlots > 0) {
            gate = cached_gate<GateSlots>(gate_cache, gate_slot, group);
          } else {
            gate = __ldg(
                gate_table +
                static_cast<long>(environment.pair_index) * Width + channel);
          }
          const float effective_gate =
              smooth ? gate * environment.gate_switch_factor : gate;
          const bool excluded = smooth && gate == kExcludedGate;
          const float embedding =
              excluded ? 0.0f : table_value.x * (1.0f + effective_gate);
          if (smooth) {
            partial_switch =
                fmaf(descriptor_product * table_value.x,
                     excluded ? 0.0f : gate, partial_switch);
          }
          partial_radial = fmaf(
              descriptor_product * (excluded ? 0.0f : (1.0f + effective_gate)),
              table_value.y, partial_radial);
#pragma unroll
          for (int k = 0; k < BasisDim; ++k) {
            partial_basis[k] =
                fmaf(embedding, gradient[k][group], partial_basis[k]);
          }
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int k = 0; k < BasisDim; ++k) {
          partial_basis[k] +=
              __shfl_down_sync(kWarpMask, partial_basis[k], offset);
        }
        partial_radial += __shfl_down_sync(kWarpMask, partial_radial, offset);
        partial_switch += __shfl_down_sync(kWarpMask, partial_switch, offset);
      }
      float output_x = 0.0f;
      float output_y = 0.0f;
      float output_z = 0.0f;
      if (lane == 0) {
        edge_gradient_components<BasisDim>(
            environment, partial_basis, partial_radial, partial_switch,
            inverse_neighbors, inverse_stddev0, inverse_stddev1,
            inverse_stddev2, inverse_stddev3, rcut, rcut_smooth, protection,
            output_x, output_y, output_z);
        if constexpr (!FoldForce) {
          edge_gradient[edge * 3 + 0] = output_x;
          edge_gradient[edge * 3 + 1] = output_y;
          edge_gradient[edge * 3 + 2] = output_z;
        }
      }
      if constexpr (FoldForce) {
        fold_edge_force<false, BasisDim>(
            global_node, static_cast<long>(edge_index[edge]), output_x,
            output_y, output_z, environment, kWarpMask, 0, lane,
            fold_destination_x, fold_destination_y, fold_destination_z,
            force_fixed, node_virial_fixed);
      }
    }
    if constexpr (FoldForce) {
      if (lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 0),
                  static_cast<unsigned long long>(fold_destination_x));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 1),
                  static_cast<unsigned long long>(fold_destination_y));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      force_fixed + global_node * kForceWords + 2),
                  static_cast<unsigned long long>(fold_destination_z));
      }
    }
  }
}

template <bool Canonical, typename index_t>
__global__ void zero_padding_kernel(
    long node_count,
    long edge_count,
    const index_t* __restrict__ destination_order,
    const long* __restrict__ destination_row_ptr,
    float* __restrict__ edge_gradient) {
  const long valid_edge_count = destination_row_ptr[node_count];
  for (long position = valid_edge_count + blockIdx.x * blockDim.x + threadIdx.x;
       position < edge_count;
       position += static_cast<long>(blockDim.x) * gridDim.x) {
    const long edge =
        edge_at_csr_position<Canonical>(position, destination_order);
    edge_gradient[edge * 3 + 0] = 0.0f;
    edge_gradient[edge * 3 + 1] = 0.0f;
    edge_gradient[edge * 3 + 2] = 0.0f;
  }
}

template <int Width,
          int BasisDim,
          typename index_t,
          bool Canonical,
          bool Masked,
          int MinimumBlocks,
          int RowSplit = 1,
          int GateSlots = 0,
          bool Concat = false>
void launch_forward_variant(const Arguments& arguments,
                            long node_count,
                            int threads,
                            cudaStream_t stream) {
  static_assert(RowSplit <= kThreads / kWarpSize,
                "a split row must fit one block of the launch bound");
  // Rows never span blocks: the block's warps split whole rows between them,
  // so a block must hold at least RowSplit warps (P2b.1: the eight-warp split
  // therefore launches 256-thread blocks whatever the tuning asked of the
  // narrower splits).
  const int launch_threads = threads < RowSplit * kWarpSize
                                 ? RowSplit * kWarpSize
                                 : threads;
  const int warps_per_block = launch_threads / kWarpSize;
  const int blocks = static_cast<int>(
      (node_count * RowSplit + warps_per_block - 1) / warps_per_block);
  // P3.1: the staging sheet of the descriptor epilogue, one BasisDim * axis
  // slice per warp.
  const int axis_shared =
      static_cast<int>(warps_per_block * BasisDim * arguments.axis *
                       sizeof(float));
  // S1: the table format selects the template here, once per launch, so
  // each instantiation compiles only its own table arithmetic and the
  // legacy instantiation keeps the production bits.
  if (!Concat && arguments.table_small != nullptr) {
    compressed_forward_kernel<Width, BasisDim, Canonical, Masked, index_t,
                              MinimumBlocks, RowSplit, GateSlots,
                              /*SmallTable=*/true>
        <<<blocks, launch_threads, axis_shared, stream>>>(
            node_count, arguments.type_count, arguments.one_side,
            arguments.apumd, arguments.smooth, arguments.axis,
            arguments.concatenate_type_embedding, arguments.write_rotation,
            arguments.type_embedding_dim, arguments.rcut, arguments.rcut_smooth,
            arguments.protection, arguments.inverse_neighbors, arguments.lower,
            arguments.upper, arguments.table_max, arguments.stride0,
            arguments.stride1, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index),
            arguments.edge_mask,
            static_cast<const index_t*>(arguments.destination_order),
            arguments.destination_row_ptr, arguments.atype,
            arguments.type_embedding, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain, arguments.descriptor,
            arguments.rotation, arguments.moment_out, arguments.node_begin,
            arguments.type_present, arguments.prefetch_bonds,
            arguments.pad_moment, arguments.neighbor_slots, arguments.concat);
  } else {
    compressed_forward_kernel<Width, BasisDim, Canonical, Masked, index_t,
                              MinimumBlocks, RowSplit, GateSlots,
                              /*SmallTable=*/false, Concat>
        <<<blocks, launch_threads, axis_shared, stream>>>(
            node_count, arguments.type_count, arguments.one_side,
            arguments.apumd, arguments.smooth, arguments.axis,
            arguments.concatenate_type_embedding, arguments.write_rotation,
            arguments.type_embedding_dim, arguments.rcut, arguments.rcut_smooth,
            arguments.protection, arguments.inverse_neighbors, arguments.lower,
            arguments.upper, arguments.table_max, arguments.stride0,
            arguments.stride1, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index),
            arguments.edge_mask,
            static_cast<const index_t*>(arguments.destination_order),
            arguments.destination_row_ptr, arguments.atype,
            arguments.type_embedding, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain, arguments.descriptor,
            arguments.rotation, arguments.moment_out, arguments.node_begin,
            arguments.type_present, arguments.prefetch_bonds,
            arguments.pad_moment, arguments.neighbor_slots, arguments.concat);
  }
}

// One tuned configuration of the forward (P2b.2): the pairwise scan and the
// folded / slotted candidates that can serve the graph pick themselves on
// the device from the type bitmap, each retiring whole when the system's
// type count is not its bracket, so exactly one scan of the family does
// the row's work whatever the types turn out to be. The host prunes first:
// the model's type count bounds the present count, so a bracket outside it
// never launches -- the pairwise scan launches alone for a model of more
// than eight types, a single-type model launches the folded scan alone,
// and the production four-type model launches the folded and slotted-four
// scans only (a pair of launches of which one retires). The launch
// sequence depends only on the static type count, so a capture stays
// valid, and the runtime timing and the tuning table see the family as one
// candidate.
template <int Width,
          int BasisDim,
          typename index_t,
          bool Canonical,
          bool Masked,
          int MinimumBlocks,
          int RowSplit = 1>
void launch_forward_family(const Arguments& arguments,
                           long node_count,
                           int threads,
                           cudaStream_t stream) {
  constexpr bool kFamily = Canonical && !Masked;
  if constexpr (kFamily && BasisDim == 4) {
    if (arguments.concat.intervals) {
      launch_forward_variant<Width, BasisDim, index_t, Canonical, Masked,
                             MinimumBlocks, RowSplit, 0, true>(
          arguments, node_count, threads, stream);
      return;
    }
  }
  const bool family = kFamily && arguments.type_present != nullptr &&
                      arguments.type_count >= 1 && arguments.type_count <= 8;
  if constexpr (kFamily) {
    if (family) {
      launch_forward_variant<Width, BasisDim, index_t, Canonical, Masked,
                             MinimumBlocks, RowSplit, 1>(arguments, node_count,
                                                         threads, stream);
      if (arguments.type_count >= 2) {
        launch_forward_variant<Width, BasisDim, index_t, Canonical, Masked,
                               MinimumBlocks, RowSplit, 4>(arguments,
                                                           node_count, threads,
                                                           stream);
      }
      if (arguments.type_count >= 5) {
        launch_forward_variant<Width, BasisDim, index_t, Canonical, Masked,
                               MinimumBlocks, RowSplit, 8>(arguments,
                                                           node_count, threads,
                                                           stream);
      }
      // The family serves every present count a model of at most eight
      // types can hold, so the pairwise fallback would retire on the
      // device; not launching it saves its launch cost.
      return;
    }
  }
  launch_forward_variant<Width, BasisDim, index_t, Canonical, Masked,
                         MinimumBlocks, RowSplit, 0>(arguments, node_count,
                                                     threads, stream);
}

template <int Width,
          int BasisDim,
          typename index_t,
          bool Canonical,
          bool Masked>
cudaError_t launch_forward(const Arguments& arguments, cudaStream_t stream) {
  const DeviceProperties properties = {arguments.device_major,
                                       arguments.multiprocessor_count};
  const TuningKey key = {
      arguments.device,
      static_cast<int>(KernelDirection::kForward),
      Width,
      BasisDim,
      arguments.axis,
      Canonical ? 1 : 0,
      static_cast<int>(sizeof(index_t)),
      (arguments.one_side ? 1 : 0) | (arguments.smooth ? 2 : 0) |
          (arguments.concat.intervals ? 32 : 0) |
          (arguments.concatenate_type_embedding ? 4 : 0) |
          (arguments.write_rotation ? 8 : 0) | (Masked ? 16 : 0),
      arguments.concatenate_type_embedding ? arguments.type_embedding_dim : 0,
      type_count_class(arguments.type_count),
      workload_size_class(arguments.node_count,
                          properties.multiprocessor_count),
      workload_degree_class(arguments.node_count, arguments.edge_count),
  };
  const auto launch = [&](const LaunchConfig& config, long count) {
    // The split variants exist only for the half-warp widths; the wide
    // tables keep one warp per row and the launch-bound choice alone. Each
    // configuration launches the gate-slot family of P2b.2 beside the
    // pairwise scan when the graph carries a type bitmap. P3.5: the
    // experimental wider bases (lmax > 1) take no splits -- their merge
    // sheet exceeds the static shared budget -- so a split configuration
    // falls through to the single-warp scan there.
    if constexpr (ChannelPolicy<Width>::use_half_warp && BasisDim == 4) {
      if (config.row_split == 8) {
        // P2b.1: eight warps share a row; a 256-thread block holds exactly
        // one such row, so the choice reduces to the launch bound (the
        // variant clamps a 128-thread request to 256).
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                4, 8>(arguments, count, config.threads,
                                      stream);
        } else {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                2, 8>(arguments, count, config.threads,
                                      stream);
        }
        return;
      }
      if (config.row_split == 4) {
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                4, 4>(arguments, count, config.threads,
                                      stream);
        } else {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                2, 4>(arguments, count, config.threads,
                                      stream);
        }
        return;
      }
      if (config.row_split == 2) {
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                4, 2>(arguments, count, config.threads,
                                      stream);
        } else {
          launch_forward_family<Width, BasisDim, index_t, Canonical, Masked,
                                2, 2>(arguments, count, config.threads,
                                      stream);
        }
        return;
      }
    }
    if (config.resource == ResourcePolicy::kOccupancy) {
      launch_forward_family<Width, BasisDim, index_t, Canonical, Masked, 4>(
          arguments, count, config.threads, stream);
    } else {
      launch_forward_family<Width, BasisDim, index_t, Canonical, Masked, 2>(
          arguments, count, config.threads, stream);
    }
  };
  const LaunchConfig config = select_launch_config(
      key, properties, arguments.node_count, stream, launch);
  launch(config, arguments.node_count);
  return cudaGetLastError();
}

template <int Width,
          int BasisDim,
          typename index_t,
          bool Canonical,
          bool Masked,
          int MinimumBlocks>
void launch_backward_variant(const Arguments& arguments,
                             long node_count,
                             int threads,
                             cudaStream_t stream) {
  const int warps_per_block = threads / kWarpSize;
  const int blocks =
      static_cast<int>((node_count + warps_per_block - 1) / warps_per_block);
  // P3.1: the staging sheet, as in the forward.
  const int axis_shared =
      static_cast<int>(warps_per_block * BasisDim * arguments.axis *
                       sizeof(float));
  // S1: the table format selects the template here, once per launch.
  if (arguments.table_small != nullptr) {
    compressed_backward_kernel<Width, BasisDim, Canonical, Masked, index_t,
                               MinimumBlocks, /*FoldForce=*/false,
                               /*RowSplit=*/1, /*GateSlots=*/0,
                               /*SmallTable=*/true>
        <<<blocks, threads, axis_shared, stream>>>(
            node_count, arguments.edge_count, arguments.type_count,
            arguments.one_side, arguments.apumd, arguments.smooth,
            arguments.axis, arguments.descriptor_stride, arguments.rcut,
            arguments.rcut_smooth, arguments.protection,
            arguments.inverse_neighbors, arguments.lower, arguments.upper,
            arguments.table_max, arguments.stride0, arguments.stride1,
            arguments.descriptor_gradient, arguments.rotation_gradient,
            arguments.moment, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index),
            arguments.edge_mask,
            static_cast<const index_t*>(arguments.destination_order),
            arguments.destination_row_ptr, arguments.atype, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain,
            arguments.edge_gradient, arguments.node_begin,
            arguments.force_fixed, arguments.node_virial_fixed,
            /*type_present=*/nullptr, /*prefetch_bonds=*/false, {});
  } else {
    compressed_backward_kernel<Width, BasisDim, Canonical, Masked, index_t,
                               MinimumBlocks, /*FoldForce=*/false,
                               /*RowSplit=*/1, /*GateSlots=*/0,
                               /*SmallTable=*/false>
        <<<blocks, threads, axis_shared, stream>>>(
            node_count, arguments.edge_count, arguments.type_count,
            arguments.one_side, arguments.apumd, arguments.smooth,
            arguments.axis, arguments.descriptor_stride, arguments.rcut,
            arguments.rcut_smooth, arguments.protection,
            arguments.inverse_neighbors, arguments.lower, arguments.upper,
            arguments.table_max, arguments.stride0, arguments.stride1,
            arguments.descriptor_gradient, arguments.rotation_gradient,
            arguments.moment, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index),
            arguments.edge_mask,
            static_cast<const index_t*>(arguments.destination_order),
            arguments.destination_row_ptr, arguments.atype, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain,
            arguments.edge_gradient, arguments.node_begin,
            arguments.force_fixed, arguments.node_virial_fixed,
            /*type_present=*/nullptr, /*prefetch_bonds=*/false, {});
  }
}

// The fixed-point fold variant: canonical unmasked graphs only, edge
// gradient suppressed (nothing is written for guard slots -- the force
// accumulator is per node and zeroed up front). Tuned like the legacy
// backward, with the probe's launches redirected to throwaway
// accumulators.
template <int Width,
          int BasisDim,
          typename index_t,
          int MinimumBlocks,
          int RowSplit = 1,
          int GateSlots = 0,
          bool Concat = false>
void launch_backward_force_variant(const Arguments& arguments,
                                   long node_count,
                                   int threads,
                                   cudaStream_t stream) {
  static_assert(RowSplit <= kThreads / kWarpSize,
                "a split row must fit one block of the launch bound");
  // As in the forward: a split row must live in one block, so the
  // eight-warp split (P2b.1) raises a 128-thread request to 256.
  const int launch_threads = threads < RowSplit * kWarpSize
                                 ? RowSplit * kWarpSize
                                 : threads;
  const int warps_per_block = launch_threads / kWarpSize;
  const int blocks = static_cast<int>(
      (node_count * RowSplit + warps_per_block - 1) / warps_per_block);
  // P3.1: the staging sheet, as in the forward.
  const int axis_shared =
      static_cast<int>(warps_per_block * BasisDim * arguments.axis *
                       sizeof(float));
  // S1: the table format selects the template here, once per launch.
  if (!Concat && arguments.table_small != nullptr) {
    compressed_backward_kernel<Width, BasisDim, /*Canonical=*/true,
                               /*Masked=*/false, index_t, MinimumBlocks,
                               /*FoldForce=*/true, RowSplit, GateSlots,
                               /*SmallTable=*/true>
        <<<blocks, launch_threads, axis_shared, stream>>>(
            node_count, arguments.edge_count, arguments.type_count,
            arguments.one_side, arguments.apumd, arguments.smooth,
            arguments.axis, arguments.descriptor_stride, arguments.rcut,
            arguments.rcut_smooth, arguments.protection,
            arguments.inverse_neighbors, arguments.lower, arguments.upper,
            arguments.table_max, arguments.stride0, arguments.stride1,
            arguments.descriptor_gradient, arguments.rotation_gradient,
            arguments.moment, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index), nullptr, nullptr,
            arguments.destination_row_ptr, arguments.atype, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain,
            /*edge_gradient=*/nullptr, arguments.node_begin,
            arguments.force_fixed, arguments.node_virial_fixed,
            arguments.type_present, arguments.prefetch_bonds, arguments.concat);
  } else {
    compressed_backward_kernel<Width, BasisDim, /*Canonical=*/true,
                               /*Masked=*/false, index_t, MinimumBlocks,
                               /*FoldForce=*/true, RowSplit, GateSlots,
                               /*SmallTable=*/false, Concat>
        <<<blocks, launch_threads, axis_shared, stream>>>(
            node_count, arguments.edge_count, arguments.type_count,
            arguments.one_side, arguments.apumd, arguments.smooth,
            arguments.axis, arguments.descriptor_stride, arguments.rcut,
            arguments.rcut_smooth, arguments.protection,
            arguments.inverse_neighbors, arguments.lower, arguments.upper,
            arguments.table_max, arguments.stride0, arguments.stride1,
            arguments.descriptor_gradient, arguments.rotation_gradient,
            arguments.moment, arguments.edge_vec,
            static_cast<const index_t*>(arguments.edge_index), nullptr, nullptr,
            arguments.destination_row_ptr, arguments.atype, arguments.average,
            arguments.inverse_stddev, arguments.table,
            static_cast<const uint4*>(arguments.table_small),
            arguments.gate_table, arguments.degree_gain,
            /*edge_gradient=*/nullptr, arguments.node_begin,
            arguments.force_fixed, arguments.node_virial_fixed,
            arguments.type_present, arguments.prefetch_bonds, arguments.concat);
  }
}

// One tuned configuration of the fold backward (P2b.2), as in the forward:
// the brackets the model's type count cannot serve never launch, and those
// that can pick themselves on the device from the graph's type bitmap.
template <int Width,
          int BasisDim,
          typename index_t,
          int MinimumBlocks,
          int RowSplit = 1>
void launch_backward_force_family(const Arguments& arguments,
                                  long node_count,
                                  int threads,
                                  cudaStream_t stream) {
  if constexpr (BasisDim == 4) {
    if (arguments.concat.intervals) {
      launch_backward_force_variant<Width, BasisDim, index_t, MinimumBlocks,
                                    RowSplit, 0, true>(arguments, node_count,
                                                       threads, stream);
      return;
    }
  }
  if (arguments.type_present != nullptr && arguments.type_count >= 1 &&
      arguments.type_count <= 8) {
    launch_backward_force_variant<Width, BasisDim, index_t, MinimumBlocks,
                                  RowSplit, 1>(arguments, node_count, threads,
                                               stream);
    if (arguments.type_count >= 2) {
      launch_backward_force_variant<Width, BasisDim, index_t, MinimumBlocks,
                                    RowSplit, 4>(arguments, node_count,
                                                 threads, stream);
    }
    if (arguments.type_count >= 5) {
      launch_backward_force_variant<Width, BasisDim, index_t, MinimumBlocks,
                                    RowSplit, 8>(arguments, node_count,
                                                 threads, stream);
    }
    return;
  }
  launch_backward_force_variant<Width, BasisDim, index_t, MinimumBlocks,
                                RowSplit, 0>(arguments, node_count, threads,
                                             stream);
}

template <int Width, int BasisDim, typename index_t>
cudaError_t launch_backward_force(const Arguments& arguments,
                                  cudaStream_t stream) {
  const DeviceProperties properties = {arguments.device_major,
                                       arguments.multiprocessor_count};
  // One dispatch over the tuned configuration: the resource policy names
  // the launch-bound and the row split the kernel variant (P2.3).
  const auto dispatch_variant = [&](const Arguments& args, long count,
                                    const LaunchConfig& config) {
    // P3.5: the wider bases take no splits, as in the forward.
    if constexpr (ChannelPolicy<Width>::use_half_warp && BasisDim == 4) {
      if (config.row_split == 8) {
        // P2b.1, as in the forward: one 256-thread block per split row.
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_backward_force_family<Width, BasisDim, index_t, 4, 8>(
              args, count, config.threads, stream);
        } else {
          launch_backward_force_family<Width, BasisDim, index_t, 2, 8>(
              args, count, config.threads, stream);
        }
        return;
      }
      if (config.row_split == 4) {
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_backward_force_family<Width, BasisDim, index_t, 4, 4>(
              args, count, config.threads, stream);
        } else {
          launch_backward_force_family<Width, BasisDim, index_t, 2, 4>(
              args, count, config.threads, stream);
        }
        return;
      }
      if (config.row_split == 2) {
        if (config.resource == ResourcePolicy::kOccupancy) {
          launch_backward_force_family<Width, BasisDim, index_t, 4, 2>(
              args, count, config.threads, stream);
        } else {
          launch_backward_force_family<Width, BasisDim, index_t, 2, 2>(
              args, count, config.threads, stream);
        }
        return;
      }
    }
    if (config.resource == ResourcePolicy::kOccupancy) {
      launch_backward_force_family<Width, BasisDim, index_t, 4>(
          args, count, config.threads, stream);
    } else {
      launch_backward_force_family<Width, BasisDim, index_t, 2>(
          args, count, config.threads, stream);
    }
  };
  // The fold participates in the runtime launch tuning like the legacy
  // backward. The timing probe re-launches the kernel per candidate, which
  // would double the fixed-point accumulators, so the probe's launches are
  // redirected to throwaway buffers of the full node extent (source lookups
  // may address any node) -- the whole system of a tiled caller, whose rows
  // reach the source nodes of every tile, and not its tile of ``node_count``
  // rows -- and only the final launch touches the real accumulators, exactly
  // once.
  void* probe_storage = nullptr;
  const long probe_nodes = arguments.system_node_count > 0
                               ? arguments.system_node_count
                               : arguments.node_count;
  const size_t probe_bytes =
      static_cast<size_t>(probe_nodes) *
      (kForceWords + 9) * sizeof(long long);
  const TuningKey key = {
      arguments.device,
      static_cast<int>(KernelDirection::kBackward) + 1024,  // fold variant
      Width,
      BasisDim,
      arguments.axis,
      1,  // canonical
      static_cast<int>(sizeof(index_t)),
      (arguments.one_side ? 1 : 0) | (arguments.smooth ? 2 : 0) |
          (arguments.concat.intervals ? 32 : 0),
      arguments.descriptor_stride,
      type_count_class(arguments.type_count),
      workload_size_class(arguments.node_count,
                          properties.multiprocessor_count),
      workload_degree_class(arguments.node_count, arguments.edge_count),
  };
  // What an evaluation of this workload measured before is read ahead of
  // the capture test, as the scans read it in select_launch_config: a
  // configuration of the cache needs no probe, so a capture may launch it,
  // and the launch of a split variant is as fixed as the fallback's for a
  // fixed row count. The fold accumulates fixed-point words, so warps
  // sharing a row give the bits of the one-warp scan; a captured graph
  // replays the measured configuration and evaluates what the fallback
  // would. A small system leaves much of the device idle under the
  // fallback, one warp per row (a 216-atom lattice on a V100: 79 us against
  // 27 us for the eight-warp split), which is why the capture must not lose
  // the measurement.
  {
    const std::lock_guard<std::mutex> lock(tuning_cache_mutex());
    const auto cached = tuning_cache().find(key);
    if (cached != tuning_cache().end()) {
      dispatch_variant(arguments, arguments.node_count, cached->second);
      return cudaGetLastError();
    }
  }
  // Fall back to the deterministic configuration without timing where the
  // stream captures a graph, as the probes of the scans do
  // (select_launch_config): a malloc is not permitted in a capture, and in
  // the global capture mode of a caller the attempt alone invalidates the
  // capture, so that every later launch of it fails and the caller loses its
  // graph -- the LAMMPS plugin then evaluates without graph replay for the
  // rest of the run. The capture is therefore asked before the malloc. A
  // malloc that fails for want of memory takes the same fallback.
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess ||
      capture_status != cudaStreamCaptureStatusNone;
  if (capturing ||
      cudaMalloc(&probe_storage, std::max<size_t>(probe_bytes, 16)) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    const LaunchConfig fallback = architecture_fallback(properties);
    dispatch_variant(arguments, arguments.node_count, fallback);
    return cudaGetLastError();
  }
  Arguments probe_arguments = arguments;
  probe_arguments.force_fixed = static_cast<long long*>(probe_storage);
  probe_arguments.node_virial_fixed =
      static_cast<long long*>(probe_storage) +
      static_cast<size_t>(probe_nodes) * kForceWords;

  const auto launch = [&](const LaunchConfig& config, long count) {
    dispatch_variant(probe_arguments, count, config);
  };
  const LaunchConfig config = select_launch_config(
      key, properties, arguments.node_count, stream, launch);
  cudaFree(probe_storage);
  dispatch_variant(arguments, arguments.node_count, config);
  return cudaGetLastError();
}

template <int Width,
          int BasisDim,
          typename index_t,
          bool Canonical,
          bool Masked>
cudaError_t launch_backward(const Arguments& arguments, cudaStream_t stream) {
  const DeviceProperties properties = {arguments.device_major,
                                       arguments.multiprocessor_count};
  const TuningKey key = {
      arguments.device,
      static_cast<int>(KernelDirection::kBackward),
      Width,
      BasisDim,
      arguments.axis,
      Canonical ? 1 : 0,
      static_cast<int>(sizeof(index_t)),
      (arguments.one_side ? 1 : 0) | (arguments.smooth ? 2 : 0) |
          (arguments.rotation_gradient != nullptr ? 8 : 0) | (Masked ? 16 : 0),
      arguments.descriptor_stride,
      type_count_class(arguments.type_count),
      workload_size_class(arguments.node_count,
                          properties.multiprocessor_count),
      workload_degree_class(arguments.node_count, arguments.edge_count),
  };
  const auto launch = [&](const LaunchConfig& config, long count) {
    if (config.resource == ResourcePolicy::kOccupancy) {
      launch_backward_variant<Width, BasisDim, index_t, Canonical, Masked, 4>(
          arguments, count, config.threads, stream);
    } else {
      launch_backward_variant<Width, BasisDim, index_t, Canonical, Masked, 2>(
          arguments, count, config.threads, stream);
    }
  };
  const LaunchConfig config = select_launch_config(
      key, properties, arguments.node_count, stream, launch);
  launch(config, arguments.node_count);
  const cudaError_t backward_error = cudaGetLastError();
  if (backward_error != cudaSuccess) {
    return backward_error;
  }
  zero_padding_kernel<Canonical, index_t><<<1, kThreads, 0, stream>>>(
      arguments.node_count, arguments.edge_count,
      static_cast<const index_t*>(arguments.destination_order),
      arguments.destination_row_ptr, arguments.edge_gradient);
  return cudaGetLastError();
}

template <int Width, int BasisDim, typename index_t>
cudaError_t dispatch_forward_topology(const Arguments& arguments,
                                      cudaStream_t stream) {
  if (arguments.canonical && !arguments.masked) {
    return launch_forward<Width, BasisDim, index_t, true, false>(arguments,
                                                                 stream);
  }
  if (arguments.canonical) {
    return launch_forward<Width, BasisDim, index_t, true, true>(arguments,
                                                                stream);
  }
  return launch_forward<Width, BasisDim, index_t, false, true>(arguments,
                                                               stream);
}

template <int Width, int BasisDim, typename index_t>
cudaError_t dispatch_backward_topology(const Arguments& arguments,
                                       cudaStream_t stream) {
  if (arguments.canonical && !arguments.masked) {
    return launch_backward<Width, BasisDim, index_t, true, false>(arguments,
                                                                  stream);
  }
  if (arguments.canonical) {
    return launch_backward<Width, BasisDim, index_t, true, true>(arguments,
                                                                 stream);
  }
  return launch_backward<Width, BasisDim, index_t, false, true>(arguments,
                                                                stream);
}

template <int Width, typename index_t>
cudaError_t dispatch_forward_basis(const Arguments& arguments,
                                   cudaStream_t stream) {
  if (arguments.basis_dim == 4) {
    return dispatch_forward_topology<Width, 4, index_t>(arguments, stream);
  }
#if DEEPMD_ENABLE_DPA1_HIGH_LMAX
  if (arguments.basis_dim == 9) {
    return dispatch_forward_topology<Width, 9, index_t>(arguments, stream);
  }
  if constexpr (Width >= 16 && Width <= 128) {
    if (arguments.basis_dim == 16) {
      return dispatch_forward_topology<Width, 16, index_t>(arguments, stream);
    }
    if (arguments.basis_dim == 25) {
      return dispatch_forward_topology<Width, 25, index_t>(arguments, stream);
    }
  }
#endif
  return cudaErrorInvalidValue;
}

template <int Width, typename index_t>
cudaError_t dispatch_backward_basis(const Arguments& arguments,
                                    cudaStream_t stream) {
  if (arguments.basis_dim == 4) {
    return dispatch_backward_topology<Width, 4, index_t>(arguments, stream);
  }
#if DEEPMD_ENABLE_DPA1_HIGH_LMAX
  if (arguments.basis_dim == 9) {
    return dispatch_backward_topology<Width, 9, index_t>(arguments, stream);
  }
  if constexpr (Width >= 16 && Width <= 128) {
    if (arguments.basis_dim == 16) {
      return dispatch_backward_topology<Width, 16, index_t>(arguments, stream);
    }
    if (arguments.basis_dim == 25) {
      return dispatch_backward_topology<Width, 25, index_t>(arguments, stream);
    }
  }
#endif
  return cudaErrorInvalidValue;
}

template <int Width>
cudaError_t dispatch_forward_index(const Arguments& arguments,
                                   cudaStream_t stream) {
  if (arguments.index_kind == IndexKind::kInt32) {
    return dispatch_forward_basis<Width, int>(arguments, stream);
  }
  if (arguments.index_kind == IndexKind::kUInt32) {
    return dispatch_forward_basis<Width, std::uint32_t>(arguments, stream);
  }
  return dispatch_forward_basis<Width, long>(arguments, stream);
}

template <int Width>
cudaError_t dispatch_backward_index(const Arguments& arguments,
                                    cudaStream_t stream) {
  if (arguments.index_kind == IndexKind::kInt32) {
    return dispatch_backward_basis<Width, int>(arguments, stream);
  }
  if (arguments.index_kind == IndexKind::kUInt32) {
    return dispatch_backward_basis<Width, std::uint32_t>(arguments, stream);
  }
  return dispatch_backward_basis<Width, long>(arguments, stream);
}

// The fold serves only compact canonical graphs: identity destination
// permutation and every storage slot past the physical edge count inactive,
// so the folded force needs no edge mask and no guard-slot clearing.
template <int Width, int BasisDim, typename index_t>
cudaError_t dispatch_backward_force_basis(const Arguments& arguments,
                                          cudaStream_t stream) {
  return launch_backward_force<Width, BasisDim, index_t>(arguments, stream);
}

template <int Width, typename index_t>
cudaError_t dispatch_backward_force_basis_of(const Arguments& arguments,
                                             cudaStream_t stream) {
  if (arguments.basis_dim == 4) {
    return dispatch_backward_force_basis<Width, 4, index_t>(arguments, stream);
  }
#if DEEPMD_ENABLE_DPA1_HIGH_LMAX
  if (arguments.basis_dim == 9) {
    return dispatch_backward_force_basis<Width, 9, index_t>(arguments, stream);
  }
  if constexpr (Width >= 16 && Width <= 128) {
    if (arguments.basis_dim == 16) {
      return dispatch_backward_force_basis<Width, 16, index_t>(arguments,
                                                               stream);
    }
    if (arguments.basis_dim == 25) {
      return dispatch_backward_force_basis<Width, 25, index_t>(arguments,
                                                               stream);
    }
  }
#endif
  return cudaErrorInvalidValue;
}

template <int Width>
cudaError_t dispatch_backward_force_index(const Arguments& arguments,
                                          cudaStream_t stream) {
  if (arguments.index_kind == IndexKind::kInt32) {
    return dispatch_backward_force_basis_of<Width, int>(arguments, stream);
  }
  if (arguments.index_kind == IndexKind::kUInt32) {
    return dispatch_backward_force_basis_of<Width, std::uint32_t>(arguments,
                                                                  stream);
  }
  return dispatch_backward_force_basis_of<Width, long>(arguments, stream);
}

}  // namespace

#define DPA1_COMPRESS_DEFINE_CHANNEL(width)                              \
  cudaError_t launch_forward_c##width(const Arguments& arguments,        \
                                      cudaStream_t stream) {             \
    return dispatch_forward_index<width>(arguments, stream);             \
  }                                                                      \
  cudaError_t launch_backward_c##width(const Arguments& arguments,       \
                                       cudaStream_t stream) {            \
    return dispatch_backward_index<width>(arguments, stream);            \
  }                                                                      \
  cudaError_t launch_backward_force_c##width(const Arguments& arguments, \
                                             cudaStream_t stream) {       \
    return dispatch_backward_force_index<width>(arguments, stream);      \
  }

}  // namespace deepmd_dpa1_compress
