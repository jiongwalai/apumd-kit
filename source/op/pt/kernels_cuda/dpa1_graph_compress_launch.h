// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host-side launch interface for the geometrically compressed DPA1 CUDA
// descriptor.
//
// The Torch-facing translation unit validates tensors and converts them into
// this plain pointer bundle. Each supported channel width owns one CUDA
// translation unit that instantiates the corresponding forward and backward
// kernels. Keeping this interface free of ATen headers avoids reparsing the
// PyTorch C++ API in every specialization.

#pragma once

#include <cuda_runtime.h>

namespace deepmd_dpa1_compress {

enum class IndexKind : int {
  kInt32 = 0,
  kInt64 = 1,
  kUInt32 = 2,
};

// Fixed-point force epilogue constants, shared by the edge-backward fold in
// the kernel header and the torch-facing operator that launches it. A force
// (or virial) contribution is held as int64 words of 2^-32 eV/A (eV); the
// integer addition is associative, so atomic arrival order cannot change a
// node total and the assembled force is bitwise reproducible. A contribution
// whose magnitude reaches 2^30 (a word of 2^62, half the int64 range) sets
// the node's guard word instead of accumulating, and the epilogue reports
// NaN for that node and its frame; the epilogue additionally rejects any
// final word of magnitude >= 2^62 so that an accumulated overflow cannot
// silently wrap.
constexpr float kForceFixedScale = 4294967296.0f;  // 2^32 words per unit.
constexpr double kForceFixedInverse = 1.0 / 4294967296.0;
constexpr float kForceGuardLimit = 1073741824.0f;  // 2^30.
constexpr long long kForceWordLimit = 1LL << 62;
constexpr int kForceWords = 4;  // x, y, z, guard, per node.

// Concat stores a unit-coordinate polynomial for each (type, interval).
// A zero interval count selects the original strip table and gate.
struct ConcatGrid {
  int intervals = 0;
  int fine = 0;
};

struct Arguments {
  ConcatGrid concat;
  long node_count = 0;
  long edge_count = 0;
  int device = 0;
  int device_major = 0;
  int multiprocessor_count = 0;
  int basis_dim = 4;
  int type_count = 0;
  int axis = 0;
  int type_embedding_dim = 0;
  int descriptor_stride = 0;
  bool one_side = false;
  bool apumd = false;
  bool smooth = false;
  bool canonical = false;
  bool masked = false;
  bool concatenate_type_embedding = false;
  bool write_rotation = false;
  IndexKind index_kind = IndexKind::kInt64;

  float rcut = 0.0f;
  float rcut_smooth = 0.0f;
  float protection = 0.0f;
  float inverse_neighbors = 0.0f;
  float lower = 0.0f;
  float upper = 0.0f;
  float table_max = 0.0f;
  float stride0 = 0.0f;
  float stride1 = 0.0f;

  const float* edge_vec = nullptr;
  const void* edge_index = nullptr;
  const bool* edge_mask = nullptr;
  const void* destination_order = nullptr;
  const long* destination_row_ptr = nullptr;
  const long* atype = nullptr;
  const float* type_embedding = nullptr;
  const float* average = nullptr;
  const float* inverse_stddev = nullptr;
  const float* degree_gain = nullptr;
  const float* table = nullptr;
  const float* gate_table = nullptr;

  const float* descriptor_gradient = nullptr;
  const float* rotation_gradient = nullptr;
  const float* moment = nullptr;

  float* descriptor = nullptr;
  float* rotation = nullptr;
  float* moment_out = nullptr;
  float* edge_gradient = nullptr;

  // Fixed-point force fold (canonical, unmasked graphs only). A tiled caller
  // (the fused energy-force operator) sets node_begin and passes row-local
  // descriptor / moment / cotangent buffers plus a row pointer slice, while
  // atype and the edge axis stay system-wide because source lookups index
  // them with absolute node ids.
  long node_begin = 0;
  long long* force_fixed = nullptr;       // (N, 4) x/y/z/guard words.
  long long* node_virial_fixed = nullptr; // (N, 9) source-part virial.

  // Folded / slotted scan selection (P2b.2): one word of the per-graph type
  // bitmap (bit t set when a node of type t is present), written by a
  // prologue kernel before the scans so the choice never leaves the device
  // and a captured launch sequence stays valid. Null keeps every scan on the
  // pairwise per-edge gate lookup.
  const unsigned int* type_present = nullptr;
  // Bond-vector L2 prefetch (P2b.3): the host sets it for a canonical graph
  // whose edge storage exceeds the device's L2 cache, and the scans then
  // request each row's vectors into L2 ahead of the walk. A cache hint
  // cannot change a result.
  bool prefetch_bonds = false;
  // S1 small radial table: when non-null, the scans read the quintic
  // coefficients of every (row, channel) slot from this packed
  // mixed-precision layout -- one 16-byte word per channel holding c0/c1 as
  // fp32 and c2..c5 as fp16 -- instead of the fp32 rows of ``table``; the
  // segment bounds and strides above then describe the coarser two-segment
  // grid of that table. Null keeps the production fp32 path, bit for bit.
  const void* table_small = nullptr;

  // The empty neighbor slots of the TF backend (APUMD models converted from
  // a TensorFlow graph): when ``pad_moment`` is non-null it holds
  // ``type_count`` rows of ``BasisDim * width`` floats, already scaled by
  // ``inverse_neighbors``, and every empty slot of a destination row -- the
  // slot count ``neighbor_slots`` minus the row's edge count -- adds its
  // center type's row to the moment. The backward needs nothing more: the
  // term does not depend on the coordinates, and the moment the forward
  // stores carries it. A null pointer keeps every scan bit for bit.
  const float* pad_moment = nullptr;
  float neighbor_slots = 0.0f;

  // The node count of the whole graph under a tiled caller, whose rows reach
  // the source nodes of every tile; zero stands for ``node_count``.
  long system_node_count = 0;
};

/// Read a ``0``/``1`` environment flag of the compress scans. An unset or
/// empty value keeps ``default_value``; any other value counts as set, with
/// ``0`` alone meaning off.
inline bool compress_env_flag(const char* name, bool default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return default_value;
  }
  return value[0] != '0';
}

/// The type count of a gate table (P3.6): ``T`` rows for a one-sided gate
/// and ``T^2`` rows for the type-pair gate. Every operator of the compressed
/// scans derives the pair stride ``center * T + neighbor`` from this one
/// source -- the gate table is the indexed artifact. Returns zero when the
/// row count fits neither shape.
inline int gate_table_type_count(long gate_rows, bool one_side) {
  if (gate_rows <= 0) {
    return 0;
  }
  if (one_side) {
    return static_cast<int>(gate_rows);
  }
  const int root = static_cast<int>(
      0.5 + sqrt(static_cast<double>(gate_rows)));
  return static_cast<long>(root) * root == gate_rows ? root : 0;
}

/// Upper bound of ``axis_neuron`` the compressed scans serve (P3.1): the
/// first M_2 moment columns stage in dynamic shared memory, so the bound is
/// the staging sheet of a 256-thread block -- eight warps of BasisDim * axis
/// floats each, 16 KB at the cap with lmax = 1 -- which every supported
/// architecture seats beside the kernels' static shared allocations.
constexpr int kMaxAxis = 128;

/// Whether the scans prefetch a graph's bond vectors into L2 (P2b.3): a
/// canonical unmasked graph whose edge storage exceeds the device's L2
/// streams its bonds, so its rows request their lines ahead of the walk.
/// ``DP_COMPRESS_PREFETCH_BONDS`` forces the choice (``0`` off, ``1``
/// always) for measurement; the auto rule follows the DPA4C one.
inline bool compress_prefetches_bonds(bool canonical_unmasked,
                                      long edge_count,
                                      long l2_cache_bytes) {
  const char* forced = std::getenv("DP_COMPRESS_PREFETCH_BONDS");
  if (forced != nullptr && *forced != '\0') {
    return forced[0] != '0';
  }
  return canonical_unmasked &&
         edge_count * 3 * static_cast<long>(sizeof(float)) > l2_cache_bytes;
}

#define DPA1_COMPRESS_FOR_EACH_CHANNEL(macro) \
  macro(8) macro(16) macro(32) macro(64) macro(128) macro(256)

#define DPA1_COMPRESS_DECLARE_CHANNEL(width)                       \
  cudaError_t launch_forward_c##width(const Arguments& arguments,  \
                                      cudaStream_t stream);        \
  cudaError_t launch_backward_c##width(const Arguments& arguments, \
                                       cudaStream_t stream);       \
  cudaError_t launch_backward_force_c##width(const Arguments& arguments, \
                                             cudaStream_t stream);

/// Write the per-graph type bitmap (P2b.2): one word, bit ``t`` set when a
/// node of type ``t`` is present among the first ``node_count`` entries of
/// ``atype``. The scans read it on the device and pick the folded / slotted
/// candidate themselves, so the choice never leaves the device and a
/// captured launch sequence stays valid. Types of 32 and beyond cannot enter
/// the bitmap; a caller that passes them must not enable the variants.
void launch_type_present(long node_count,
                         const long* atype,
                         unsigned int* present,
                         cudaStream_t stream);

DPA1_COMPRESS_FOR_EACH_CHANNEL(DPA1_COMPRESS_DECLARE_CHANNEL)

#undef DPA1_COMPRESS_DECLARE_CHANNEL

}  // namespace deepmd_dpa1_compress
