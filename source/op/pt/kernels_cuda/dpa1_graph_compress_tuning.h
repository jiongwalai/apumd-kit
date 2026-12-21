// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Runtime resource selection for the compressed DPA1 CUDA kernels.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace deepmd::dpa1_compress_tuning {

enum class ResourcePolicy : int {
  kBalanced = 0,
  kOccupancy = 1,
};

enum class KernelDirection : int {
  kForward = 0,
  kBackward = 1,
};

struct LaunchConfig {
  ResourcePolicy resource;
  int threads;
  /// Warps sharing one destination row (P2.3). One keeps the register path
  /// and the bits of the unsplit kernel; two and four shorten the row scan
  /// of a small system that leaves the device partly idle. Eight (P2b.1)
  /// serves the smallest systems -- one 256-thread block then holds exactly
  /// one row. Offered for the half-warp widths only, and only as 256-thread
  /// blocks for the eight-warp split.
  int row_split = 1;
};

struct DeviceProperties {
  int major;
  int multiprocessor_count;
};

struct TuningKey {
  int device;
  int direction;
  int width;
  int basis_dim;
  int axis;
  int canonical;
  int index_bytes;
  int model_flags;
  int model_stride;
  int type_class;
  int size_class;
  int degree_class;

  bool operator==(const TuningKey& other) const {
    return device == other.device && direction == other.direction &&
           width == other.width && basis_dim == other.basis_dim &&
           axis == other.axis && canonical == other.canonical &&
           index_bytes == other.index_bytes &&
           model_flags == other.model_flags &&
           model_stride == other.model_stride &&
           type_class == other.type_class && size_class == other.size_class &&
           degree_class == other.degree_class;
  }
};

struct TuningKeyHash {
  std::size_t operator()(const TuningKey& key) const {
    std::size_t value = 0;
    const std::array<int, 12> fields = {
        key.device,       key.direction,  key.width,       key.basis_dim,
        key.axis,         key.canonical,  key.index_bytes, key.model_flags,
        key.model_stride, key.type_class, key.size_class,  key.degree_class};
    for (const int field : fields) {
      value ^=
          std::hash<int>{}(field) + 0x9e3779b9 + (value << 6) + (value >> 2);
    }
    return value;
  }
};

inline std::mutex& tuning_cache_mutex() {
  static std::mutex mutex;
  return mutex;
}

inline std::unordered_map<TuningKey, LaunchConfig, TuningKeyHash>&
tuning_cache() {
  static std::unordered_map<TuningKey, LaunchConfig, TuningKeyHash> cache;
  return cache;
}

/// Words that identify the device a tuning table was measured on: its
/// compute capability, multiprocessors, L2 size, register and shared-memory
/// budgets, thread and block limits, bus width and clocks. A table installed
/// on another device is ignored (the runtime scan re-decides).
inline std::vector<int64_t> tuning_device_fingerprint(int device) {
  const cudaDeviceAttr attributes[] = {
      cudaDevAttrComputeCapabilityMajor,
      cudaDevAttrComputeCapabilityMinor,
      cudaDevAttrMultiProcessorCount,
      cudaDevAttrL2CacheSize,
      cudaDevAttrMaxRegistersPerMultiprocessor,
      cudaDevAttrMaxSharedMemoryPerMultiprocessor,
      cudaDevAttrMaxSharedMemoryPerBlockOptin,
      cudaDevAttrMaxThreadsPerMultiProcessor,
      cudaDevAttrMaxBlocksPerMultiprocessor,
      cudaDevAttrGlobalMemoryBusWidth,
      cudaDevAttrMemoryClockRate,
      cudaDevAttrClockRate};
  std::vector<int64_t> fingerprint;
  for (const cudaDeviceAttr attribute : attributes) {
    int value = 0;
    if (cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess) {
      (void)cudaGetLastError();
      return {};
    }
    fingerprint.push_back(value);
  }
  return fingerprint;
}

/// First word of a launch-tuning table, which also names its layout: the
/// fingerprint of the measuring device, the entry count, and one entry of
/// the twelve TuningKey fields followed by its (resource, threads,
/// row_split) choice.
constexpr int64_t kTuningTableMagic = 0x4C545431;
/// Words per table entry: the TuningKey fields, then the choice.
constexpr size_t kTuningEntryWords = 15;

/// How a canonical compressed inference step assembles its force (P3.9).
/// The fold accumulates 2^32 fixed-point words inside the compress backward
/// -- bitwise reproducible, one operator fewer, but its extra in-scan work
/// costs more than the separate gather saves on a large run (V100 @100k:
/// +0.42 ms backward against -0.16 ms of force/virial assembly). The gather
/// materializes the per-edge gradient and reduces it over the dual CSR
/// (``canonical_edge_force_virial``), which needs the real source CSR.
enum class ForceRoute : int {
  kFold = 0,
  kGather = 1,
};

/// Marker of the force-route section a launch-tuning table may append after
/// its launch entries (P3.9): the marker, the word count (one route per
/// workload size class, in class order), and the routes themselves.
constexpr int64_t kForceRouteSectionMagic = 0x52545431;
constexpr size_t kForceRouteClasses = 3;

/// Measured force-assembly routes of a device, one per workload size class
/// (P3.9); ``kRouteUnset`` leaves the class on the dispatch rules.
constexpr int kRouteUnset = -1;
inline std::mutex& force_route_mutex() {
  static std::mutex mutex;
  return mutex;
}
inline std::unordered_map<int, std::array<int, kForceRouteClasses>>&
force_route_cache() {
  static std::unordered_map<int, std::array<int, kForceRouteClasses>> cache;
  return cache;
}

/// Install measured force routes for ``device`` (P3.9), one per size class
/// with ``kRouteUnset`` meaning "keep the rules". Returns the number of
/// classes installed.
inline int install_force_routes(
    int device, const std::array<int, kForceRouteClasses>& routes) {
  const std::lock_guard<std::mutex> lock(force_route_mutex());
  force_route_cache()[device] = routes;
  int installed = 0;
  for (const int route : routes) {
    if (route != kRouteUnset) {
      ++installed;
    }
  }
  return installed;
}

/// Serialize the measured entries of the cache of ``device`` (P2.3): the
/// table a freeze-time pass saves next to its artifact; empty when nothing
/// was measured.
inline std::vector<int64_t> dump_tuning_table(int device) {
  const std::lock_guard<std::mutex> lock(tuning_cache_mutex());
  std::vector<int64_t> fingerprint = tuning_device_fingerprint(device);
  if (fingerprint.empty()) {
    return {};
  }
  std::vector<int64_t> table;
  for (const auto& entry : tuning_cache()) {
    if (entry.first.device != device) {
      continue;
    }
    if (table.empty()) {
      table.push_back(kTuningTableMagic);
      table.insert(table.end(), fingerprint.begin(), fingerprint.end());
      table.push_back(0);  // entry count, fixed below.
    }
    const TuningKey& key = entry.first;
    const int64_t fields[12] = {
        key.device,      key.direction,  key.width,       key.basis_dim,
        key.axis,        key.canonical,  key.index_bytes, key.model_flags,
        key.model_stride, key.type_class, key.size_class,  key.degree_class};
    table.insert(table.end(), fields, fields + 12);
    table.push_back(static_cast<int64_t>(entry.second.resource));
    table.push_back(entry.second.threads);
    table.push_back(entry.second.row_split);
  }
  if (!table.empty()) {
    table[13] =
        static_cast<int64_t>((table.size() - 14) / kTuningEntryWords);
  }
  // The force-route section (P3.9): the measured routes of the device ride
  // the same table and the same DP_COMPRESS_LAUNCH_TABLE file. It is
  // appended only when a route was measured (an all-unset section carries
  // no information), and an install of a table without one clears nothing.
  {
    const std::lock_guard<std::mutex> lock(force_route_mutex());
    const auto& cache = force_route_cache();
    const auto measured = cache.find(device);
    if (measured != cache.end()) {
      if (table.empty()) {
        table.push_back(kTuningTableMagic);
        table.insert(table.end(), fingerprint.begin(), fingerprint.end());
        table.push_back(0);  // no launch entries.
      }
      table.push_back(kForceRouteSectionMagic);
      for (const int route : measured->second) {
        table.push_back(route);
      }
    }
  }
  return table;
}

/// Install a table measured on this device (P2.3): pre-seeds the runtime
/// cache so a deployment evaluates with the launch configurations its
/// freeze measured, without re-timing on first use. Returns the number of
/// installed entries (launch entries plus force-route classes, P3.9); a
/// malformed table or one of another fingerprint installs nothing.
inline int install_tuning_table(const std::vector<int64_t>& table) {
  const size_t launch_words = 14;
  if (table.size() < launch_words || table[0] != kTuningTableMagic ||
      table[13] < 0) {
    return 0;
  }
  const size_t entry_words =
      launch_words + kTuningEntryWords * static_cast<size_t>(table[13]);
  // The force-route section (P3.9) is optional and comes last.
  const bool has_routes =
      table.size() == entry_words + 1 + kForceRouteClasses &&
      table[entry_words] == kForceRouteSectionMagic;
  if (table.size() != entry_words &&
      table.size() != entry_words + 1 + kForceRouteClasses) {
    return 0;
  }
  if (has_routes) {
    for (size_t route = 0; route < kForceRouteClasses; ++route) {
      const int64_t value = table[entry_words + 1 + route];
      if (value != kRouteUnset && value != static_cast<int64_t>(ForceRoute::kFold) &&
          value != static_cast<int64_t>(ForceRoute::kGather)) {
        return 0;
      }
    }
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  const std::vector<int64_t> fingerprint = tuning_device_fingerprint(device);
  if (fingerprint.empty() ||
      !std::equal(fingerprint.begin(), fingerprint.end(), table.begin() + 1)) {
    return 0;
  }
  int installed = 0;
  if (has_routes) {
    std::array<int, kForceRouteClasses> routes{};
    for (size_t route = 0; route < kForceRouteClasses; ++route) {
      routes[route] = static_cast<int>(table[entry_words + 1 + route]);
    }
    installed += install_force_routes(device, routes);
  }
  const std::lock_guard<std::mutex> lock(tuning_cache_mutex());
  auto& cache = tuning_cache();
  for (int64_t entry = 0; entry < table[13]; ++entry) {
    const int64_t* slot =
        table.data() + 14 + kTuningEntryWords * static_cast<size_t>(entry);
    const int resource = static_cast<int>(slot[12]);
    const int threads = static_cast<int>(slot[13]);
    const int row_split = static_cast<int>(slot[14]);
    if (resource != static_cast<int>(ResourcePolicy::kBalanced) &&
        resource != static_cast<int>(ResourcePolicy::kOccupancy)) {
      continue;
    }
    if (threads != 128 && threads != 256) {
      continue;
    }
    if (row_split != 1 && row_split != 2 && row_split != 4 && row_split != 8) {
      continue;
    }
    // The eight-warp split needs the eight warps of a 256-thread block to
    // hold its row (P2b.1); a table that names it with 128-thread blocks is
    // malformed for that entry.
    if (row_split == 8 && threads != 256) {
      continue;
    }
    TuningKey key;
    key.device = static_cast<int>(slot[0]);
    key.direction = static_cast<int>(slot[1]);
    key.width = static_cast<int>(slot[2]);
    key.basis_dim = static_cast<int>(slot[3]);
    key.axis = static_cast<int>(slot[4]);
    key.canonical = static_cast<int>(slot[5]);
    key.index_bytes = static_cast<int>(slot[6]);
    key.model_flags = static_cast<int>(slot[7]);
    key.model_stride = static_cast<int>(slot[8]);
    key.type_class = static_cast<int>(slot[9]);
    key.size_class = static_cast<int>(slot[10]);
    key.degree_class = static_cast<int>(slot[11]);
    if (key.device != device) {
      continue;
    }
    cache[key] = {static_cast<ResourcePolicy>(resource), threads, row_split};
    ++installed;
  }
  return installed;
}

inline LaunchConfig architecture_fallback(const DeviceProperties& properties) {
  if (properties.major >= 9) {
    if (properties.multiprocessor_count <= 80) {
      return {ResourcePolicy::kOccupancy, 256};
    }
    return {ResourcePolicy::kBalanced, 256};
  }
  if (properties.major == 8) {
    return {ResourcePolicy::kBalanced, 256};
  }
  if (properties.major == 7) {
    return {ResourcePolicy::kBalanced, 128};
  }
  return {ResourcePolicy::kBalanced, 256};
}

inline int workload_size_class(long node_count, int multiprocessor_count) {
  const long nodes_per_sm = node_count / std::max(multiprocessor_count, 1);
  if (nodes_per_sm < 8) {
    return 0;
  }
  if (nodes_per_sm < 64) {
    return 1;
  }
  return 2;
}

/// The dispatch rule when no measurement speaks (P3.9): the fold, at every
/// size. The two assemblies measured within two percent of each other on a
/// synthetic 97k-node / 11M-edge V100 graph (fold ahead by 0.14 ms) while
/// the real-model P2b measurement found the gather ahead by ~0.3 ms at
/// 100k -- the winner is a per-model, per-device property, so the rule
/// stays on the fold (deterministic, no source-CSR dependency) and the
/// freeze-time route table carries the measured departures.
inline ForceRoute force_route_rule(long node_count, int multiprocessor_count) {
  (void)node_count;
  (void)multiprocessor_count;
  return ForceRoute::kFold;
}

/// Resolve the force-assembly route of one evaluation (P3.9): a
/// deterministic request or a missing source CSR keeps the fold (the gather
/// reads the CSR; a placeholder from DP_EXP_SKIP_SOURCE_CSR must not reach
/// it), an installed per-device table wins for its size class, and the
/// dispatch rule decides the rest. The route never changes a value's
/// convention -- force and frame virial agree between the routes to their
/// summation order, and a per-atom-virial request stays on the fold's
/// destination attribution (the gather's is source-attributed).
inline ForceRoute resolve_force_route(int device,
                                      long node_count,
                                      int multiprocessor_count,
                                      bool has_source_csr,
                                      bool deterministic) {
  if (deterministic || !has_source_csr) {
    return ForceRoute::kFold;
  }
  const int size_class =
      workload_size_class(node_count, multiprocessor_count);
  {
    const std::lock_guard<std::mutex> lock(force_route_mutex());
    const auto& cache = force_route_cache();
    const auto measured = cache.find(device);
    if (measured != cache.end() &&
        measured->second[size_class] != kRouteUnset) {
      return static_cast<ForceRoute>(measured->second[size_class]);
    }
  }
  return force_route_rule(node_count, multiprocessor_count);
}

inline int workload_degree_class(long node_count, long edge_count) {
  const long degree = edge_count / std::max(node_count, 1L);
  if (degree < 32) {
    return 0;
  }
  if (degree < 128) {
    return 1;
  }
  return 2;
}

inline int type_count_class(int type_count) {
  if (type_count <= 4) {
    return 0;
  }
  if (type_count <= 16) {
    return 1;
  }
  return 2;
}

template <typename LaunchFunction>
LaunchConfig select_launch_config(const TuningKey& key,
                                  const DeviceProperties& properties,
                                  long node_count,
                                  cudaStream_t stream,
                                  const LaunchFunction& launch) {
  const LaunchConfig fallback = architecture_fallback(properties);

  std::lock_guard<std::mutex> lock(tuning_cache_mutex());
  auto& cache = tuning_cache();
  const auto cached = cache.find(key);
  if (cached != cache.end()) {
    return cached->second;
  }

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture_error =
      cudaStreamIsCapturing(stream, &capture_status);
  if (capture_error != cudaSuccess ||
      capture_status != cudaStreamCaptureStatusNone) {
    return fallback;
  }
  if (node_count < 128) {
    cache.emplace(key, fallback);
    return fallback;
  }

  const long sample_node_count = std::min(
      node_count,
      std::max(4096L, static_cast<long>(properties.multiprocessor_count) * 64));
  // The candidate grid (P2.3): the four legacy policies at a row split of
  // one, plus the split variants for a small workload (fewer rows than a
  // few per multiprocessor), where sharing each row's edges between warps
  // shortens the scan; a throughput-sized system fills the device with one
  // warp per row already and keeps the legacy candidates alone.
  std::vector<LaunchConfig> candidates = {
      {ResourcePolicy::kBalanced, 128, 1},
      {ResourcePolicy::kBalanced, 256, 1},
      {ResourcePolicy::kOccupancy, 128, 1},
      {ResourcePolicy::kOccupancy, 256, 1},
  };
  if (key.size_class == 0 && key.direction != static_cast<int>(KernelDirection::kBackward)) {
    // The legacy (non-fold) backward keeps its single-warp contract.
    candidates.push_back({ResourcePolicy::kBalanced, 128, 2});
    candidates.push_back({ResourcePolicy::kBalanced, 256, 2});
    candidates.push_back({ResourcePolicy::kOccupancy, 128, 2});
    candidates.push_back({ResourcePolicy::kBalanced, 128, 4});
    candidates.push_back({ResourcePolicy::kBalanced, 256, 4});
    // The eight-warp split (P2b.1): only 256-thread blocks hold a whole
    // eight-warp row, so it offers no 128-thread candidates.
    candidates.push_back({ResourcePolicy::kBalanced, 256, 8});
    candidates.push_back({ResourcePolicy::kOccupancy, 256, 8});
  }
  constexpr int kRepetitions = 2;

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  if (cudaEventCreate(&start) != cudaSuccess ||
      cudaEventCreate(&stop) != cudaSuccess) {
    if (start != nullptr) {
      cudaEventDestroy(start);
    }
    if (stop != nullptr) {
      cudaEventDestroy(stop);
    }
    cache.emplace(key, fallback);
    return fallback;
  }

  LaunchConfig best = fallback;
  float best_milliseconds = std::numeric_limits<float>::infinity();
  for (const LaunchConfig& candidate : candidates) {
    launch(candidate, sample_node_count);
    if (cudaPeekAtLastError() != cudaSuccess ||
        cudaEventRecord(start, stream) != cudaSuccess) {
      continue;
    }
    for (int repetition = 0; repetition < kRepetitions; ++repetition) {
      launch(candidate, sample_node_count);
    }
    if (cudaPeekAtLastError() != cudaSuccess ||
        cudaEventRecord(stop, stream) != cudaSuccess ||
        cudaEventSynchronize(stop) != cudaSuccess) {
      continue;
    }
    float milliseconds = 0.0f;
    if (cudaEventElapsedTime(&milliseconds, start, stop) == cudaSuccess) {
      milliseconds /= kRepetitions;
      if (milliseconds < best_milliseconds) {
        best_milliseconds = milliseconds;
        best = candidate;
      }
    }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cache.emplace(key, best);
  return best;
}

}  // namespace deepmd::dpa1_compress_tuning
