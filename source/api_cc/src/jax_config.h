// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <vector>

namespace deepmd {
namespace jax_config {

// The JAX backend uses the TensorFlow C API, without C++ protobuf bindings.
inline std::vector<std::uint8_t> session_config(int intra, int inter) {
  std::vector<std::uint8_t> config;
  // get_env_nthreads returns nonnegative int32 values. ConfigProto stores
  // each as a varint, including a single zero byte for automatic sizing.
  const auto append_varint = [&config](std::uint32_t value) {
    while (value >= 0x80) {
      config.push_back(static_cast<std::uint8_t>((value & 0x7f) | 0x80));
      value >>= 7;
    }
    config.push_back(static_cast<std::uint8_t>(value));
  };
  config.push_back(0x10);  // intra_op_parallelism_threads
  append_varint(intra);
  config.push_back(0x28);  // inter_op_parallelism_threads
  append_varint(inter);

  // The fixed suffix encodes GPUOptions (memory fraction 0.9 as a
  // little-endian double, allow_growth=true) and allow_soft_placement=true.
  config.insert(config.end(), {0x32, 0x0b, 0x09, 0xcd, 0xcc, 0xcc, 0xcc, 0xcc,
                               0xcc, 0xec, 0x3f, 0x20, 0x01, 0x38, 0x01});
  return config;
}

}  // namespace jax_config
}  // namespace deepmd
