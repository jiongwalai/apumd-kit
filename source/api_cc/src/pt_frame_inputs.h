// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

#include "errors.h"

namespace deepmd {
namespace pt_input {

inline std::int64_t frame_count(size_t ncoord, size_t natoms) {
  if (natoms == 0 && ncoord == 0) {
    return 1;
  }
  if (natoms == 0 || ncoord == 0 || ncoord % (3 * natoms) != 0) {
    throw deepmd_exception("Expected complete coordinate frames in PyTorch.");
  }
  return static_cast<std::int64_t>(ncoord / (3 * natoms));
}

// A cell or parameter array may be shared by all frames. Materialize the
// expanded tensor because some TorchScript models use view() internally.
template <typename T>
c10::optional<torch::Tensor> optional_input(const std::vector<T>& data,
                                            std::int64_t nframes,
                                            std::int64_t width,
                                            torch::TensorOptions options,
                                            torch::Device device,
                                            const char* name,
                                            std::int64_t natoms = -1) {
  if (data.empty()) {
    return c10::nullopt;
  }
  const auto stride = natoms < 0 ? width : natoms * width;
  const auto count = static_cast<std::int64_t>(data.size());
  if (stride <= 0 || (count != stride && count != nframes * stride)) {
    throw deepmd_exception(std::string("Invalid PyTorch input size for ") +
                           name);
  }
  auto value = torch::from_blob(const_cast<T*>(data.data()),
                                {count / stride, stride}, options);
  value = value.to(device).expand({nframes, stride}).contiguous();
  return natoms < 0 ? value : value.view({nframes, natoms, width});
}

// The original neighbor list maps original indices to original indices.
// The mapping is cached across calls, so it must own its storage on CPU.
inline c10::optional<torch::Tensor> compact_mapping(
    const int* mapping,
    const std::vector<int>& fwd_map,
    const std::vector<int>& bkw_map,
    torch::Device device) {
  if (!mapping) {
    return c10::nullopt;
  }
  std::vector<std::int64_t> compact(bkw_map.size());
  for (size_t ii = 0; ii < bkw_map.size(); ++ii) {
    compact[ii] = fwd_map[mapping[bkw_map[ii]]];
  }
  return torch::tensor(compact, torch::kInt64).unsqueeze(0).to(device);
}

}  // namespace pt_input
}  // namespace deepmd
