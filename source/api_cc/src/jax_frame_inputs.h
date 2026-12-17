// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "errors.h"

namespace deepmd {
namespace jax_input {

inline int frame_count(size_t ncoord, size_t nall, int nghost) {
  if (nghost < 0 || static_cast<size_t>(nghost) > nall) {
    throw deepmd_exception("Invalid JAX ghost count.");
  }
  if (nall == 0 && ncoord == 0) {
    return 1;
  }
  if (nall == 0 || ncoord == 0 || ncoord % 3 != 0 || ncoord / 3 % nall != 0 ||
      ncoord / 3 / nall > std::numeric_limits<int>::max()) {
    throw deepmd_exception("Expected complete coordinate frames in JAX.");
  }
  return static_cast<int>(ncoord / 3 / nall);
}

// The type, neighbor and mapping arrays describe one topology for all frames.
template <typename T>
void repeat_frame(std::vector<T>& values, int nframes) {
  const size_t width = values.size();
  if (width == 0 || nframes == 1) {
    return;
  }
  if (nframes < 1 || values.max_size() / width < static_cast<size_t>(nframes)) {
    throw deepmd_exception("Invalid JAX frame count.");
  }
  values.resize(width * nframes);
  for (int ff = 1; ff < nframes; ++ff) {
    std::copy_n(values.begin(), width, values.begin() + ff * width);
  }
}

// Only allocate storage for a shared parameter. Atom parameters still include
// excluded local atoms here, because selection uses their original indices.
template <typename T>
const std::vector<T>& parameter(const std::vector<T>& values,
                                size_t width,
                                int nframes,
                                const char* name,
                                std::vector<T>& storage) {
  if (nframes <= 0 || width > values.max_size() / nframes ||
      (values.size() != width && values.size() != width * nframes)) {
    throw deepmd_exception(std::string("Invalid JAX input size for ") + name);
  }
  if (values.size() == width * nframes) {
    return values;
  }
  storage = values;
  repeat_frame(storage, nframes);
  return storage;
}

// Padding belongs at the end of each frame, not at the end of the batch.
template <typename T>
void resize_frames(std::vector<T>& values, int nframes, size_t width) {
  if (nframes <= 0 || values.size() % nframes != 0 ||
      width > values.max_size() / nframes) {
    throw deepmd_exception("Invalid JAX frame layout.");
  }
  const size_t old_width = values.size() / nframes;
  if (nframes == 1 || width == old_width) {
    values.resize(width * nframes);
    return;
  }
  std::vector<T> result(width * nframes);
  for (int ff = 0; ff < nframes; ++ff) {
    std::copy_n(values.begin() + ff * old_width, std::min(width, old_width),
                result.begin() + ff * width);
  }
  values.swap(result);
}

}  // namespace jax_input
}  // namespace deepmd
