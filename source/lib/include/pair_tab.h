// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <vector>

namespace deepmd {

template <typename FPTYPE>
void pair_tab_cpu(FPTYPE* energy,
                  FPTYPE* force,
                  FPTYPE* virial,
                  const double* table_info,
                  const double* table_data,
                  const FPTYPE* rij,
                  const FPTYPE* scale,
                  const int* type,
                  const int* nlist,
                  const int* natoms,
                  const std::vector<int>& sel_a,
                  const std::vector<int>& sel_r);

#if GOOGLE_CUDA
/**
 * @brief Evaluate a tabulated pair potential on the GPU, with the force and
 *        the atom virial, mirroring pair_tab_cpu.
 *
 * @tparam FPTYPE float or double
 * @param[out] energy Per-atom pair energy of the local atoms, in device
 *                memory.
 * @param[out] force Atomic forces of all atoms, including ghost atoms, in
 *                device memory.
 * @param[out] virial Atom virial of all atoms, including ghost atoms, in
 *                device memory.
 * @param[in] table_info Table info (rmin, hh, nspline, ntypes), in host
 *                memory.
 * @param[in] table_data Table data, in device memory.
 * @param[in] rij Distances from the local atoms to their neighbors, in device
 *                memory.
 * @param[in] scale Scaling factor of the local atoms, in device memory.
 * @param[in] type Atom types of all atoms, in device memory.
 * @param[in] nlist Neighbor list of the local atoms, in device memory.
 * @param[in] natoms Number of atoms, in host memory.
 * @param[in] nframes The number of frames.
 * @param[in] sel_a Number of neighbors of each type selected by the descriptor.
 * @param[in] sel_r Number of neighbors of each type selected by the fitting.
 * @throws deepmd_exception When a distance falls below the lower boundary of
 *                          the table.
 */
template <typename FPTYPE>
void pair_tab_gpu(FPTYPE* energy,
                  FPTYPE* force,
                  FPTYPE* virial,
                  const double* table_info,
                  const double* table_data,
                  const FPTYPE* rij,
                  const FPTYPE* scale,
                  const int* type,
                  const int* nlist,
                  const int* natoms,
                  const int nframes,
                  const std::vector<int>& sel_a,
                  const std::vector<int>& sel_r);
#endif  // GOOGLE_CUDA

}  // namespace deepmd
