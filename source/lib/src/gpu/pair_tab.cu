// SPDX-License-Identifier: LGPL-3.0-or-later
#if GOOGLE_CUDA
#include <math.h>

#include <mutex>
#include <string>
#include <vector>

#include "device.h"
#include "errors.h"
#include "pair_tab.h"

// One block per local atom. The threads of a block scan the neighbor slots of
// the atom, reduce the terms of the center atom in shared memory, and
// accumulate the terms of the neighbors with atomics, as a neighbor is shared
// by several center atoms.
template <typename FPTYPE, int TPB_>
__global__ void pair_tab_deriv_wrt_center_atom(
    FPTYPE* energy,
    FPTYPE* force,
    FPTYPE* virial,
    const double* table_data,
    const double rmin,
    const double hi,
    const FPTYPE* rij,
    const FPTYPE* scale,
    const int* type,
    const int* nlist,
    const int* slot_type,
    int* err_flag,
    const int nloc,
    const int nall,
    const int nnei,
    const int ntypes,
    const int nspline) {
  __shared__ double data[13][TPB_];
  const int_64 bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int_64 kk = bid / nloc;  // frame index
  const int_64 ll = bid % nloc;  // atom index
  const int i_type = type[kk * nall + ll];
  const double i_scale = scale[bid];
  double e_loc = 0.;
  double f_loc[3] = {0., 0., 0.};
  double v_loc[9] = {0.};
  for (int ss = tid; ss < nnei; ss += TPB_) {
    const int j_idx = nlist[bid * nnei + ss];
    if (j_idx < 0) {
      continue;
    }
    double dr[3];
    for (int dd = 0; dd < 3; ++dd) {
      dr[dd] = rij[(bid * nnei + ss) * 3 + dd];
    }
    const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    double uu = (sqrt(r2) - rmin) * hi;
    if (uu < 0.) {
      // the host raises the error of the CPU path
      atomicExch(err_flag, 1);
      continue;
    }
    int idx = uu;
    if (idx >= nspline) {
      continue;
    }
    uu -= idx;
    const double* tab =
        table_data + (i_type * ntypes + slot_type[ss]) * 4 * nspline + 4 * idx;
    const double a3 = tab[0];
    const double a2 = tab[1];
    const double a1 = tab[2];
    const double a0 = tab[3];
    const double etmp = (a3 * uu + a2) * uu + a1;
    const double ener = etmp * uu + a0;
    double fscale = (2. * a3 * uu + a2) * uu + etmp;
    fscale *= -hi;
    const double ri = 1. / sqrt(r2);
    e_loc += 0.5 * ener;
    double v_pair[9];
    for (int dd0 = 0; dd0 < 3; ++dd0) {
      for (int dd1 = 0; dd1 < 3; ++dd1) {
        v_pair[dd0 * 3 + dd1] =
            0.5 * fscale * dr[dd0] * dr[dd1] * ri * 0.5 * i_scale;
        v_loc[dd0 * 3 + dd1] += v_pair[dd0 * 3 + dd1];
      }
    }
    for (int dd = 0; dd < 3; ++dd) {
      f_loc[dd] -= fscale * dr[dd] * ri * 0.5 * i_scale;
    }
    const int_64 j_all = kk * nall + j_idx;
    for (int dd = 0; dd < 3; ++dd) {
      atomicAdd(force + j_all * 3 + dd,
                (FPTYPE)(fscale * dr[dd] * ri * 0.5 * i_scale));
    }
    for (int mm = 0; mm < 9; ++mm) {
      atomicAdd(virial + j_all * 9 + mm, (FPTYPE)v_pair[mm]);
    }
  }
  data[0][tid] = e_loc;
  for (int dd = 0; dd < 3; ++dd) {
    data[1 + dd][tid] = f_loc[dd];
  }
  for (int mm = 0; mm < 9; ++mm) {
    data[4 + mm][tid] = v_loc[mm];
  }
  __syncthreads();
  // do reduction in shared memory
  for (int ii = TPB_ >> 1; ii > 0; ii >>= 1) {
    if (tid < ii) {
      for (int mm = 0; mm < 13; ++mm) {
        data[mm][tid] += data[mm][tid + ii];
      }
    }
    __syncthreads();
  }
  // write result for this block to global memory; the force and the virial of
  // the center atom also take the terms of the other blocks
  if (tid == 0) {
    energy[bid] = (FPTYPE)data[0][0];
    const int_64 i_all = kk * nall + ll;
    for (int dd = 0; dd < 3; ++dd) {
      atomicAdd(force + i_all * 3 + dd, (FPTYPE)data[1 + dd][0]);
    }
    for (int mm = 0; mm < 9; ++mm) {
      atomicAdd(virial + i_all * 9 + mm, (FPTYPE)data[4 + mm][0]);
    }
  }
}

namespace deepmd {
namespace {
// The type of every neighbor slot follows from the selections alone, so it is
// uploaded once per selection.
struct PairTabSlotType {
  std::mutex mtx;
  std::vector<int> sel_a;
  std::vector<int> sel_r;
  int* slot_type = nullptr;
  int nnei = 0;
};

PairTabSlotType& pair_tab_slot_type() {
  static PairTabSlotType st;
  return st;
}

int* pair_tab_err_flag() {
  static int* flag = nullptr;
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  if (flag == nullptr) {
    DPErrcheck(cudaMalloc(&flag, sizeof(int)));
  }
  return flag;
}

inline void pair_tab_cum_sum(std::vector<int>& sec,
                             const std::vector<int>& n_sel) {
  sec.resize(n_sel.size() + 1);
  sec[0] = 0;
  for (unsigned ii = 1; ii < sec.size(); ++ii) {
    sec[ii] = sec[ii - 1] + n_sel[ii - 1];
  }
}

template <typename FPTYPE, int TPB_>
void pair_tab_gpu_launch(const int nblocks,
                         FPTYPE* energy,
                         FPTYPE* force,
                         FPTYPE* virial,
                         const double* table_data,
                         const double rmin,
                         const double hi,
                         const FPTYPE* rij,
                         const FPTYPE* scale,
                         const int* type,
                         const int* nlist,
                         const int* slot_type,
                         int* err_flag,
                         const int nloc,
                         const int nall,
                         const int nnei,
                         const int ntypes,
                         const int nspline) {
  pair_tab_deriv_wrt_center_atom<FPTYPE, TPB_><<<nblocks, TPB_>>>(
      energy, force, virial, table_data, rmin, hi, rij, scale, type, nlist,
      slot_type, err_flag, nloc, nall, nnei, ntypes, nspline);
}
}  // namespace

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
                  const std::vector<int>& sel_r) {
  const int nloc = natoms[0];
  const int nall = natoms[1];
  const int ntypes = int(table_info[3] + 0.1);
  const int nspline = int(table_info[2] + 0.1);
  const double rmin = table_info[0];
  const double hi = 1. / table_info[1];
  std::vector<int> sec_a, sec_r;
  pair_tab_cum_sum(sec_a, sel_a);
  pair_tab_cum_sum(sec_r, sel_r);
  const int nnei_a = sec_a.back();
  const int nnei = nnei_a + sec_r.back();

  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  // fill results with 0
  if (nframes > 0 && nloc > 0) {
    DPErrcheck(gpuMemset(energy, 0,
                         sizeof(FPTYPE) * static_cast<size_t>(nframes) * nloc));
  }
  if (nframes > 0 && nall > 0) {
    DPErrcheck(gpuMemset(force, 0,
                         3 * sizeof(FPTYPE) * static_cast<size_t>(nframes) *
                             nall));
    DPErrcheck(gpuMemset(virial, 0,
                         9 * sizeof(FPTYPE) * static_cast<size_t>(nframes) *
                             nall));
  }
  if (nframes == 0 || nloc == 0 || nnei == 0) {
    return;
  }

  PairTabSlotType& st = pair_tab_slot_type();
  std::lock_guard<std::mutex> lock(st.mtx);
  if (st.sel_a != sel_a || st.sel_r != sel_r) {
    std::vector<int> slot_type(nnei);
    for (unsigned tt = 0; tt < sel_a.size(); ++tt) {
      for (int jj = 0; jj < sel_a[tt]; ++jj) {
        slot_type[sec_a[tt] + jj] = tt;
      }
    }
    for (unsigned tt = 0; tt < sel_r.size(); ++tt) {
      for (int jj = 0; jj < sel_r[tt]; ++jj) {
        slot_type[nnei_a + sec_r[tt] + jj] = tt;
      }
    }
    if (st.nnei != nnei) {
      if (st.slot_type != nullptr) {
        DPErrcheck(cudaFree(st.slot_type));
      }
      DPErrcheck(cudaMalloc(&st.slot_type, sizeof(int) * nnei));
      st.nnei = nnei;
    }
    DPErrcheck(gpuMemcpy(st.slot_type, slot_type.data(),
                         sizeof(int) * nnei, gpuMemcpyHostToDevice));
    st.sel_a = sel_a;
    st.sel_r = sel_r;
  }
  int* err_flag = pair_tab_err_flag();
  DPErrcheck(gpuMemset(err_flag, 0, sizeof(int)));

  const int nblocks = nframes * nloc;
  // the block follows the neighbor count, so that no thread stays idle
  if (nnei <= 32) {
    pair_tab_gpu_launch<FPTYPE, 32>(nblocks, energy, force, virial, table_data,
                                    rmin, hi, rij, scale, type, nlist,
                                    st.slot_type, err_flag, nloc, nall, nnei,
                                    ntypes, nspline);
  } else if (nnei <= 64) {
    pair_tab_gpu_launch<FPTYPE, 64>(nblocks, energy, force, virial, table_data,
                                    rmin, hi, rij, scale, type, nlist,
                                    st.slot_type, err_flag, nloc, nall, nnei,
                                    ntypes, nspline);
  } else if (nnei <= 128) {
    pair_tab_gpu_launch<FPTYPE, 128>(nblocks, energy, force, virial,
                                     table_data, rmin, hi, rij, scale, type,
                                     nlist, st.slot_type, err_flag, nloc, nall,
                                     nnei, ntypes, nspline);
  } else {
    pair_tab_gpu_launch<FPTYPE, 256>(nblocks, energy, force, virial,
                                     table_data, rmin, hi, rij, scale, type,
                                     nlist, st.slot_type, err_flag, nloc, nall,
                                     nnei, ntypes, nspline);
  }
  DPErrcheck(gpuGetLastError());
  DPErrcheck(gpuDeviceSynchronize());
  int flag = 0;
  DPErrcheck(
      gpuMemcpy(&flag, err_flag, sizeof(int), gpuMemcpyDeviceToHost));
  if (flag != 0) {
    throw deepmd_exception("coord go beyond table lower boundary");
  }
}

template void pair_tab_gpu<float>(float* energy,
                                  float* force,
                                  float* virial,
                                  const double* table_info,
                                  const double* table_data,
                                  const float* rij,
                                  const float* scale,
                                  const int* type,
                                  const int* nlist,
                                  const int* natoms,
                                  const int nframes,
                                  const std::vector<int>& sel_a,
                                  const std::vector<int>& sel_r);

template void pair_tab_gpu<double>(double* energy,
                                   double* force,
                                   double* virial,
                                   const double* table_info,
                                   const double* table_data,
                                   const double* rij,
                                   const double* scale,
                                   const int* type,
                                   const int* nlist,
                                   const int* natoms,
                                   const int nframes,
                                   const std::vector<int>& sel_a,
                                   const std::vector<int>& sel_r);
}  // namespace deepmd
#endif  // GOOGLE_CUDA
