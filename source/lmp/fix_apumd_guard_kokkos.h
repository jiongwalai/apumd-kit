// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef FIX_CLASS
#ifdef LMP_KOKKOS
// clang-format off
FixStyle(apumd/guard/kk,FixAPUMDGuardKokkos);
// clang-format on
#endif
#else
#ifdef LMP_KOKKOS
#ifndef LMP_FIX_APUMD_GUARD_KOKKOS_H
#define LMP_FIX_APUMD_GUARD_KOKKOS_H

#include <string>

#include "fix.h"

namespace LAMMPS_NS {

// An opt-in dynamics guard. The group temperature comes from the existing
// Kokkos compute. Only one additional scalar per rank crosses the device
// boundary, even when a guard interval falls between two thermo outputs.
class FixAPUMDGuardKokkos : public Fix {
 public:
  FixAPUMDGuardKokkos(LAMMPS*, int, char**);
  int setmask() override;
  void init() override;
  void end_of_step() override;
  double compute_scalar() override;

 private:
  class Compute* checked_temperature();
  std::string temperature_id_;
  double temperature_limit_;
  double force_limit_;
  bool soft_;
};

}  // namespace LAMMPS_NS
#endif
#endif
#endif
