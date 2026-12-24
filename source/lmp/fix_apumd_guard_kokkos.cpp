// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef LMP_KOKKOS
#include "fix_apumd_guard_kokkos.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "compute.h"
#include "error.h"
#include "kokkos_type.h"
#include "modify.h"
#include "timer.h"
#include "update.h"
#include "utils.h"

using namespace LAMMPS_NS;

FixAPUMDGuardKokkos::FixAPUMDGuardKokkos(LAMMPS* lmp, int narg, char** arg)
    : Fix(lmp, narg, arg) {
  if (narg != 9 || std::strcmp(arg[7], "error") != 0 ||
      (std::strcmp(arg[8], "soft") != 0 && std::strcmp(arg[8], "hard") != 0)) {
    error->all(FLERR,
               "Expected fix ID group apumd/guard/kk N temp-ID Tmax Fmax error "
               "hard|soft");
  }
  nevery = utils::inumeric(FLERR, arg[3], false, lmp);
  temperature_id_ = arg[4];
  temperature_limit_ = utils::numeric(FLERR, arg[5], false, lmp);
  force_limit_ = utils::numeric(FLERR, arg[6], false, lmp);
  soft_ = std::strcmp(arg[8], "soft") == 0;
  if (nevery <= 0 || !(temperature_limit_ > 0.0) || !(force_limit_ > 0.0) ||
      !std::isfinite(temperature_limit_) || !std::isfinite(force_limit_)) {
    error->all(FLERR, "Invalid apumd/guard/kk interval or threshold");
  }
  scalar_flag = 1;
  extscalar = 0;
  global_freq = 1;
  kokkosable = 1;
  execution_space = ExecutionSpaceFromDevice<LMPDeviceType>::space;
  datamask_read = F_MASK | MASK_MASK;
  datamask_modify = EMPTY_MASK;
}

int FixAPUMDGuardKokkos::setmask() { return FixConst::END_OF_STEP; }

// A command between segments of a run can remove or replace the compute.
Compute* FixAPUMDGuardKokkos::checked_temperature() {
  auto* temp = modify->get_compute_by_id(temperature_id_);
  if (!temp || temp->igroup != igroup ||
      std::strcmp(temp->style, "temp/kk") != 0) {
    error->all(FLERR,
               "apumd/guard/kk needs a temp/kk compute on the same group");
  }
  return temp;
}

void FixAPUMDGuardKokkos::init() { checked_temperature(); }

// Thermo can query the peak on step zero or between guard checks.
// Re-read the current force, even after another fix on the same step.
double FixAPUMDGuardKokkos::compute_scalar() {
  auto* atoms = static_cast<AtomKokkos*>(atom);
  atoms->sync(execution_space, F_MASK | MASK_MASK);
  const auto forces = atoms->k_f.view<LMPDeviceType>();
  const auto masks = atoms->k_mask.view<LMPDeviceType>();
  const int bit = groupbit;
  double local = 0.0;
  // Map a non-finite norm to infinity before the reductions. MPI_MAX
  // and floating-point comparisons need not propagate a NaN.
  const double inf = std::numeric_limits<double>::infinity();
  Kokkos::parallel_reduce(
      "apumd/guard/kk:peak",
      Kokkos::RangePolicy<LMPDeviceType>(0, atoms->nlocal),
      KOKKOS_LAMBDA(const int i, double& peak) {
        if (masks(i) & bit) {
          const double x = forces(i, 0);
          const double y = forces(i, 1);
          const double z = forces(i, 2);
          const double norm = Kokkos::sqrt(x * x + y * y + z * z);
          if (!(norm < inf)) {
            peak = inf;
          } else if (norm > peak) {
            peak = norm;
          }
        }
      },
      Kokkos::Max<double>(local));
  double peak = 0.0;
  MPI_Allreduce(&local, &peak, 1, MPI_DOUBLE, MPI_MAX, world);
  // Match compute reduce max for a globally empty group.
  return peak < 0.0 ? -1.0e20 : peak;
}

void FixAPUMDGuardKokkos::end_of_step() {
  const double temperature = checked_temperature()->compute_scalar();
  const double peak = compute_scalar();
  if (std::isfinite(temperature) && temperature <= temperature_limit_ &&
      peak <= force_limit_) {
    return;
  }
  if (!soft_) {
    error->all(FLERR, "APUMD guard triggered at step {} (T {}, peak force {})",
               update->ntimestep, temperature, peak);
  } else {
    if (comm->me == 0) {
      utils::logmesg(lmp,
                     "APUMD guard triggered at step {} (T {}, peak force {})\n",
                     update->ntimestep, temperature, peak);
    }
    timer->force_timeout();
  }
}
#endif
