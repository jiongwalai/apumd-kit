// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef BUILD_TENSORFLOW
#include "DeepSpinTF.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>

#include "AtomMap.h"
#include "common.h"
#include "device.h"

using namespace tensorflow;
using namespace deepmd;

namespace {

int spin_frame_count(size_t natoms, size_t coords, size_t spins) {
  if (coords != spins ||
      (natoms == 0 ? coords != 0 : coords == 0 || coords % (3 * natoms) != 0)) {
    throw deepmd_exception(
        "Expected one coordinate and spin vector per atom and frame.");
  }
  return natoms == 0 ? 1 : coords / (3 * natoms);
}

// Each domain holds real atoms followed by just its magnetic partners.
// The same indices drive coordinates, neighbor rows and output recovery.
struct SpinLayout {
  std::vector<int> real;
  std::vector<int> partner;
  int nloc;
  int nall;

  SpinLayout(const std::vector<int>& types,
             int nghost,
             int spin_types,
             bool sort_types)
      : real(types.size()), partner(types.size(), -1) {
    const int count = types.size();
    if (nghost < 0 || nghost > count) {
      throw deepmd_exception("Invalid ghost count for spin inputs.");
    }
    auto append = [&](int begin, int end, int offset) {
      // Keep the LAMMPS extension's type order within locals and ghosts.
      // Internal lists are sorted later by AtomMap.
      AtomMap sorted;
      if (sort_types) {
        sorted = AtomMap(types.begin() + begin, types.begin() + end);
      }
      int next = offset + end - begin;
      for (int j = 0; j < end - begin; ++j) {
        const int i = begin + (sort_types ? sorted.get_bkw_map()[j] : j);
        real[i] = offset++;
        if (types[i] >= 0 && types[i] < spin_types) {
          partner[i] = next++;
        }
      }
      return next;
    };
    nloc = append(0, count - nghost, 0);
    nall = append(count - nghost, count, nloc);
  }
};

template <typename T>
void extend_coordinates(std::vector<T>& output,
                        std::vector<int>& output_types,
                        const std::vector<T>& coords,
                        const std::vector<T>& spins,
                        const std::vector<int>& types,
                        const SpinLayout& layout,
                        int real_types,
                        int nframes,
                        const std::vector<double>& norm,
                        const std::vector<double>& length) {
  if (nframes != spin_frame_count(types.size(), coords.size(), spins.size())) {
    throw deepmd_exception("Inconsistent spin frame count.");
  }
  output.resize(static_cast<size_t>(nframes) * layout.nall * 3);
  output_types.resize(layout.nall);
  for (size_t i = 0; i < types.size(); ++i) {
    const int type = types[i];
    const int partner = layout.partner[i];
    // A LAMMPS NULL type can equal the first virtual type id.
    // Only generated partners may use ids outside the physical range.
    output_types[layout.real[i]] = type < real_types ? type : -1;
    if (partner >= 0) {
      output_types[partner] = type + real_types;
    }
    for (int frame = 0; frame < nframes; ++frame) {
      const size_t src = (frame * types.size() + i) * 3;
      const size_t dst = static_cast<size_t>(frame) * layout.nall;
      for (int d = 0; d < 3; ++d) {
        output[(dst + layout.real[i]) * 3 + d] = coords[src + d];
        if (partner >= 0) {
          output[(dst + partner) * 3 + d] =
              coords[src + d] +
              spins[src + d] / norm.at(type) * length.at(type);
        }
      }
    }
  }
}

void extend_neighbors(const InputNlist& input,
                      int nloc,
                      const SpinLayout& layout,
                      std::vector<int>& centers,
                      std::vector<int>& counts,
                      std::vector<std::vector<int>>& rows,
                      std::vector<int*>& pointers) {
  NeighborListData dense;
  dense.copy_from_nlist(input, nloc);
  centers.resize(layout.nloc);
  std::iota(centers.begin(), centers.end(), 0);
  rows.assign(layout.nloc, {});
  for (int ii = 0; ii < input.inum; ++ii) {
    const int i = input.ilist[ii];
    const int center = layout.real[i];
    const int partner = layout.partner[i];
    auto& row = rows[center];
    if (partner >= 0) {
      row.push_back(partner);
    }
    for (int neighbor : dense.jlist[i]) {
      if (neighbor < 0 || static_cast<size_t>(neighbor) >= layout.real.size()) {
        throw deepmd_exception("Invalid neighbor in spin list.");
      }
      row.push_back(layout.real[neighbor]);
      if (layout.partner[neighbor] >= 0) {
        row.push_back(layout.partner[neighbor]);
      }
    }
    if (partner >= 0) {
      rows[partner] = row;
      rows[partner].front() = center;
    }
  }
  counts.resize(layout.nloc);
  pointers.resize(layout.nloc);
  for (int i = 0; i < layout.nloc; ++i) {
    counts[i] = rows[i].size();
    pointers[i] = rows[i].data();
  }
}

template <typename T>
void expand_spin_aparam(std::vector<T>& params,
                        const SpinLayout& layout,
                        int nframes,
                        int width,
                        bool all_atoms) {
  if (width == 0) {
    return;
  }
  const int count = all_atoms ? layout.nall : layout.nloc;
  std::vector<T> expanded(static_cast<size_t>(nframes) * count * width, 0);
  select_map<T>(expanded, params, layout.real, width, nframes, count,
                params.size() / nframes / width);
  params.swap(expanded);
}

template <typename T>
void unpack_spin(const SpinLayout& layout,
                 int nframes,
                 bool atomic,
                 const std::vector<T>& force,
                 const std::vector<T>& energy,
                 const std::vector<T>& virial,
                 std::vector<T>& out_force,
                 std::vector<T>& out_mag,
                 std::vector<T>& out_energy,
                 std::vector<T>& out_virial) {
  const size_t count = layout.real.size();
  out_force.resize(count * nframes * 3);
  out_mag.assign(count * nframes * 3, 0);
  if (atomic) {
    out_energy.resize(count * nframes);
    out_virial.resize(count * nframes * 9);
  }
  for (int frame = 0; frame < nframes; ++frame) {
    const size_t start = static_cast<size_t>(frame) * layout.nall;
    for (size_t i = 0; i < count; ++i) {
      const size_t dst = frame * count + i;
      const size_t src = start + layout.real[i];
      std::copy_n(force.begin() + src * 3, 3, out_force.begin() + dst * 3);
      if (layout.partner[i] >= 0) {
        const size_t partner = start + layout.partner[i];
        std::copy_n(force.begin() + partner * 3, 3, out_mag.begin() + dst * 3);
      }
      if (atomic) {
        out_energy[dst] = energy[src];
        std::copy_n(virial.begin() + src * 9, 9, out_virial.begin() + dst * 9);
      }
    }
  }
}
}  // namespace

// start multiple frames

template <typename MODELTYPE, typename VALUETYPE>
static void run_model(
    std::vector<ENERGYTYPE>& dener,
    std::vector<VALUETYPE>& dforce_,
    std::vector<VALUETYPE>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost = 0) {
  unsigned nloc = atommap.get_type().size();
  unsigned nall = nloc + nghost;
  dener.assign(nframes, 0.0);
  if (nloc == 0) {
    // no backward map needed
    // dforce of size nall * 3
    dforce_.resize(static_cast<size_t>(nframes) * nall * 3);
    fill(dforce_.begin(), dforce_.end(), (VALUETYPE)0.0);
    // dvirial of size 9
    dvirial.resize(static_cast<size_t>(nframes) * 9);
    fill(dvirial.begin(), dvirial.end(), (VALUETYPE)0.0);
    return;
  }

  std::vector<Tensor> output_tensors;
  check_status(session->Run(
      input_tensors, {"o_energy", "o_force", "o_atom_energy", "o_atom_virial"},
      {}, &output_tensors));

  Tensor output_e = output_tensors[0];
  Tensor output_f = output_tensors[1];
  Tensor output_av = output_tensors[3];

  auto oe = output_e.flat<ENERGYTYPE>();
  auto of = output_f.flat<MODELTYPE>();
  auto oav = output_av.flat<MODELTYPE>();

  std::vector<VALUETYPE> dforce(static_cast<size_t>(nframes) * 3 * nall);
  dvirial.resize(static_cast<size_t>(nframes) * 9);
  for (int ii = 0; ii < nframes; ++ii) {
    dener[ii] = oe(ii);
  }
  for (size_t ii = 0; ii < static_cast<size_t>(nframes) * nall * 3; ++ii) {
    dforce[ii] = of(ii);
  }
  // set dvirial to zero, prevent input vector is not zero (#1123)
  std::fill(dvirial.begin(), dvirial.end(), (VALUETYPE)0.);
  for (int kk = 0; kk < nframes; ++kk) {
    for (int ii = 0; ii < nall; ++ii) {
      dvirial[kk * 9 + 0] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 0);
      dvirial[kk * 9 + 1] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 1);
      dvirial[kk * 9 + 2] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 2);
      dvirial[kk * 9 + 3] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 3);
      dvirial[kk * 9 + 4] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 4);
      dvirial[kk * 9 + 5] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 5);
      dvirial[kk * 9 + 6] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 6);
      dvirial[kk * 9 + 7] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 7);
      dvirial[kk * 9 + 8] += (VALUETYPE)1.0 * oav(kk * nall * 9 + 9 * ii + 8);
    }
  }
  dforce_ = dforce;
  atommap.backward<VALUETYPE>(dforce_.begin(), dforce.begin(), 3, nframes,
                              nall);
}

template void run_model<double, double>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<double, float>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<float, double>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<float, float>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template <typename MODELTYPE, typename VALUETYPE>
static void run_model(
    std::vector<ENERGYTYPE>& dener,
    std::vector<VALUETYPE>& dforce_,
    std::vector<VALUETYPE>& dvirial,
    std::vector<VALUETYPE>& datom_energy_,
    std::vector<VALUETYPE>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost = 0) {
  unsigned nloc = atommap.get_type().size();
  unsigned nall = nloc + nghost;
  dener.assign(nframes, 0.0);
  if (nloc == 0) {
    // no backward map needed
    // dforce of size nall * 3
    dforce_.resize(static_cast<size_t>(nframes) * nall * 3);
    fill(dforce_.begin(), dforce_.end(), (VALUETYPE)0.0);
    // dvirial of size 9
    dvirial.resize(static_cast<size_t>(nframes) * 9);
    fill(dvirial.begin(), dvirial.end(), (VALUETYPE)0.0);
    // datom_energy_ of size nall
    datom_energy_.resize(static_cast<size_t>(nframes) * nall);
    fill(datom_energy_.begin(), datom_energy_.end(), (VALUETYPE)0.0);
    // datom_virial_ of size nall * 9
    datom_virial_.resize(static_cast<size_t>(nframes) * nall * 9);
    fill(datom_virial_.begin(), datom_virial_.end(), (VALUETYPE)0.0);
    return;
  }
  std::vector<Tensor> output_tensors;

  check_status(session->Run(
      input_tensors, {"o_energy", "o_force", "o_atom_energy", "o_atom_virial"},
      {}, &output_tensors));

  Tensor output_e = output_tensors[0];
  Tensor output_f = output_tensors[1];
  Tensor output_ae = output_tensors[2];
  Tensor output_av = output_tensors[3];

  auto oe = output_e.flat<ENERGYTYPE>();
  auto of = output_f.flat<MODELTYPE>();
  auto oae = output_ae.flat<MODELTYPE>();
  auto oav = output_av.flat<MODELTYPE>();

  std::vector<VALUETYPE> dforce(static_cast<size_t>(nframes) * 3 * nall);
  std::vector<VALUETYPE> datom_energy(static_cast<size_t>(nframes) * nall, 0);
  std::vector<VALUETYPE> datom_virial(static_cast<size_t>(nframes) * 9 * nall);
  dvirial.resize(static_cast<size_t>(nframes) * 9);
  for (int ii = 0; ii < nframes; ++ii) {
    dener[ii] = oe(ii);
  }
  for (size_t ii = 0; ii < static_cast<size_t>(nframes) * nall * 3; ++ii) {
    dforce[ii] = of(ii);
  }
  if (output_ae.NumElements() % nframes != 0) {
    throw deepmd::deepmd_exception(
        "TensorFlow atomic-energy output is not divisible by nframes.");
  }
  const size_t nloc_energy = output_ae.NumElements() / nframes;
  if (nloc_energy > nall) {
    throw deepmd::deepmd_exception(
        "TensorFlow atomic-energy output has more atoms than the extended "
        "DeepSpin system.");
  }
  // Spin models emit atomic energies for physical atoms only. The extended
  // virtual atoms sort after all physical types, so keep their slots zero and
  // use the actual output width as the per-frame source stride.
  for (int ii = 0; ii < nframes; ++ii) {
    for (size_t jj = 0; jj < nloc_energy; ++jj) {
      datom_energy[static_cast<size_t>(ii) * nall + jj] =
          oae(static_cast<size_t>(ii) * nloc_energy + jj);
    }
  }
  for (size_t ii = 0; ii < static_cast<size_t>(nframes) * nall * 9; ++ii) {
    datom_virial[ii] = oav(ii);
  }
  // set dvirial to zero, prevent input vector is not zero (#1123)
  std::fill(dvirial.begin(), dvirial.end(), (VALUETYPE)0.);
  for (int kk = 0; kk < nframes; ++kk) {
    for (int ii = 0; ii < nall; ++ii) {
      dvirial[kk * 9 + 0] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 0];
      dvirial[kk * 9 + 1] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 1];
      dvirial[kk * 9 + 2] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 2];
      dvirial[kk * 9 + 3] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 3];
      dvirial[kk * 9 + 4] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 4];
      dvirial[kk * 9 + 5] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 5];
      dvirial[kk * 9 + 6] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 6];
      dvirial[kk * 9 + 7] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 7];
      dvirial[kk * 9 + 8] +=
          (VALUETYPE)1.0 * datom_virial[kk * nall * 9 + 9 * ii + 8];
    }
  }
  dforce_ = dforce;
  datom_energy_ = datom_energy;
  datom_virial_ = datom_virial;
  atommap.backward<VALUETYPE>(dforce_.begin(), dforce.begin(), 3, nframes,
                              nall);
  atommap.backward<VALUETYPE>(datom_energy_.begin(), datom_energy.begin(), 1,
                              nframes, nall);
  atommap.backward<VALUETYPE>(datom_virial_.begin(), datom_virial.begin(), 9,
                              nframes, nall);
}

template void run_model<double, double>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<double, float>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<float, double>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<float, float>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

// end multiple frames

// start single frame

template <typename MODELTYPE, typename VALUETYPE>
static void run_model(
    ENERGYTYPE& dener,
    std::vector<VALUETYPE>& dforce_,
    std::vector<VALUETYPE>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes = 1,
    const int nghost = 0) {
  assert(nframes == 1);
  std::vector<ENERGYTYPE> dener_(1);
  // call multi-frame version
  run_model<MODELTYPE, VALUETYPE>(dener_, dforce_, dvirial, session,
                                  input_tensors, atommap, nframes, nghost);
  dener = dener_[0];
}

template void run_model<double, double>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<double, float>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<float, double>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template void run_model<float, float>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const AtomMap& atommap,
    const int nframes,
    const int nghost);

template <typename MODELTYPE, typename VALUETYPE>
static void run_model(
    ENERGYTYPE& dener,
    std::vector<VALUETYPE>& dforce_,
    std::vector<VALUETYPE>& dvirial,
    std::vector<VALUETYPE>& datom_energy_,
    std::vector<VALUETYPE>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes = 1,
    const int& nghost = 0) {
  assert(nframes == 1);
  std::vector<ENERGYTYPE> dener_(1);
  // call multi-frame version
  run_model<MODELTYPE, VALUETYPE>(dener_, dforce_, dvirial, datom_energy_,
                                  datom_virial_, session, input_tensors,
                                  atommap, nframes, nghost);
  dener = dener_[0];
}

template void run_model<double, double>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<double, float>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<float, double>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

template void run_model<float, float>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    Session* session,
    const std::vector<std::pair<std::string, Tensor>>& input_tensors,
    const deepmd::AtomMap& atommap,
    const int& nframes,
    const int& nghost);

// end single frame

DeepSpinTF::DeepSpinTF()
    : session(nullptr),
      graph_def(new GraphDef()),
      inited(false),
      init_nbor(false) {}

DeepSpinTF::DeepSpinTF(const std::string& model,
                       const int& gpu_rank,
                       const std::string& file_content)
    : session(nullptr),
      graph_def(new GraphDef()),
      inited(false),
      init_nbor(false) {
  try {
    init(model, gpu_rank, file_content);
  } catch (...) {
    // Clean up and rethrow, as the destructor will not be called
    deepmd::close_and_delete_session(session);
    delete graph_def;
    throw;
  }
}

DeepSpinTF::~DeepSpinTF() {
  deepmd::close_and_delete_session(session);
  delete graph_def;
}

void DeepSpinTF::init(const std::string& model,
                      const int& gpu_rank,
                      const std::string& file_content) {
  if (inited) {
    std::cerr << "WARNING: deepmd-kit should not be initialized twice, do "
                 "nothing at the second call of initializer"
              << std::endl;
    return;
  }
  deepmd::SessionCleanupGuard session_guard(session);
  SessionOptions options;
  get_env_nthreads(num_intra_nthreads, num_inter_nthreads);
  options.config.set_inter_op_parallelism_threads(num_inter_nthreads);
  options.config.set_intra_op_parallelism_threads(num_intra_nthreads);
  deepmd::load_op_library(deepmd::DPBackend::TensorFlow);

  if (file_content.size() == 0) {
    check_status(ReadBinaryProto(Env::Default(), model, graph_def));
  } else {
    (*graph_def).ParseFromString(file_content);
  }
  int gpu_num = -1;
#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
  DPGetDeviceCount(gpu_num);  // check current device environment
  if (gpu_num > 0) {
    options.config.set_allow_soft_placement(true);
    options.config.mutable_gpu_options()->set_per_process_gpu_memory_fraction(
        0.9);
    options.config.mutable_gpu_options()->set_allow_growth(true);
    DPErrcheck(DPSetDevice(gpu_rank % gpu_num));
    std::string str = "/gpu:0";
    // See
    // https://github.com/tensorflow/tensorflow/blame/8fac27b486939f40bc8e362b94a16a4a8bb51869/tensorflow/core/protobuf/config.proto#L80
    options.config.mutable_gpu_options()->set_visible_device_list(
        std::to_string(gpu_rank % gpu_num));
    graph::SetDefaultDevice(str, graph_def);
  }
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
  check_status(NewSession(options, &session));
  check_status(session->Create(*graph_def));
  try {
    model_version = get_scalar<STRINGTYPE>("model_attr/model_version");
  } catch (deepmd::tf_exception& e) {
    // no model version defined in old models
    model_version = "0.0";
  }
  if (!model_compatable(model_version)) {
    throw deepmd::deepmd_exception(
        "incompatible model: version " + model_version +
        " in graph, but version " + global_model_version +
        " supported "
        "See https://deepmd.rtfd.io/compatibility/ for details.");
  }
  dtype = session_get_dtype(session, "descrpt_attr/rcut");
  if (dtype == tensorflow::DT_DOUBLE) {
    rcut = get_scalar<double>("descrpt_attr/rcut");
  } else {
    rcut = get_scalar<float>("descrpt_attr/rcut");
  }
  cell_size = rcut;
  ntypes = get_scalar<int>("descrpt_attr/ntypes");
  ntypes_spin = get_scalar<int>("spin_attr/ntypes_spin");
  if (ntypes_spin < 0 || ntypes_spin > ntypes - ntypes_spin) {
    throw deepmd_exception("Invalid number of spin types.");
  }
  if (ntypes_spin > 0) {
    if (dtype == tensorflow::DT_DOUBLE) {
      get_vector<double>(virtual_len, "spin_attr/virtual_len");
      get_vector<double>(spin_norm, "spin_attr/spin_norm");
    } else {
      std::vector<float> length, norm;
      get_vector<float>(length, "spin_attr/virtual_len");
      get_vector<float>(norm, "spin_attr/spin_norm");
      virtual_len.assign(length.begin(), length.end());
      spin_norm.assign(norm.begin(), norm.end());
    }
    if (spin_norm.size() < static_cast<size_t>(ntypes_spin) ||
        virtual_len.size() < static_cast<size_t>(ntypes_spin)) {
      throw deepmd_exception(
          "Missing spin parameters for magnetic atom types.");
    }
    for (int i = 0; i < ntypes_spin; ++i) {
      if (spin_norm[i] == 0) {
        throw deepmd_exception("Magnetic spin normalization cannot be zero.");
      }
    }
  }
  dfparam = get_scalar<int>("fitting_attr/dfparam");
  daparam = get_scalar<int>("fitting_attr/daparam");
  if (dfparam < 0) {
    dfparam = 0;
  }
  if (daparam < 0) {
    daparam = 0;
  }
  if (daparam > 0) {
    try {
      aparam_nall = get_scalar<bool>("fitting_attr/aparam_nall");
    } catch (const deepmd::deepmd_exception&) {
      aparam_nall = false;
    }
  } else {
    aparam_nall = false;
  }
  model_type = get_scalar<STRINGTYPE>("model_attr/model_type");
  inited = true;
  session_guard.release();

  init_nbor = false;
}

template <class VT>
VT DeepSpinTF::get_scalar(const std::string& name) const {
  return session_get_scalar<VT>(session, name);
}

template <class VT>
void DeepSpinTF::get_vector(std::vector<VT>& vec,
                            const std::string& name) const {
  session_get_vector<VT>(vec, session, name);
}

template <typename VALUETYPE>
void DeepSpinTF::validate_fparam_aparam(
    const int& nframes,
    const int& nloc,
    const std::vector<VALUETYPE>& fparam,
    const std::vector<VALUETYPE>& aparam) const {
  if (fparam.size() != dfparam &&
      fparam.size() != static_cast<size_t>(nframes) * dfparam) {
    throw deepmd::deepmd_exception(
        "the dim of frame parameter provided is not consistent with what the "
        "model uses");
  }

  if (aparam.size() != static_cast<size_t>(daparam) * nloc &&
      aparam.size() != static_cast<size_t>(nframes) * daparam * nloc) {
    throw deepmd::deepmd_exception(
        "the dim of atom parameter provided is not consistent with what the "
        "model uses");
  }
}

template void DeepSpinTF::validate_fparam_aparam<double>(
    const int& nframes,
    const int& nloc,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam) const;

template void DeepSpinTF::validate_fparam_aparam<float>(
    const int& nframes,
    const int& nloc,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam) const;

template <typename VALUETYPE>
void DeepSpinTF::tile_fparam_aparam(std::vector<VALUETYPE>& out_param,
                                    const int& nframes,
                                    const int& dparam,
                                    const std::vector<VALUETYPE>& param) const {
  if (param.size() == dparam) {
    out_param.resize(static_cast<size_t>(nframes) * dparam);
    for (int ii = 0; ii < nframes; ++ii) {
      std::copy(param.begin(), param.end(),
                out_param.begin() + static_cast<std::uint64_t>(ii) * dparam);
    }
  } else if (param.size() == static_cast<size_t>(nframes) * dparam) {
    out_param = param;
  }
}

template void DeepSpinTF::tile_fparam_aparam<double>(
    std::vector<double>& out_param,
    const int& nframes,
    const int& dparam,
    const std::vector<double>& param) const;

template void DeepSpinTF::tile_fparam_aparam<float>(
    std::vector<float>& out_param,
    const int& nframes,
    const int& dparam,
    const std::vector<float>& param) const;

// ENERGYVTYPE: std::vector<ENERGYTYPE> or ENERGYTYPE

// support spin
template <typename VALUETYPE, typename ENERGYVTYPE>
void DeepSpinTF::compute(ENERGYVTYPE& dener,
                         std::vector<VALUETYPE>& dforce_,
                         std::vector<VALUETYPE>& dforce_mag_,
                         std::vector<VALUETYPE>& dvirial,
                         std::vector<VALUETYPE>& datom_energy_,
                         std::vector<VALUETYPE>& datom_virial_,
                         const std::vector<VALUETYPE>& dcoord_,
                         const std::vector<VALUETYPE>& dspin_,
                         const std::vector<int>& datype_,
                         const std::vector<VALUETYPE>& dbox,
                         const std::vector<VALUETYPE>& fparam_,
                         const std::vector<VALUETYPE>& aparam_,
                         const bool atomic) {
  const int nframes =
      spin_frame_count(datype_.size(), dcoord_.size(), dspin_.size());
  for (int type : datype_) {
    if (type < 0 || type >= ntypes - ntypes_spin) {
      throw deepmd_exception("Invalid real atom type in spin inputs.");
    }
  }
  int nloc = datype_.size();
  std::vector<VALUETYPE> fparam;
  std::vector<VALUETYPE> aparam;
  validate_fparam_aparam(nframes, nloc, fparam_, aparam_);
  tile_fparam_aparam(fparam, nframes, dfparam, fparam_);
  tile_fparam_aparam(aparam, nframes, nloc * daparam, aparam_);

  std::vector<VALUETYPE> extend_dcoord;
  std::vector<int> extend_atype;
  const SpinLayout layout(datype_, 0, ntypes_spin, false);
  extend_coordinates(extend_dcoord, extend_atype, dcoord_, dspin_, datype_,
                     layout, ntypes - ntypes_spin, nframes, spin_norm,
                     virtual_len);
  expand_spin_aparam(aparam, layout, nframes, daparam, false);

  const deepmd::AtomMap frame_map(extend_atype.begin(), extend_atype.end());

  std::vector<std::pair<std::string, Tensor>> input_tensors;
  std::vector<VALUETYPE> dforce_tmp, energy_tmp, virial_tmp;

  if (dtype == tensorflow::DT_DOUBLE) {
    int ret = session_input_tensors<double>(
        input_tensors, extend_dcoord, ntypes, extend_atype, dbox, cell_size,
        fparam, aparam, frame_map, "", aparam_nall);
    if (atomic) {
      run_model<double>(dener, dforce_tmp, dvirial, energy_tmp, virial_tmp,
                        session, input_tensors, frame_map, nframes);
    } else {
      run_model<double>(dener, dforce_tmp, dvirial, session, input_tensors,
                        frame_map, nframes);
    }
  } else {
    int ret = session_input_tensors<float>(
        input_tensors, extend_dcoord, ntypes, extend_atype, dbox, cell_size,
        fparam, aparam, frame_map, "", aparam_nall);
    if (atomic) {
      run_model<float>(dener, dforce_tmp, dvirial, energy_tmp, virial_tmp,
                       session, input_tensors, frame_map, nframes);
    } else {
      run_model<float>(dener, dforce_tmp, dvirial, session, input_tensors,
                       frame_map, nframes);
    }
  }
  unpack_spin(layout, nframes, atomic, dforce_tmp, energy_tmp, virial_tmp,
              dforce_, dforce_mag_, datom_energy_, datom_virial_);
}

template void DeepSpinTF::compute<double, ENERGYTYPE>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dforce_mag_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    const std::vector<double>& dcoord_,
    const std::vector<double>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const bool atomic);

template void DeepSpinTF::compute<float, ENERGYTYPE>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dforce_mag_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    const std::vector<float>& dcoord_,
    const std::vector<float>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const bool atomic);

template void DeepSpinTF::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dforce_mag_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    const std::vector<double>& dcoord_,
    const std::vector<double>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam,
    const bool atomic);

template void DeepSpinTF::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dforce_mag_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    const std::vector<float>& dcoord_,
    const std::vector<float>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam,
    const bool atomic);

// support spin
template <typename VALUETYPE, typename ENERGYVTYPE>
void DeepSpinTF::compute(ENERGYVTYPE& dener,
                         std::vector<VALUETYPE>& dforce_,
                         std::vector<VALUETYPE>& dforce_mag_,
                         std::vector<VALUETYPE>& dvirial,
                         std::vector<VALUETYPE>& datom_energy_,
                         std::vector<VALUETYPE>& datom_virial_,
                         const std::vector<VALUETYPE>& dcoord_,
                         const std::vector<VALUETYPE>& dspin_,
                         const std::vector<int>& datype_,
                         const std::vector<VALUETYPE>& dbox,
                         const int nghost,
                         const InputNlist& lmp_list,
                         const int& ago,
                         const std::vector<VALUETYPE>& fparam_,
                         const std::vector<VALUETYPE>& aparam__,
                         const bool atomic) {
  int nall = datype_.size();
  const int nframes =
      spin_frame_count(datype_.size(), dcoord_.size(), dspin_.size());
  // Keep each virtual spin site in the same local or ghost block as its
  // real atom. Recompute the sites for every frame even when reusing a list.
  const SpinLayout layout(datype_, nghost, ntypes_spin, true);
  const int nloc = nall - nghost;
  extend_nghost = layout.nall - layout.nloc;
  std::vector<VALUETYPE> extend_dcoord;
  extend_coordinates(extend_dcoord, extend_dtype, dcoord_, dspin_, datype_,
                     layout, ntypes - ntypes_spin, nframes, spin_norm,
                     virtual_len);
  std::vector<VALUETYPE> fparam;
  std::vector<VALUETYPE> aparam_;
  validate_fparam_aparam(nframes, (aparam_nall ? nall : nloc), fparam_,
                         aparam__);
  tile_fparam_aparam(fparam, nframes, dfparam, fparam_);
  tile_fparam_aparam(aparam_, nframes, (aparam_nall ? nall : nloc) * daparam,
                     aparam__);
  std::vector<std::pair<std::string, Tensor>> input_tensors;
  expand_spin_aparam(aparam_, layout, nframes, daparam, aparam_nall);
  // select real atoms
  std::vector<VALUETYPE> dcoord, dforce, aparam, datom_energy, datom_virial;
  std::vector<int> datype, fwd_map, bkw_map;
  int nghost_real, nall_real, nloc_real;
  select_real_atoms_coord(dcoord, datype, aparam, nghost_real, fwd_map, bkw_map,
                          nall_real, nloc_real, extend_dcoord, extend_dtype,
                          aparam_, extend_nghost, ntypes, nframes, daparam,
                          layout.nall, aparam_nall);

  // The neighbor indices refer to the filtered, type-sorted atoms. Rebuild
  // the permutation and the expanded neighbor list together.
  if (ago == 0) {
    atommap = deepmd::AtomMap(datype.begin(), datype.begin() + nloc_real);
    assert(nloc_real == atommap.get_type().size());

    extend_neighbors(lmp_list, nloc, layout, extend_ilist, extend_numneigh,
                     extend_neigh, extend_firstneigh);
    extend_inum = layout.nloc;
    InputNlist extend_lmp_list(extend_inum, extend_ilist.data(),
                               extend_numneigh.data(),
                               extend_firstneigh.data());
    nlist_data.copy_from_nlist(extend_lmp_list, extend_inum);
    nlist_data.shuffle_exclude_empty(fwd_map);
    nlist_data.shuffle(atommap);
    nlist_data.make_inlist(nlist);
  }

  if (dtype == tensorflow::DT_DOUBLE) {
    if (nloc_real > 0) {
      int ret = session_input_tensors<double>(
          input_tensors, dcoord, ntypes, datype, dbox, nlist, fparam, aparam,
          atommap, nghost_real, ago, "", aparam_nall);
      assert(nloc_real == ret);
    }
    if (atomic) {
      run_model<double>(dener, dforce, dvirial, datom_energy, datom_virial,
                        session, input_tensors, atommap, nframes, nghost_real);
    } else {
      run_model<double>(dener, dforce, dvirial, session, input_tensors, atommap,
                        nframes, nghost_real);
    }
  } else {
    if (nloc_real > 0) {
      int ret = session_input_tensors<float>(
          input_tensors, dcoord, ntypes, datype, dbox, nlist, fparam, aparam,
          atommap, nghost_real, ago, "", aparam_nall);
      assert(nloc_real == ret);
    }
    if (atomic) {
      run_model<float>(dener, dforce, dvirial, datom_energy, datom_virial,
                       session, input_tensors, atommap, nframes, nghost_real);
    } else {
      run_model<float>(dener, dforce, dvirial, session, input_tensors, atommap,
                       nframes, nghost_real);
    }
  }

  // Restore excluded sites before splitting real and magnetic outputs.
  const size_t total = static_cast<size_t>(nframes) * layout.nall;
  std::vector<VALUETYPE> force_tmp(total * 3, 0), energy_tmp, virial_tmp;
  select_map<VALUETYPE>(force_tmp, dforce, bkw_map, 3, nframes, layout.nall,
                        nall_real);
  if (atomic) {
    energy_tmp.resize(total);
    virial_tmp.resize(total * 9);
    select_map<VALUETYPE>(energy_tmp, datom_energy, bkw_map, 1, nframes,
                          layout.nall, nall_real);
    select_map<VALUETYPE>(virial_tmp, datom_virial, bkw_map, 9, nframes,
                          layout.nall, nall_real);
  }
  unpack_spin(layout, nframes, atomic, force_tmp, energy_tmp, virial_tmp,
              dforce_, dforce_mag_, datom_energy_, datom_virial_);
}

template void DeepSpinTF::compute<double, ENERGYTYPE>(
    ENERGYTYPE& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dforce_mag_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    const std::vector<double>& dcoord_,
    const std::vector<double>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam_,
    const bool atomic);

template void DeepSpinTF::compute<float, ENERGYTYPE>(
    ENERGYTYPE& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dforce_mag_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    const std::vector<float>& dcoord_,
    const std::vector<float>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam_,
    const bool atomic);

template void DeepSpinTF::compute<double, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<double>& dforce_,
    std::vector<double>& dforce_mag_,
    std::vector<double>& dvirial,
    std::vector<double>& datom_energy_,
    std::vector<double>& datom_virial_,
    const std::vector<double>& dcoord_,
    const std::vector<double>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<double>& dbox,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<double>& fparam,
    const std::vector<double>& aparam_,
    const bool atomic);

template void DeepSpinTF::compute<float, std::vector<ENERGYTYPE>>(
    std::vector<ENERGYTYPE>& dener,
    std::vector<float>& dforce_,
    std::vector<float>& dforce_mag_,
    std::vector<float>& dvirial,
    std::vector<float>& datom_energy_,
    std::vector<float>& datom_virial_,
    const std::vector<float>& dcoord_,
    const std::vector<float>& dspin_,
    const std::vector<int>& datype_,
    const std::vector<float>& dbox,
    const int nghost,
    const InputNlist& lmp_list,
    const int& ago,
    const std::vector<float>& fparam,
    const std::vector<float>& aparam_,
    const bool atomic);

// end support spin

void DeepSpinTF::get_type_map(std::string& type_map) {
  type_map = get_scalar<STRINGTYPE>("model_attr/tmap");
}

// forward to template method
// support spin
void DeepSpinTF::computew(std::vector<double>& ener,
                          std::vector<double>& force,
                          std::vector<double>& force_mag,
                          std::vector<double>& virial,
                          std::vector<double>& atom_energy,
                          std::vector<double>& atom_virial,
                          const std::vector<double>& coord,
                          const std::vector<double>& spin,
                          const std::vector<int>& atype,
                          const std::vector<double>& box,
                          const std::vector<double>& fparam,
                          const std::vector<double>& aparam,
                          const bool atomic) {
  compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord, spin,
          atype, box, fparam, aparam, atomic);
}
void DeepSpinTF::computew(std::vector<double>& ener,
                          std::vector<float>& force,
                          std::vector<float>& force_mag,
                          std::vector<float>& virial,
                          std::vector<float>& atom_energy,
                          std::vector<float>& atom_virial,
                          const std::vector<float>& coord,
                          const std::vector<float>& spin,
                          const std::vector<int>& atype,
                          const std::vector<float>& box,
                          const std::vector<float>& fparam,
                          const std::vector<float>& aparam,
                          const bool atomic) {
  compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord, spin,
          atype, box, fparam, aparam, atomic);
}
// support spin
void DeepSpinTF::computew(std::vector<double>& ener,
                          std::vector<double>& force,
                          std::vector<double>& force_mag,
                          std::vector<double>& virial,
                          std::vector<double>& atom_energy,
                          std::vector<double>& atom_virial,
                          const std::vector<double>& coord,
                          const std::vector<double>& spin,
                          const std::vector<int>& atype,
                          const std::vector<double>& box,
                          const int nghost,
                          const InputNlist& inlist,
                          const int& ago,
                          const std::vector<double>& fparam,
                          const std::vector<double>& aparam,
                          const bool atomic) {
  compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord, spin,
          atype, box, nghost, inlist, ago, fparam, aparam, atomic);
}
void DeepSpinTF::computew(std::vector<double>& ener,
                          std::vector<float>& force,
                          std::vector<float>& force_mag,
                          std::vector<float>& virial,
                          std::vector<float>& atom_energy,
                          std::vector<float>& atom_virial,
                          const std::vector<float>& coord,
                          const std::vector<float>& spin,
                          const std::vector<int>& atype,
                          const std::vector<float>& box,
                          const int nghost,
                          const InputNlist& inlist,
                          const int& ago,
                          const std::vector<float>& fparam,
                          const std::vector<float>& aparam,
                          const bool atomic) {
  compute(ener, force, force_mag, virial, atom_energy, atom_virial, coord, spin,
          atype, box, nghost, inlist, ago, fparam, aparam, atomic);
}

void DeepSpinTF::cum_sum(std::map<int, int>& sum, std::map<int, int>& vec) {
  sum[0] = 0;
  for (int ii = 1; ii < vec.size(); ++ii) {
    sum[ii] = sum[ii - 1] + vec[ii - 1];
  }
}

template <typename VALUETYPE>
void DeepSpinTF::extend(int& extend_inum,
                        std::vector<int>& extend_ilist,
                        std::vector<int>& extend_numneigh,
                        std::vector<std::vector<int>>& extend_neigh,
                        std::vector<int*>& extend_firstneigh,
                        std::vector<VALUETYPE>& extend_dcoord,
                        std::vector<int>& extend_atype,
                        int& extend_nghost,
                        std::map<int, int>& new_idx_map,
                        std::map<int, int>& old_idx_map,
                        const InputNlist& lmp_list,
                        const std::vector<VALUETYPE>& dcoord,
                        const std::vector<int>& atype,
                        const int nghost,
                        const std::vector<VALUETYPE>& spin,
                        const int numb_types,
                        const int numb_types_spin,
                        const int nframes) {
  const SpinLayout layout(atype, nghost, numb_types_spin, true);
  extend_inum = layout.nloc;
  extend_nghost = layout.nall - layout.nloc;
  new_idx_map.clear();
  old_idx_map.clear();
  for (size_t i = 0; i < atype.size(); ++i) {
    new_idx_map[i] = layout.real[i];
    old_idx_map[layout.real[i]] = i;
  }
  extend_coordinates(extend_dcoord, extend_atype, dcoord, spin, atype, layout,
                     numb_types - numb_types_spin, nframes, spin_norm,
                     virtual_len);
  extend_neighbors(lmp_list, atype.size() - nghost, layout, extend_ilist,
                   extend_numneigh, extend_neigh, extend_firstneigh);
}

template void DeepSpinTF::extend<double>(
    int& extend_inum,
    std::vector<int>& extend_ilist,
    std::vector<int>& extend_numneigh,
    std::vector<std::vector<int>>& extend_neigh,
    std::vector<int*>& extend_firstneigh,
    std::vector<double>& extend_dcoord,
    std::vector<int>& extend_atype,
    int& extend_nghost,
    std::map<int, int>& new_idx_map,
    std::map<int, int>& old_idx_map,
    const InputNlist& lmp_list,
    const std::vector<double>& dcoord,
    const std::vector<int>& atype,
    const int nghost,
    const std::vector<double>& spin,
    const int numb_types,
    const int numb_types_spin,
    const int nframes);

template void DeepSpinTF::extend<float>(
    int& extend_inum,
    std::vector<int>& extend_ilist,
    std::vector<int>& extend_numneigh,
    std::vector<std::vector<int>>& extend_neigh,
    std::vector<int*>& extend_firstneigh,
    std::vector<float>& extend_dcoord,
    std::vector<int>& extend_atype,
    int& extend_nghost,
    std::map<int, int>& new_idx_map,
    std::map<int, int>& old_idx_map,
    const InputNlist& lmp_list,
    const std::vector<float>& dcoord,
    const std::vector<int>& atype,
    const int nghost,
    const std::vector<float>& spin,
    const int numb_types,
    const int numb_types_spin,
    const int nframes);

template <typename VALUETYPE>
void DeepSpinTF::extend_nlist(std::vector<VALUETYPE>& extend_dcoord,
                              std::vector<int>& extend_atype,
                              const std::vector<VALUETYPE>& dcoord_,
                              const std::vector<VALUETYPE>& dspin_,
                              const std::vector<int>& datype_,
                              const int nframes) {
  const SpinLayout layout(datype_, 0, ntypes_spin, false);
  extend_coordinates(extend_dcoord, extend_atype, dcoord_, dspin_, datype_,
                     layout, ntypes - ntypes_spin, nframes, spin_norm,
                     virtual_len);
}

template void DeepSpinTF::extend_nlist<double>(
    std::vector<double>& extend_dcoord,
    std::vector<int>& extend_atype,
    const std::vector<double>& dcoord_,
    const std::vector<double>& dspin_,
    const std::vector<int>& datype_,
    const int nframes);

template void DeepSpinTF::extend_nlist<float>(std::vector<float>& extend_dcoord,
                                              std::vector<int>& extend_atype,
                                              const std::vector<float>& dcoord_,
                                              const std::vector<float>& dspin_,
                                              const std::vector<int>& datype_,
                                              const int nframes);
#endif
