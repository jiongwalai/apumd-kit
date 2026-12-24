// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Entry points of the fused graph-lower operator suite, shared so the fused
// energy-force operator (dpa1_graph_energy_force.cu) can drive the forward and
// backward passes directly rather than through the dispatcher. The definitions
// live in dpa1_graph_descriptor.cu, graph_fitting.cu and edge_force_virial.cu;
// the operator schemas registered from those files are the public interface.
// The compressed descriptor (dpa1_graph_compress.cu) is not part of the
// end-to-end operator, so its entries stay private to that translation unit.

#pragma once

#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <optional>
#include <tuple>
#include <vector>

// DPA1 descriptor body (environment matrix, embedding MLP, moment, G^T G).
// Returns (grrg, rot_mat, gr, edge_order, pair_table, pre2_saved, g_saved);
// the last five are consumed by dpa1_graph_descriptor_backward.
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
dpa1_graph_descriptor(torch::Tensor edge_vec,
                      torch::Tensor edge_index,
                      torch::Tensor edge_mask,
                      torch::Tensor atype,
                      torch::Tensor type_embedding,
                      torch::Tensor davg,
                      torch::Tensor dstd,
                      torch::Tensor degree_gain,
                      torch::Tensor w1,
                      torch::Tensor b1,
                      torch::Tensor idt1,
                      torch::Tensor w2,
                      torch::Tensor b2,
                      torch::Tensor idt2,
                      torch::Tensor w3,
                      torch::Tensor b3,
                      torch::Tensor idt3,
                      torch::Tensor gate_table,
                      int64_t act,
                      int64_t type_one_side,
                      int64_t concat_tebd,
                      int64_t write_rotation,
                      int64_t smooth,
                      int64_t axis,
                      int64_t resnet2,
                      int64_t resnet3,
                      double rcut,
                      double rcut_smth,
                      double protection,
                      double nnei,
                      int64_t basis_dim);

// dE/d(edge_vec) from dE/d(grrg); consumes the saved tensors of the forward.
torch::Tensor dpa1_graph_descriptor_backward(
    torch::Tensor d_grrg,
    std::optional<torch::Tensor> d_rot_mat,
    torch::Tensor gr,
    torch::Tensor order,
    torch::Tensor pair_table,
    torch::Tensor pre2_saved,
    torch::Tensor g_saved,
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor atype,
    torch::Tensor davg,
    torch::Tensor dstd,
    torch::Tensor degree_gain,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor idt1,
    torch::Tensor w2,
    torch::Tensor b2,
    torch::Tensor idt2,
    torch::Tensor w3,
    torch::Tensor b3,
    torch::Tensor idt3,
    torch::Tensor gate_table,
    int64_t act,
    int64_t type_one_side,
    int64_t smooth,
    int64_t axis,
    int64_t resnet2,
    int64_t resnet3,
    double rcut,
    double rcut_smth,
    double protection,
    double nnei);

// Energy fitting MLP on the flat node axis. Returns (atom_energy (N, 1) fp64,
// saved layer pre-activations) for graph_fitting_backward.
std::tuple<torch::Tensor, torch::Tensor> graph_fitting(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act);

// dE/d(x) from dE/d(atom_energy); consumes the saved pre-activations.
torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act);

// Layer geometry of one fitting network, shared by the operators that
// evaluate it over a run of nodes.
struct FittingLayerPlan {
  std::vector<long> offset;  //!< Prefix sum of the hidden widths.
  long width_max;            //!< Widest hidden layer.
  int n_layer;

  long saved_width() const { return offset[n_layer]; }
};

FittingLayerPlan fitting_layer_plan(const std::vector<torch::Tensor>& ws);

// Routes of the fitting kernels (P2.1). A run is served either by the
// per-layer SIMT kernels or by the fused network kernel in one of the panel
// shapes compiled for its hidden width; the rules of the dispatch choose
// between them from the device and the run size, and a fitting-route table
// measured at freeze time on the deployment device names the run sizes at
// which the measurement departs from the rules.
/// The dispatch rules decide the route.
constexpr int64_t kFittingRules = 0;
/// The per-layer SIMT kernels serve the run.
constexpr int64_t kFittingPerLayer = -1;

// Whether the fused network kernel can serve this network (one hidden width,
// at most eight layers) on a run of ``run_nodes`` nodes under the rules.
bool fitting_fused_serves(const FittingLayerPlan& plan,
                          const std::vector<torch::Tensor>& ws,
                          long run_nodes);

// The route of a run of ``run_nodes`` nodes under a fitting-route table
// measured at freeze time: kFittingPerLayer, kFittingRules, or the key of a
// fused shape. An empty, malformed or foreign-fingerprint table leaves every
// run to the rules.
int64_t fitting_route(const FittingLayerPlan& plan,
                      const std::vector<torch::Tensor>& ws,
                      long run_nodes,
                      const std::vector<int64_t>& table);

// Floats of the transposed weight sheets the fused network streams.
long fitting_fused_transposed_floats(const std::vector<torch::Tensor>& ws);

// Transpose every weight into the row-major (width, pitch) sheets the fused
// network's backward reads, zero-padded past each layer's input width.
void fitting_fused_transpose(cudaStream_t stream,
                             const FittingLayerPlan& plan,
                             const std::vector<torch::Tensor>& ws,
                             float* wt);

// Evaluate the fitting network over one contiguous run of nodes. Every
// full-width pointer is already indexed from the run's first node, so the same
// code serves the whole node axis and a single tile of it. ``saved`` and
// ``activation`` are sized for the run rather than for the system.
// Only a paired forward/backward with private scratch may opt into
// save_tanh_slope. Both calls must use the same setting. The public
// graph_fitting operator always saves pre-activations.
void fitting_forward_range(cudaStream_t stream,
                           const FittingLayerPlan& plan,
                           const float* x,
                           long input_width,
                           const long* atype,
                           const std::vector<torch::Tensor>& ws,
                           const std::vector<torch::Tensor>& bs,
                           const std::vector<int64_t>& resnets,
                           const torch::Tensor& w_head,
                           const torch::Tensor& b_head,
                           const torch::Tensor& bias_atom_e,
                           int64_t act,
                           long run_nodes,
                           float* saved,
                           float* const activation[2],
                           double* e,
                           bool save_tanh_slope = false);

// Propagate the head cotangent of one run of nodes back to the input.
// A consumer of just the leading input_columns may skip whole trailing
// column tiles. The d_x row stride remains the full input width.
void fitting_backward_range(cudaStream_t stream,
                            const FittingLayerPlan& plan,
                            const double* d_e,
                            const float* saved,
                            const std::vector<torch::Tensor>& ws,
                            const std::vector<torch::Tensor>& bs,
                            const std::vector<int64_t>& resnets,
                            const torch::Tensor& w_head,
                            int64_t act,
                            long run_nodes,
                            float* dh,
                            float* dh_next,
                            float* d_x,
                            int input_columns = -1,
                            bool save_tanh_slope = false);

// Energy, and the input cotangent written over the input in place, of one run
// of nodes through the fused network kernel (P2.1). ``route`` comes from
// fitting_fused_serves / fitting_route; the caller guarantees that a shape
// serves the run. ``wt`` holds the transposed weight sheets of the network.
void fitting_energy_gradient_range(cudaStream_t stream,
                                   const FittingLayerPlan& plan,
                                   const float* x,
                                   long input_width,
                                   const long* atype,
                                   const std::vector<torch::Tensor>& ws,
                                   const std::vector<torch::Tensor>& bs,
                                   const std::vector<int64_t>& resnets,
                                   const torch::Tensor& w_head,
                                   const torch::Tensor& b_head,
                                   const torch::Tensor& bias_atom_e,
                                   int64_t act,
                                   const float* wt,
                                   const double* d_e,
                                   long run_nodes,
                                   float* saved,
                                   double* e,
                                   float* d_x,
                                   int64_t route);

// Scatter dE/d(edge_vec) into per-node force, per-frame virial and (optional)
// per-node virial. A rank-two ``edge_spin_gradient`` adds the per-source total
// of the magnetic cotangent, which shares the source grouping the force
// reduction already walks; a rank-one empty tensor denotes its absence.
// Returns (force (N, 3), atom_virial (N, 3, 3) or empty, virial (nf, 3, 3),
// magnetic_force (N, 3) or a rank-one empty sentinel).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
edge_force_virial(torch::Tensor g_e,
                  torch::Tensor edge_vec,
                  torch::Tensor edge_index,
                  torch::Tensor edge_mask,
                  torch::Tensor destination_order,
                  torch::Tensor destination_row_ptr,
                  torch::Tensor source_order,
                  torch::Tensor source_row_ptr,
                  torch::Tensor n_node_per_frame,
                  torch::Tensor edge_spin_gradient,
                  c10::SymInt node_capacity,
                  bool want_atom_virial);
