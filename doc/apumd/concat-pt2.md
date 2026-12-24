# Deploy a compressed DPA1 concat model with Kokkos

Use this workflow to run a trained FP32 DPA1-L0 potential on a CUDA GPU
with the PyTorch Exportable backend. The output is a compiled `.pt2`
archive for molecular dynamics. Keep the original weights and training
data for future exports. An encoded APU package (`model.pb`) cannot be
used as input. See [Convert an existing TensorFlow CNN](index.md#convert-an-existing-tensorflow-cnn)
for the separate CNN conversion workflow.

The `fast26g` benchmark label refers to an eligible FP32 model, packed
concat coefficients, the Kokkos guard and its scalar in thermo output.
There is no `fast26g` command-line option. The examples below use a
single potential, one GPU per MPI rank and a periodic Au–water cell.
See the [V100 benchmark](benchmark.md) for paired timings, memory usage
and the effect of changing the MPI processor grid.

Start with an uncompressed `.pte` or `.pt2` that contains the learned model.
Keep `tebd_input_mode="concat"` and the trained `type_one_side` setting.
A one-sided descriptor uses one table per neighbor type. A two-sided
descriptor needs one table per ordered center and neighbor pair. With
three types the table has three or nine rows respectively. Budget for
the quadratic growth before exporting a large type map.

Check the [descriptor and fitting requirements](../model/train-se-atten.md#model-compression).
The fused route requires an exportable graph, a compatible mixed-type
energy fit, `attn_layer=0`, `lmax=1`, `set_davg_zero=true` with zero
means, a standard environment matrix and a tanh or SiLU embedding.
The descriptor must have `resnet_dt=false` and no excluded type pairs.
The APUMD-specific `apumd_enable` and `apumd_two_side_strip` overrides
must be off. These are eligibility checks. Changing the trained descriptor
to satisfy them can change the potential.

## Build the exporter and the MD runtime together

Use the same source revision for the Python package, C++ backend, CUDA
operators and LAMMPS integration. Record `git rev-parse HEAD` for each
build. The following Linux example targets a V100 with CUDA 12.6,
PyTorch 2.11.0+cu126, and Kokkos Volta70. Start with the
[source build prerequisites](../install/install-from-source.md) in an
isolated environment with a CUDA-enabled PyTorch installation. Check that
the toolkit, driver and PyTorch build all support the target GPU. Run the
following commands from the repository root in the same Bash session.
Use a separate prefix and a fresh LAMMPS tree for each branch.

```bash
export DP_SRC="$PWD"
export DP_ROOT="$HOME/opt/deepmd-$(git rev-parse --short=12 HEAD)"
export CUDAARCHS=70 TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_BUILD_PARALLEL_LEVEL=6
export TORCH_LIB="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())'
nvcc --version
export DP_VARIANT=cuda DP_ENABLE_PYTORCH=1 DP_ENABLE_TENSORFLOW=0
CMAKE_ARGS="-DDEEPMD_BUILD_KERNELS_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70" \
    python -m pip install -e .
cmake -S source -B "$DP_ROOT/build" \
    -DCMAKE_INSTALL_PREFIX="$DP_ROOT" -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_PYTORCH=ON -DUSE_PT_PYTHON_LIBS=ON -DENABLE_TENSORFLOW=OFF \
    -DUSE_CUDA_TOOLKIT=ON -DDEEPMD_BUILD_KERNELS_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build "$DP_ROOT/build"
cmake --install "$DP_ROOT/build"
test -s "$DP_ROOT/lib/libdeepmd_backend_ptexpt.so"
test -s "$DP_ROOT/lib/libdeepmd_kernels_cuda.so"
```

Build [LAMMPS in built-in mode](../install/install-lammps.md)
with the same MPI installation. Set `LMP_SRC` to a fresh LAMMPS source
tree, for example the `patch_4Jul2026` release. Include the integration
once at the end of its CMake file.

```bash
: "${LMP_SRC:?Set LMP_SRC to the LAMMPS source directory}"
line="include(\"$DP_SRC/source/lmp/builtin.cmake\")"
if ! grep -Fxq "$line" "$LMP_SRC/cmake/CMakeLists.txt"; then
    printf '\n%s\n' "$line" >>"$LMP_SRC/cmake/CMakeLists.txt"
fi
cmake -S "$LMP_SRC/cmake" -B "$DP_ROOT/lmp-build" \
    -DCMAKE_CXX_COMPILER="$LMP_SRC/lib/kokkos/bin/nvcc_wrapper" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$DP_ROOT" \
    -DCMAKE_INSTALL_PREFIX="$DP_ROOT" -DLAMMPS_INSTALL_RPATH=ON \
    -DBUILD_MPI=ON -DBUILD_OMP=ON -DPKG_KOKKOS=ON \
    -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON -DKokkos_ARCH_VOLTA70=ON
cmake --build "$DP_ROOT/lmp-build"
cmake --install "$DP_ROOT/lmp-build"
export LD_LIBRARY_PATH="$DP_ROOT/lib:$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LMP="$DP_ROOT/bin/lmp"
"$LMP" -h > "$DP_ROOT/lmp-help.txt"
grep -F deepmd/kk "$DP_ROOT/lmp-help.txt"
grep -F apumd/guard/kk "$DP_ROOT/lmp-help.txt"
```

The C++ loader looks for the backend next to the installed libraries
and loads `libdeepmd_kernels_cuda.so` by name. Start with a clean
environment without stale plugin overrides. For a split installation,
`DP_BACKEND_PLUGIN_PATH` names a **directory** and `DP_PLUGIN_PATH`
takes the **file** of a custom operator library. Put the directory of
that same file first on `LD_LIBRARY_PATH`. Loading two copies can
register the same operator twice. The examples use a single prefix and
need neither override.

For a multi-stage image, keep the CUDA development tools, the Python
environment, editable source tree and installation prefix in the runtime
stage. AOTInductor needs a writable build cache. When using an external
`Dockerfile.d3-tf` recipe, set `DEEPMD_REPO` to the repository containing
the changes and `DEEPMD_BRANCH` to the full published commit SHA.
Use `KOKKOS_ARCHES=volta70` and `TORCH_CUDA_ARCH_LIST=7.0` for this target.
For that recipe, set `LMP=/opt/deepmd_root/bin/lmp_volta70` in the
running container and repeat the style checks. The optional D3 pair
style is unnecessary here.

## Export and check the selected operator

Run on the target GPU. Verify the Python extension in a fresh process
before compression. From a PyTorch Exportable training checkpoint,
first run `dp --pt-expt freeze -c model.ckpt.pt -o model`. Use the
actual output, `model.pte` or `model.pt2`, as the input to compression.
Skip freezing if you already have an uncompressed export.

```bash
export DP_CUDA_INFER=0 DP_TRITON_INFER=0
python - <<'PY'
import torch

import deepmd.pt.cxx_op
from deepmd.env import SHARED_LIB_DIR

print(torch.__version__, torch.cuda.get_device_name(0), SHARED_LIB_DIR)
op = "deepmd::dpa1_canonical_energy_force_concat"
if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "CUDA"):
    raise RuntimeError("Rebuild the CUDA extension in this Python environment")
PY
dp --pt-expt compress -i model.pt2 -o fused.pt2 -t input.json
```

The `-t` option requires the original training script and access to the
training data. Omit it when the input already records the minimum neighbor
distance. Do not choose a distance from an unrelated system. Replacing a
shared library cannot change the graph in an existing PT2 file. Leave
the table overflow check frequency at `-1`. The lookup uses the endpoint
outside the extrapolation range and does not signal overflow. Validate
short contacts representative of the intended simulation.

Inspect the new archive before starting a long simulation. The following
check applies to the canonical ABI in this checkout.

```bash
python - <<'PY'
import json
import zipfile

with zipfile.ZipFile("fused.pt2") as z:
    meta = json.loads(z.read("model/extra/metadata.json"))
    wrappers = [
        name for name in z.namelist() if name.endswith((".wrapper.cpp", ".wrapper.json"))
    ]
    print(meta["type_map"], meta["lower_input_kind"], meta["graph_edge_dtype"])
    if (
        meta.get("lower_input_kind") != "dpa_canonical"
        or meta.get("canonical_evaluator") != "dpa1"
        or meta.get("canonical_index_storage") != "byte_words"
        or meta.get("graph_edge_dtype") != "float32"
        or meta.get("canonical_requires_source_csr") is not False
        or not any(b"dpa1_canonical_energy_force_concat" in z.read(n) for n in wrappers)
    ):
        raise RuntimeError("The archive does not contain the expected fused graph")
PY
```

This check targets the fused graph that omits unused source CSR inputs.
A compatible archive passing the check can reuse the updated CUDA library
without re-export. A `graph` archive can be valid for FP64 or a fallback
implementation.
Check model eligibility, operator registration and the export environment
when the FP32 fusion is expected. An older `dpa1_canonical` backend expects
different index tensors. Rebuild and re-export together. Editing metadata
cannot convert those tensors.

## Choose the runtime settings

Set the same options on each rank before launching the program. Use
fresh processes to change the settings because CUDA graph replay can
reuse previously captured work.

```bash
export DP_DPA1_CONCAT_PACK=1 DP_APUMD_PEER_FOLD=0
export DP_CUDA_INFER=0 DP_TRITON_INFER=0
export OMP_NUM_THREADS=2
export DP_INTRA_OP_PARALLELISM_THREADS=2 DP_INTER_OP_PARALLELISM_THREADS=1
```

| Variable              | Default           | When to change it                                                                                             |
| --------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------- |
| `DP_DPA1_CONCAT_PACK` | `1` when eligible | Try `0` to save the temporary packed table if device memory is tight.                                         |
| `DP_APUMD_PEER_FOLD`  | `0`               | Try `1` on every rank only when testing eligible same-peer force exchanges.                                   |
| `DP_CUDA_INFER`       | `0`               | Controls optional CUDA inference during tracing. Automatic export can select fused CUDA operators internally. |
| `DP_TRITON_INFER`     | `0`               | For the separate graph fallback, `1` during export enables supported Triton kernels.                          |

The last two flags cannot rewrite the operators in a frozen archive.
The thread counts above are example settings for a rank with two CPU
cores. Adjust them to the scheduler allocation.

## Validate a fixed structure before timing

Use the element order for the **LAMMPS atom types** in your data file.
For example, the commands below assume that types 1, 2 and 3 are O, H
and Au. Save them as `in.check` next to the archive and the structure.

```text
units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data Conf-relaxed
pair_style deepmd/kk fused.pt2
pair_coeff * * O H Au
neighbor 1.0 bin
compute vp all pressure NULL pair
thermo_style custom step pe vol c_vp[1] c_vp[2] c_vp[3] c_vp[4] c_vp[5] c_vp[6]
thermo_modify lost error format float %.17g
run 0
write_dump all custom force.dump id type fx fy fz modify sort id format float %.17g
```

```bash
"$LMP" -k on g 1 -sf kk -in in.check -log log.check
```

Repeat in a separate directory with the reference model and identical
geometry. Compare the energy per atom and forces aligned by atom ID and
type. IDs can have gaps. Compare the six pair pressure components at the
same volume, excluding kinetic pressure. To recover the potential virial
in eV, multiply the pressure in bar by the volume in cubic angstroms and
divide by approximately `1.6021766e6`. Check for non-finite values before
applying your tolerances.

For throughput, use the same integrator, time step, neighbor settings
and output frequency on an exclusive GPU. Discard a warm-up segment and
divide the timed loop seconds by the number of steps and atoms. Repeat
from fresh processes. Report a reproducible capacity bracket by giving
the largest size that passed twice and the first observed failure,
including its cause. A completed short run alone cannot establish
long-term MD stability.

## Use the V100 inference path

Rebuild the CUDA extension for SM70. Build the fitting and canonical
translation units together and install the complete
`libdeepmd_kernels_cuda.so`. Rebuild LAMMPS with the same DeePMD source
tree and Kokkos to include the optional guard. An existing canonical
concat PT2 that already omits unused source CSR inputs needs no new
weights or export.

The packed lookup runs on the SM70 compilation target for aligned
64-channel concat tables with one warp per row. The backward pass batches
up to 32 edges per warp and keeps the fixed-point source attribution.
Other targets and unsupported layouts retain their original dispatch.
The layered FP32 fitting path reuses tanh derivatives on a Volta 7.0
device for a 256-component descriptor plus eight type features, three
256-wide layers and a node tile of at least 8192. It still computes the
energy from the full input. It skips only type-feature derivatives that
do not contribute to coordinate forces. The fitting optimization can
also serve a strip model with that shape.

### Budget for the lookup workspace

For a 64-channel FP32 concat table, the SM70 implementation can read
four channels of the same lane in one vector load. It interleaves them
once per operator call. Forward and backward reuse that layout for all
node tiles with one warp per row. The export format and polynomial
coefficients stay unchanged. The extra tensor is the size of the
original table, up to 64 MiB per call. The allocator may reserve more.
This option defaults to enabled on SM 7.0 with at least 8192 nodes
in the operator input. Larger tables, other devices and strip retain
their existing layout. Extra allocator pressure can still cause an
out-of-memory error. Disable packing before the run if space is tight.

## Check temperature and peak force on the device

For dynamics with the built-in Kokkos package, define the monitored
group and its temperature compute before the guard. For example, for
an O, H, Au system in metal units the following commands check the
water every five steps.

```text
group water type 1 2
compute Twater water temp/kk
fix protect water apumd/guard/kk 5 Twater 1500 150 error hard
```

Use this in place of a halt condition that checks the same two limits.
Keep the integrator, neighbor settings, thermo outputs and any other
safety checks unchanged. The guard compares the group temperature in K
and maximum Euclidean force norm in eV/angstrom with the given limits.
It uses owned atoms and an MPI maximum. Exceeding either limit or
encountering a non-finite value triggers the guard. An exact match to
a finite limit is allowed. The compute must be a `temp/kk` compute on
the same group. The interval must be a positive integer and the limits must
be finite and positive. The sample limits are system-specific. Keep
the thresholds and check frequency validated for your simulation.
An excursion between checks can go undetected.

Use `error hard` for an error exit or `error soft` to request a timeout.
For a soft stop, inspect the log and check the number of completed steps
even if the process exits successfully. Keep `fix halt` for arbitrary
expressions and minimization. The optional guard applies to dynamics. Verify that the group is
nonempty. A water-only guard cannot detect a force spike on an atom
outside that group.

The guard exposes the current group peak as a global intensive scalar.
To also use it in thermo output, place the output commands after the
fix definition. For the example above, keep the same fields and interval
as the corresponding host reduction.

```text
thermo 5
thermo_style custom step pe temp c_Twater f_protect
thermo_modify flush yes lost error format float %.16g colname -1 c_Fpeak
```

Here `protect` is the fix ID. The scalar reads the current forces, even
at step zero and on steps between guard checks. Each query performs
an MPI maximum. Keep any separate atom ID reduction if the hottest atom
is needed. The guard maps a non-finite force norm to infinity and uses
the same empty-group sentinel as `compute reduce max`.

To exercise the guard separately, point `DP_APUMD_LMP` at the rebuilt
executable and run the test on one idle GPU.

```bash
DP_APUMD_LMP="$LMP" python -m pytest -q source/lmp/tests/test_apumd_guard_kokkos.py
```

## Run a short single-GPU trajectory

Save the following as `in.auwater` next to `fused.pt2` and `Conf-relaxed`.
This example assumes a periodic cell with the O, H, Au type order above,
masses and initial velocities appropriate for 295 K. It holds Au fixed
and integrates only the water. It runs four 20-step segments at 0.5 fs
with the same guard and output interval as the benchmark. The example
is a short timing test. Adapt the physical setup and equilibration to
your system before using it for production.

```text
units metal
boundary p p p
atom_style atomic
atom_modify map yes
processors ${px} ${py} 1
read_data Conf-relaxed
replicate ${nx} ${ny} 1
pair_style deepmd/kk fused.pt2
pair_coeff * * O H Au
neighbor 1.0 bin
timestep 0.0005
group water type 1 2
group solid type 3
compute Twater water temp/kk
fix bath water nvt temp 295 295 0.1
fix drift all momentum 10000 linear 1 1 1 angular
velocity solid set 0.0 0.0 0.0
fix hold solid setforce 0.0 0.0 0.0
fix protect water apumd/guard/kk 5 Twater 1500 150 error hard
thermo 5
thermo_style custom step pe temp c_Twater f_protect
thermo_modify flush yes lost error format float %.16g colname -1 c_Fpeak
run 20
run 20
run 20
run 20
```

Use one visible GPU. Start with the original cell. Replicate only a
cell that tiles periodically without overlaps. For an input containing
62,544 atoms, the second command runs 1,000,704 atoms.

```bash
"$LMP" -k on g 1 -sf kk -var px 1 -var py 1 -var nx 1 -var ny 1 \
    -in in.auwater -log log.single
"$LMP" -k on g 1 -sf kk -var px 1 -var py 1 -var nx 4 -var ny 4 \
    -in in.auwater -log log.large
```

Check that the log reports the expected atom count, four completed
segments, finite energies, temperatures and peak forces, and no lost
atoms. Discard the first segment. For each remaining segment multiply
the loop time in seconds by `1e9` and divide by 20 and by the **global**
atom count. Report the median in ns/step/atom. For comparisons alternate
both orders across fresh processes on the same idle GPU. Record clock
speed, temperature and peak device memory. A sampled peak can miss a
short allocation.

## Run on four GPUs

The variables `nx` and `ny` replicate the physical cell. The variables
`px` and `py` partition it into MPI subdomains and must multiply to the
rank count for this one-layer processor grid. Keep the cell fixed when
measuring strong scaling. For a slab, first compare a `2 2 1` grid
against four slices along the longer in-plane axis. For the same
`4 4 1` replicated cell, try `1 4 1` if y is longer or `4 1 1` if x is
longer. The optimum depends on neighbor counts, halo volume, load
balance and transport. Check the result on your hardware.

The example uses Open MPI, four allocated hosts with one available GPU
each, a shared working directory and an identical install on each host.
Set `HOSTFILE` to a file with one host per line and one slot per host.
The transport uses host staging and TCP, so it does not require
GPU-aware MPI. Pass `-k on g 1` for one GPU **per host**. For four
ranks on one four-GPU host with all four devices visible to each rank,
use `-k on g 4` and replace the host mapping accordingly. Respect any
GPU binding applied by the scheduler.

```bash
: "${HOSTFILE:?Set HOSTFILE to the Open MPI hostfile}"
for grid in "2 2" "1 4"; do
    read -r px py <<< "$grid"
    mpirun -np 4 --hostfile "$HOSTFILE" --map-by ppr:1:node --bind-to none \
        --mca pml ob1 --mca btl self,tcp \
        -x LD_LIBRARY_PATH -x DP_DPA1_CONCAT_PACK -x DP_APUMD_PEER_FOLD \
        -x DP_CUDA_INFER -x DP_TRITON_INFER -x OMP_NUM_THREADS \
        -x DP_INTRA_OP_PARALLELISM_THREADS -x DP_INTER_OP_PARALLELISM_THREADS \
        "$LMP" -k on g 1 -sf kk -pk kokkos gpu/aware off \
        -var px "$px" -var py "$py" -var nx 4 -var ny 4 \
        -in in.auwater -log "log.mpi-${px}x${py}" || exit 1
done
```

Repeat the fixed-frame check on the same replicated geometry and
processor grid before production. Insert `processors` before `read_data`
and `replicate` immediately after it in `in.check`. Compare against one
rank on the identical replicated system. With a split installation,
also forward any required plugin variables to every rank.

### Try coalescing same-peer force exchanges

Keep `DP_APUMD_PEER_FOLD=0` for the reference run. To try the optional
optimization, set `DP_APUMD_PEER_FOLD=1` on **all** ranks, repeat the
fixed-frame check and rerun the same grid with distinct log names.
This can combine the two face exchanges along an axis when they use
the same remote peer. An axis split across two ranks can meet this
condition. An axis split across four distinct ranks normally cannot.

This path requires a single compact canonical potential, Newton off,
no null atom types, no explicit halo or long-range module and a
one-layer brick exchange plan. Only eligible three-component force
messages are combined. Other exchanges keep their original order.
Leave the option off if it does not improve the full step time. A
change in the LAMMPS `Comm` column alone does not measure the overall
benefit because some force communication is included in `Pair`.

## Optional two-node coordinate exchange

Use an unmodified LAMMPS tree for the normal build. For a separate
two-node executable, apply the [optional patch](../../examples/apumd/lammps-4Jul2026-forward.patch)
to a clean LF checkout of LAMMPS `patch_4Jul2026` before the built-in
build above. Use a fresh build directory. The Newton force fix works
with either executable.

```bash
patch_file="$DP_SRC/examples/apumd/lammps-4Jul2026-forward.patch"
git -C "$LMP_SRC" apply --check "$patch_file"
git -C "$LMP_SRC" apply "$patch_file"
```

The patch adds an opt-in coordinate path. Start a new process for each
setting and use the same flags on both ranks. On a periodic 2 × 1 × 1
brick with one exchange layer per axis, the two X faces share a peer.
Send them together in double precision, then update Y and Z ghosts in
order on the GPU. Other grids, ghost velocities, host forward packing
and GPU-aware MPI retain the normal exchange. Explicitly request
`processors 2 1 1` before `read_data`. Use one visible GPU per rank.

For a two-node Open MPI 4.1.2 TCP run with 30,243 atoms, the following
settings reduced time spent on the coordinate and force exchanges.
The TCP thresholds are job-local tuning parameters. Benchmark again
when the halo size, transport or MPI version changes.

```bash
export DP_DPA1_CONCAT_PACK=1 DP_APUMD_PEER_FOLD=1 DP_APUMD_FORWARD=1
mpirun -np 2 --map-by ppr:1:node --mca pml ob1 --mca btl self,tcp \
    --mca btl_tcp_eager_limit 262144 --mca btl_tcp_max_send_size 524288 \
    -x DP_DPA1_CONCAT_PACK -x DP_APUMD_PEER_FOLD -x DP_APUMD_FORWARD \
    "$LMP" -k on g 1 -sf kk -pk kokkos newton off neigh full gpu/aware off \
    -in "$INPUT"
```

With Newton off, the pair style returns ghost forces. With Newton on,
Verlet handles that exchange and the pair force fold is inactive.
Per-atom stress and model deviation have separate reductions. To retest
the other configuration, set `DP_APUMD_PEER_FOLD=0` and switch to
`newton on neigh half`. For a coordinate baseline, unset
`DP_APUMD_FORWARD` on both ranks and remove the corresponding `-x`.
Compare the total loop time because the force return is accounted in
different LAMMPS timer sections. Verify energies, forces and pressure
on identical frames before starting production.

### Local periodic images and isotropic pressure

Both options below are off by default. Use the same values on both
ranks and start a new process after changing settings.

- `DP_APUMD_LOCAL_IMAGES=1` reuses model rows for periodic Y and Z
  images. It requires `DP_APUMD_PEER_FOLD=1`, Newton off, an independent
  short-range canonical model and a 2 × 1 × 1 Kokkos brick with one swap
  layer per axis. Remote X atoms and periodic edge displacements are
  preserved.
- `DP_APUMD_NPT_REDUCE=1` requires the optional
  [pressure patch](../../examples/apumd/lammps-4Jul2026-npt.patch).
  It combines kinetic energy and the three diagonal virials in a
  four-double MPI sum at each isotropic update. This keeps the original
  integration schedule. The tested case uses two ranks, standard Kokkos
  temperature and 3D scalar pressure, without KSpace or tail corrections.

Apply the additional patch to the same clean LF source tree as the
forward patch before configuring LAMMPS. Use a fresh build directory.

```bash
p="$DP_SRC/examples/apumd/lammps-4Jul2026-npt.patch"
git -C "$LMP_SRC" apply --check "$p"
git -C "$LMP_SRC" apply "$p"
```

After rebuilding, use the preceding launch command with these additional
exports and pass both variables to mpirun using `-x DP_APUMD_LOCAL_IMAGES`
and `-x DP_APUMD_NPT_REDUCE` before the executable.

```bash
export DP_APUMD_LOCAL_IMAGES=1 DP_APUMD_NPT_REDUCE=1
```

For the 241,944 and 483,888 atom tests we used TCP eager and max send
thresholds of 1048576 and 2097152 bytes. Benchmark the actual transport
and compare against a single-rank reference before production.

### Two-node V100 measurements

The [timing windows](kokkos-two-rank.csv) cover a 30,243-atom B–C
cell and replicas. Each rank used one V100-SXM2 (16 GB) on its own node.
We ran a compressed FP32 DPA1-L0 PT2 model with LAMMPS 4 Jul 2026,
Open MPI 4.1.2 over TCP and GPU-aware MPI disabled. The isotropic NPT
run used 3000 K, 1 bar, a 1 fs step, damping times of 0.1 and 1 ps,
and a 1 Å skin with neighbor checks every step. Use the launch settings
above for two ranks and Newton on with half lists for one rank.

Each CSV row is one launch. Discard the warmup and take the median of
all three loop times per step pooled across launches of the same test,
build, atom count and rank count. The 30,243-atom tests used two launches
per setting and 300 warmup steps followed by three 500-step windows.
The reference is the single-rank executable used before the Newton fix.

| Test (ms/step)                          |           apu |           dev |
| --------------------------------------- | ------------: | ------------: |
| Periodic images off → on                | 4.180 → 3.892 | 4.180 → 3.807 |
| Images and NPT reduction off → on       | 4.096 → 3.709 | 4.097 → 3.798 |
| One → two ranks, thermo every 100 steps | 4.787 → 3.799 | 4.794 → 3.719 |

The `images` and `combined` trials used two ranks, with peer folding,
forward exchange and TCP thresholds held fixed. The first trial preceded
the NPT patch. Both trials printed thermodynamics every 500 steps.
The separate `cadence` trial used both options on two ranks. Its two-rank
cost was 125.63 and 122.96 ns per step per atom, respectively. Network
load varies between trials. Compare settings within each trial.

For `scale`, use 2 × 2 × 2 replicas on one and two ranks. The measured
241,944-atom speedups were 1.63× (apu) and 1.69× (dev). With 4 × 2 × 2
replicas on two ranks the weak scaling efficiencies were 88.0% and
89.4%, computed as the one-rank time divided by the two-rank time at
equal atoms per rank. Both `single` builds also completed four 20-step
windows with 4 × 3 × 3 replicas (1,088,748 atoms) on one GPU.
