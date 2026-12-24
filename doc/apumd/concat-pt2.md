# Deploy a compressed DPA1 concat model with Kokkos

Use this workflow to run a trained FP32 DPA1-L0 potential on a CUDA GPU
with the PyTorch Exportable backend. The output is a compiled `.pt2`
archive for molecular dynamics. Keep the original weights and training
data for future exports. An encoded APU package (`model.pb`) cannot be
used as input.

Start with an uncompressed `.pte` or `.pt2` that contains the learned model.
Keep `tebd_input_mode="concat"` and the trained `type_one_side` setting.
A one-sided descriptor uses one table per neighbor type. A two-sided
descriptor needs one table per ordered center and neighbor pair. With
three types the table has three or nine rows respectively. Budget for
the quadratic growth before exporting a large type map.

Check the [descriptor and fitting requirements](../model/train-se-atten.md#model-compression).
The fused route requires a compatible mixed-type energy fit, zero attention
layers, `lmax=1`, zero descriptor means, and the standard environment
matrix. Excluded pairs, embedding residual time steps and APUMD-specific
strip or padding overrides are outside this route. Preserve the settings
of the trained model.

## Build the exporter and the MD runtime together

Use the same source revision for the Python package, C++ backend, CUDA
operators and LAMMPS integration. Record `git rev-parse HEAD` for each
build. The following Linux example targets a V100 with CUDA 12.6,
PyTorch 2.11.0+cu126, and Kokkos Volta70. Start with the
[source build prerequisites](../install/install-from-source.md) in an
isolated environment with a CUDA-enabled PyTorch installation.

```bash
export DP_SRC="$PWD"
export DP_ROOT="$HOME/opt/deepmd-$(git rev-parse --short=12 HEAD)"
export CUDAARCHS=70 TORCH_CUDA_ARCH_LIST=7.0
export CMAKE_BUILD_PARALLEL_LEVEL=6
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
export LD_LIBRARY_PATH="$DP_ROOT/lib:${LD_LIBRARY_PATH:-}"
"$DP_ROOT/bin/lmp" -h | grep -F deepmd/kk
```

For a multi-stage image, keep the CUDA development tools, the Python
environment, editable source tree and installation prefix in the runtime
stage. AOTInductor needs a writable build cache. When using an external
`Dockerfile.d3-tf` recipe, set `DEEPMD_REPO` to the repository containing
the changes and `DEEPMD_BRANCH` to the full published commit SHA.
Use `KOKKOS_ARCHES=volta70` and `TORCH_CUDA_ARCH_LIST=7.0` for this target.
That recipe installs `/opt/deepmd_root/bin/lmp_volta70`. Substitute this
binary for `$DP_ROOT/bin/lmp` below. The optional D3 pair style is not
required for this example.

## Export and check the selected operator

Run on the target GPU. Verify the Python extension in a fresh process
before compression.

```bash
python - <<'PY'
import torch
import deepmd.pt.cxx_op
from deepmd.env import SHARED_LIB_DIR

print(torch.__version__, torch.cuda.get_device_name(0), SHARED_LIB_DIR)
op = "deepmd::dpa1_canonical_energy_force_concat"
if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "CUDA"):
    raise RuntimeError("Rebuild the CUDA extension in this Python environment")
PY
dp --pt-expt compress -i model.pte -o fused.pt2 -t input.json
```

The `-t` option requires the original training script and access to the
training data. Omit it when the input already records the minimum neighbor
distance. Do not choose a distance from an unrelated system. Replacing a
shared library cannot change the graph in an existing PT2 file.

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
        or not any(b"dpa1_canonical_energy_force_concat" in z.read(n) for n in wrappers)
    ):
        raise RuntimeError("The archive does not contain the expected fused graph")
PY
```

A `graph` archive can be valid for FP64 or a fallback implementation.
Check model eligibility, operator registration and the export environment
when the FP32 fusion is expected. An older `dpa1_canonical` backend expects
different index tensors. Rebuild and re-export together. Editing metadata
cannot convert those tensors. The current C++ backend looks for
`libdeepmd_kernels_cuda.so` beside the other operators. Avoid loading a
second copy through `DP_PLUGIN_PATH`.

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
"$DP_ROOT/bin/lmp" -k on g 1 -sf kk -in in.check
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

### Choose the lookup workspace on V100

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

Set the variable before launching LAMMPS on every rank. Start a new
process when changing it, since replay reuses the captured work.

```bash
export DP_DPA1_CONCAT_PACK=1  # use interleaved coefficients when eligible
# For a memory-constrained run, choose this setting instead.
# export DP_DPA1_CONCAT_PACK=0
```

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
the same group. The interval must be a positive integer.

Use `error hard` for an error exit or `error soft` to request a timeout.
For a soft stop, inspect the log and check the number of completed steps
even if the process exits successfully. Keep `fix halt` for arbitrary
expressions and minimization. The optional guard applies to dynamics.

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
DP_APUMD_LMP="$DP_ROOT/bin/lmp" python -m pytest -q source/lmp/tests/test_apumd_guard_kokkos.py
```
