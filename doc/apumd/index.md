# Train and export APUMD models

APUMD uses a DPA1 descriptor with zero attention layers and a device-specific
encoding of the learned potential. The training tools can produce two kinds
of files ending in `.pb`. Use the contents and origin of the file to choose
the right workflow.

| Artifact | Use |
| --- | --- |
| `apumd/frozen_model.pb` | Frozen TensorFlow CNN graph for software inference or conversion |
| `apumd/model.pb` | Encoded device package for a compatible APU |
| `.pt` training checkpoint | Resume training or initialize compatible weights |
| `.pth` or `.pte` | PyTorch or PyTorch Exportable model for numerical checks |
| `.pt2` | Compiled PyTorch Exportable deployment archive for its target runtime |

## Prepare the environment

Install DeePMD-kit from the checkout that contains these changes. Follow
the [source build instructions](../install/install-from-source.md) for
your selected backend. Install TensorFlow for TF training, PyTorch for
PT training, or a PyTorch version supported by the exportable backend for
PT-Expt. Build the corresponding custom operators against the same framework
versions. Cross-backend packing tests require both TensorFlow and PyTorch.

From the environment used for training, check the imported package and
available options.

```bash
python -c "print(__import__('deepmd').__file__)"
dp --version
dp --pt train-apumd --help
```

## Choose a model and train

Start with an input file that supplies learning rate, loss and training
data for the selected backend. The following fragment selects a version 1
device layout. Match the element order to the training data.

```json
{
  "apumd": {
    "version": 1,
    "max_nnei": 128,
    "fea_size": 32,
    "net_size": 128,
    "rcut": 6.0,
    "rcut_smth": 0.5,
    "type_map": ["Ge", "Te"]
  }
}
```

The target supports up to 31 element types. For version 1 the supported
`(max_nnei, fea_size, net_size)` presets are `(128, 32, 128)`,
`(256, 32, 128)`, `(128, 64, 256)`, `(256, 64, 256)` and
`(128, 64, 128)`. Select the preset supported by your device. The APUMD
settings determine the `se_atten` descriptor with `axis_neuron=4` and
`attn_layer=0`.

Choose one training command per working directory. Each command writes
under `apumd/`, so use separate directories to compare backends.

```bash
dp --tf train-apumd input.json
dp --pt train-apumd input.json
dp --pt-expt train-apumd input.json
```

Check the output configuration, weights, mapping table and device package
in `apumd/config.npy`, `apumd/weight.npy`, `apumd/map.npy` and
`apumd/model.pb`. Keep the training checkpoint separately.

### CNN and QNN stages

The TensorFlow workflow trains the continuous network (CNN) and packages
its parameters for the device in a single workflow. In PT and PT-Expt,
setting `apumd.mod` to `"qnn"` selects this one-step device export.
An encoded package alone does not demonstrate quantization-aware retraining.

For a separate quantized network (QNN) training pass in PT or PT-Expt,
use `apumd.mod` set to `"cnn"` and a positive `apumd.qnn_numb_steps`.
The default `--step all` runs both stages when configured. Use
`--step s1` to stop after the CNN export, then `--step s2` in the same
working directory to consume the first stage's files. A zero QNN step
count skips the second training pass. Keep a copy of the CNN package if
you need both versions of `model.pb`.

## Convert an existing TensorFlow CNN

For supported legacy APUMD frozen graphs the converter reads the training
metadata and constants directly. Start with the frozen TensorFlow graph.
The encoded APU device package cannot be used as the conversion input.

```bash
dp convert-backend frozen_model.pb model.pth
dp convert-backend model.pth model.pte
dp --pt-expt compress -i model.pte -o compressed.pt2
```

Check the uncompressed predictions before compiling the deployment archive.
Use identical cells, coordinates, element order and units. Compare energy
per atom, forces, virial and, where requested, atomic virials. Repeat the
comparison after compression. Set `DP_INTERFACE_PREC=low` before conversion
only when targeting a single-precision workflow.

Compression needs a valid minimum neighbor distance for descriptors that
use tabulation. If the frozen graph lacks it, compute it from representative
training data with the compression tool's `--training-script` option. Verify
the supported options with `dp --pt-expt compress --help`.

For canonical CUDA deployment, build the CUDA operators for the target GPU
and make the operator library available to the process loading the archive.
Models with padded neighbor contributions need the matching
`dpa1_canonical_energy_force_pad` operator. For LAMMPS, build the PT-Expt
C++ backend and the required Kokkos support. Use a compatible graph or
canonical `.pt2` archive for that integration. A compiled archive does not
necessarily include the state needed to resume training.

## Verify the installation

From the source root, run the tests for your installed backends.

```bash
python -m pytest -q -rs source/tests/pt/apumd/test_apumd_cli.py source/tests/pt/apumd/test_apumd_e2e_smoke.py
python -m pytest -q -rs source/tests/pt/test_apumd_mapt.py source/tests/pt/test_apumd_training.py
python -m pytest -q -rs source/tests/pt/apumd/test_apumd_dual_path_pack.py source/tests/pt/apumd/test_apumd_parity_114.py
python -m pytest -q -rs source/tests/pt/apumd/test_apumd_tf2pt.py source/tests/pt/apumd/test_apumd_pad_slots.py
```

These checks cover routing, a short PT training run, fixed-weight packing,
conversion and padding. Inspect the reasons for skipped tests. Package
parity validates the file format. APU execution, target-GPU accuracy,
LAMMPS throughput and multi-rank scaling each require a separate run on the
intended hardware. Validate compressed force errors on representative frames
before using the archive for molecular dynamics.

```{toctree}
:maxdepth: 1

concat-pt2
benchmark
```
