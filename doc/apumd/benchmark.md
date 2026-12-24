# Benchmark compressed DPA1 concat models on V100

On 1,000,704 Au–water atoms, packing the lookup table and reporting the
peak water force from the GPU increased single-GPU throughput by **9.0%**
for md05 and **8.3%** for md09. The measured times were **160.22** and
**169.63 ns/step/atom**. Both exceed the single-GPU target of 100 ns/step/atom.

These measurements cover frozen development builds of the FP32 inference
path. The reference already used compressed PT2, fused fitting and GPU
protection. The speedups measure the incremental changes to that path.
They do not compare against uncompressed inference or upstream DeePMD-kit.
Retest a new build on the target system before using the numbers for
capacity planning.

## Workload and timing

- Linux, NVIDIA Tesla V100-SXM2 with 16 GiB per GPU, SM 7.0. LAMMPS
  (4 Jul 2026) used Kokkos 5.1.99 in double precision. The model used
  FP32 lookup and fitting. Each MPI rank had one GPU.
- Both DPA1-L0 models used a 6 Å cutoff, a 64-channel `concat` descriptor,
  quintic interpolation and three 256-unit fitting layers. With types
  `O H Au`, md05 selects one of three neighbor-type tables
  (`type_one_side=true`). md09 selects one of nine ordered center–neighbor
  tables (`type_one_side=false`). Their weights also differ.
- The periodic cell contained 62,544 atoms. Replicating it 4 × 4 × 1 gave
  1,000,704 atoms. The timestep was 0.5 fs. Water used a 295 K NVT
  thermostat with 0.1 ps damping. Au atoms stayed fixed. The neighbor
  skin was 1.0 Å. Every five steps LAMMPS printed thermodynamic data and
  checked the water temperature and maximum force norm against 1,500 K
  and 150 eV/Å. Lost atoms triggered an error.
- Divide each LAMMPS `Loop time` in seconds by the number of steps and
  the **global** atom count, then multiply by 10⁹. All timings below use
  ns/step/atom unless stated otherwise. Lower is faster. The short runs
  used four windows of 20 steps, discarded the first and took the median
  of the last three. The 62,544-atom paired runs used a 100-step warm-up
  and four 125-step windows. Timings exclude startup and profiling.
- Peak memory is the highest sampled device usage in MiB, rounded to the
  nearest MiB. Sampling intervals were about 20 ms on one GPU and 50 ms
  on four GPUs. For four GPUs the peak is the maximum across ranks.
  Sampling may miss short spikes. GPU clocks were not locked.

See [Deploy a compressed DPA1 concat model](concat-pt2.md) for the model
requirements and LAMMPS setup. The [timing data](benchmark.csv) contain
132 independent runs or MPI process groups. Each row records the warm-up
and individual windows in ns/step/atom. `median_ns` excludes the warm-up.
The last window is blank for runs with three measured windows.

## Single-GPU comparison

For each size and model we ran the previous build (A) and the optimized
build (B) sequentially on the same GPU. We repeated ABBA twice for md05
on `dev` and BAAB twice for md09 on `apu`. Each value is the median of
four process medians. The range covers all four optimized runs.
Throughput gain is the ratio of reference to optimized time minus one.

| Model |     Atoms | Previous | Optimized | Optimized range | Gain | Peak MiB, previous → optimized |
| ----- | --------: | -------: | --------: | --------------: | ---: | -----------------------------: |
| md05  |    62,544 |   176.19 |    163.86 |   162.45–165.60 | 7.5% |                  1,335 → 1,361 |
| md09  |    62,544 |   186.66 |    173.79 |   171.39–175.38 | 7.4% |                  1,379 → 1,443 |
| md05  | 1,000,704 |   174.60 |    160.22 |   160.10–160.30 | 9.0% |                  4,209 → 4,231 |
| md09  | 1,000,704 |   183.78 |    169.63 |   168.66–171.78 | 8.3% |                  4,251 → 4,315 |

### Separate packing from force reporting

In a separate experiment we ran the four combinations in forward and
reverse order on the same GPU per model. These are two-run medians for
1,000,704 atoms. Compare columns within a row. The baseline differs
from the four-run comparison above.

| Model | Original, host | Packed, host | Original, device | Packed, device |
| ----- | -------------: | -----------: | ---------------: | -------------: |
| md05  |         173.23 |       164.18 |           171.25 |         159.20 |
| md09  |         179.19 |       169.14 |           174.65 |         163.39 |

The original/host column used the previous build. Packing interleaves
coefficients for GPU reads without changing the frozen model. Device
reporting reads `f_protect` from `apumd/guard/kk` in `thermo_style`.
Both reporting methods kept the same protection and output cadence.
Set `DP_DPA1_CONCAT_PACK=1` for eligible packed lookups or `0` for the
original layout. Set it on every rank before starting LAMMPS.

### Larger cells

Each entry reports one completed 80-step run. These are tested sizes.
We did not search for the out-of-memory boundary. Different atom counts
prevent a direct comparison of the two layouts in this table.

| Layout   | Replication |     Atoms | md05 time | md05 peak MiB | md09 time | md09 peak MiB |
| -------- | ----------- | --------: | --------: | ------------: | --------: | ------------: |
| Packed   | 8 × 8 × 1   | 4,002,816 |    163.52 |        11,865 |    164.60 |        12,119 |
| Original | 10 × 9 × 1  | 5,628,960 |    180.22 |        16,223 |    184.13 |        16,025 |

## Scaling from one to four GPUs

Four separate hosts ran Open MPI over TCP with GPU-aware MPI disabled.
Each configuration used one process group. The single-GPU references
were measured independently in the same series. All runs used device
force reporting and the standard reverse-force exchange.

For this slab, specifying `processors 1 4 1` before `read_data` reduced
the time relative to `processors 2 2 1` by 4.57% for packed md05 and
5.41% for packed md09. Both grids avoid splitting across the vacuum
along z. The table uses 1,000,704 atoms. The last four columns refer
to the 1 × 4 × 1 grid.

| Model | Layout   | One GPU | 2 × 2 × 1 | 1 × 4 × 1 | Speedup | Strong efficiency | Weak efficiency | Peak MiB/GPU |
| ----- | -------- | ------: | --------: | --------: | ------: | ----------------: | --------------: | -----------: |
| md05  | Packed   |  158.58 |     54.62 |     52.12 |   3.04× |             76.1% |           74.7% |        3,076 |
| md09  | Packed   |  165.29 |     55.96 |     52.93 |   3.12× |             78.1% |           77.2% |        3,202 |
| md05  | Original |  168.81 |     56.48 |     55.44 |   3.04× |             76.1% |           74.4% |        3,032 |
| md09  | Original |  179.58 |     59.00 |     56.39 |   3.18× |             79.6% |           77.8% |        3,074 |

Strong scaling compares wall time per step at fixed total size. Divide
the speedup by four for strong efficiency. Weak efficiency compares
the one-GPU step time at 250,176 atoms to the four-GPU step time at
1,000,704 atoms. When using the normalized CSV values, divide the
one-GPU time by **four times** the corresponding four-GPU time for
either efficiency, choosing the appropriate one-GPU size. The CSV
also includes 500,352 and 2,001,408 atoms. Recheck the grid for a new
box shape, interconnect or GPU count.

### Optional force exchange on the same peer

With a 2 × 2 × 1 grid, two faces can share a remote peer. In a separate
four-rank experiment on 1,000,704 atoms, we changed only
`DP_APUMD_PEER_FOLD`. The option defaults to off. Each value is the
mean of the two process medians in an off–on–on–off sequence.

| Model | Off, runs 1 and 4 | On, runs 2 and 3 | Off → on, ns/step/atom |
| ----- | ----------------: | ---------------: | ---------------------: |
| md05  |      55.51, 54.69 |     52.30, 54.04 |          55.10 → 53.17 |
| md09  |      53.68, 56.13 |     53.43, 55.67 |          54.90 → 54.55 |

The small change for md09 falls within run-to-run variability. In an
independent communication trace each rank used four fewer sends and
two additional send-receive calls with the same scalar count. The
fixed-frame comparison agreed with the option off, on or set on only
some ranks. Mixed settings fall back to the ordinary exchange.
Do not add these gains to the 1 × 4 × 1 results.

## Compare branches with identical inputs

The previous tables paired md05 with `dev` and md09 with `apu`.
A separate crossover ran both models on both branches on each of two
GPUs. Each cell is the mean of four independent process medians.
We rotated the run order and used branch-specific LAMMPS executables
and C++ backends with a common CUDA operator library.

| GPU | Model |  `dev` |  `apu` |
| --- | ----- | -----: | -----: |
| A   | md05  | 159.90 | 160.22 |
| A   | md09  | 166.07 | 165.91 |
| B   | md05  | 164.07 | 164.18 |
| B   | md09  | 167.48 | 166.80 |

The branch difference changed sign and stayed below 0.70 ns/step/atom.
These results give no consistent speed advantage to either branch.

## Numerical checks and limits

On the original cell, both branches reproduced the previous build's
energy, forces, virial, atomic energies and atomic virials for both
models. On the million-atom cell we compared one and four GPUs at fixed
coordinates with the packed path. For each model, all 3,002,112 force
components agreed after sorting by atom ID. The absolute total energy
difference and the largest difference in the six model-only virial
components were zero. Changing the four-rank grid also preserved those
quantities on the 500,352- and 1,000,704-atom frames.

Separate trials screened cubic interpolation and mixed-precision fitting.
The limits against FP32 were 10⁻⁶ meV/atom for energy, 2 × 10⁻⁵ eV/Å for
the largest force component difference and 10⁻⁵ eV for the largest total
virial component difference. Cubic interpolation exceeded the virial
limit. FP16 Tensor Core fitting also exceeded the force limit, including
with residual compensation. Larger FP32 fitting tiles passed the numerical
checks but increased whole-step time by 2.5% to 4.9%. The benchmark above
retains quintic interpolation and FP32 fitting.

These checks measure agreement between implementations. They do not
establish accuracy against electronic structure labels or stability
over long trajectories. The short scaling tests and single capacity
runs are specific to these models, geometry and hardware.

## Data provenance

The CSV series `R26-paired`, `R26-components` and `R26-capacity` cover
the before/after comparison, component tests and large cells. The
`R27-scaling` and `R28-crossover` series used later builds with the same
FP32 kernels and optional peer folding disabled. The `device` column
distinguishes GPUs only within the crossover. The input files are external
to this repository. Their SHA-256 digests identify the measured artifacts.

| Input        | SHA-256                                                            |
| ------------ | ------------------------------------------------------------------ |
| md05 PT2     | `5ddbfc67551d3aa6924fef8dec8d86b75b28e4bc02d3879e101dbee499e6e437` |
| md09 PT2     | `f84d8161d6edb8abe8f58d7336ffda0bef6ed58c4b0935d2b537d8e81ecbd4e5` |
| Initial cell | `145c1fa7059e4b210d714a6c57882ce894ecfd2af62394c8b41beee4483de827` |
