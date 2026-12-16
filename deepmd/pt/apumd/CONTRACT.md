# APUMD PT Operator Contract

This document freezes the PT-side operator contracts before integration.

## DType policy

- Reference path: `float64` (golden consistency path).
- `float32` is accepted for runtime, but all golden tests use `float64`.

## Shape contracts

- `flt_apumd(x) -> y`
  - Input: 2D or 3D tensor
  - Output: same shape
- `quantize_apumd(x, isround, nbit1, nbit2, nbit3) -> y`
  - Input: 1D/2D/3D tensor
  - Output: same shape; if `nbit1 < 0`, passthrough
- `map_flt_apumd(x, table, table_grad, table_info) -> y`
  - Input: `x [N, D]`, `table [T, 4*M]`, `table_info [5*S]`
  - Output: `[N, D, M]`
  - Backward: uses `table_grad` lookup for `dydx`
- `mul_flt_apumd(x, w) -> y`
  - Input: same-rank tensors; supports last-dim broadcast (`[...,1]` with `[...,M]`)
  - Output: broadcasted shape
- `dotmul_flt_apumd(x, w) -> y`
  - Input: `[..., M]` and `[..., M]`
  - Output: `[..., 1]`
- `copy_flt_apumd(x) -> (y1, y2)`
  - Output: two clones
  - Backward: `add_flt_apumd(g1, g2)`
- `add_flt_apumd(x, w) -> y`
  - Input/output: same shape
- `matmul_flt_apumd(x, w, normx, normw) -> y`
  - Input: 2D `[N,M]x[M,K]` or 3D `[H,N,M]x[H,M,K]`
  - Output: `[N,K]` or `[H,N,K]`
  - Backward: dispatch by high 4 bits of norm attrs
- `matmul_flt2fix_apumd(x, w, nbit) -> y`
  - Input/output: same rank rule as `matmul_flt_apumd`
- `matmul_fitnet_apumd(x, w, nbitx, nbitw, normw) -> y`
  - Input: 2D only (`[N,M]x[M,K]`)
  - Output: `[N,K]`
- `tanh4_flt_apumd(x) -> y`
  - Input/output: same shape
  - Forward follows C++ quantized path (`xhi/xlo/xxhi` + output quantization)

