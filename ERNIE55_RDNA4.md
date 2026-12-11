# RadianceErnie55 — RDNA4 (`gfx1201`) Optimizations & Multi-Kernel Fusion

Optimized Radiance 2.9.0 fork for **ERNIE-5.5-Flash (`ernie55`, IQ8R trunk + IQR/MXFP4 routed experts + bundled DSpark block-7 drafter)** on **AMD RDNA4 (`gfx1201`, e.g. 2× AMD Radeon AI PRO R9700 32 GiB)**.

Synthesized, proven bit-exact (`-ffp-contract=off` + intermediate BF16 RNE boundaries, `0` bit-diffs), and hardware-verified via [`radmath`](https://github.com/Code000-211/radiance-rdna4-isa-suite).

## Summary of Kernel & Graph Optimizations

### 1. Multi-Kernel Chain Fusions (`libr4d/r4d_hca_mf.hip`, `arch/ernie55/`)
Eliminates **212 kernel launches** and **45.5 MiB VRAM intermediate traffic** per 8-row verify step across the 37 trunk HCA layers, 6 trunk DSA layers, and 3 DSpark drafter HCA stages (with stage-wise LDS reuse and `blocks <= 64` PCIe-DMA contention guard under `expert_tiered`):

| Multi-Stage Fused Op | Fused Chain | Unfused (`M=8`) | Fused (`R9700`) | Speedup | Bit-Diffs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `hca_q_norm_rope` | `RMSNorm_P(512) -> Shared_YaRN_RoPE` | `25.13 µs` | **`5.47 µs`** | **`4.59×` (`+78.2%`)** | `0` |
| `hca_kv_norm_rope_store` | `RMSNorm(512) -> YaRN_RoPE -> Paged_KV_Store_BF16` (3-Op) | `11.90 µs` | **`4.43 µs`** | **`2.69×` (`+62.8%`)** | `0` |
| `vha_finish_had_quant_i8g` | `VHA_Postmix_Finish -> FWHT128_HadQuant_I8G(256)` | `11.53 µs` | **`5.98 µs`** | **`1.93×` (`+48.2%`)** | `0` |
| `vha_finish_gate_had_quant_i8g` | `VHA_Postmix_Finish -> Sigmoid_Gate -> FWHT128_I8G(256)` (3-Op) | `10.35 µs` | **`5.62 µs`** | **`1.84×` (`+45.8%`)** | `0` |
| `hca_irope_vha_partial` | `Inverse_YaRN_RoPE -> VHA_Postmix_Partial` | `10.07 µs` | **`6.83 µs`** | **`1.47×` (`+32.1%`)** | `0` |

All 5 multi-fused ops are capability-probed via `rad_op_declared` + `rad_op_resolved` and fall back automatically to the unfused op sequences on CPU/reference backends.

### 2. Full-Tape AQL Chaining (`r4dchain`) & LDS Conflict Elimination
* **`libr4d/r4d_hca.hip`:**
  * Added `r4dchain` device-barrier chaining to `attend_hca` and `merge_hca` (`hca_attn_bf16`), removing 37+ AQL barrier chain breaks per step.
  * Padded `sm_mix[64 * 65]` in `vha_postmix_f32` (`1.374×` verified on R9700) and added templated bank-conflict-free `kStride = 17` kernels for `vha_postmix_partial_f32` / `vha_postmix_finish_f32` (`TP=2` / `TP=4`).
* **`libr4d/r4d_ernie_dsa.hip`:**
  * Added `r4dchain` chaining across `dsa_index_store_fp8`, `dsa_token_score_fp8`, `dsa_token_select_i32`, and `attend_mla_sparse` / `merge_mla_sparse` (`mla_attn_sparse_{bf16,i8}`).
* **`libgeneric/gen_mhc.hip`:**
  * Enabled `R = 2` LDS partial reduction fast-path for `4 <= rows < 32` (`M = 7, 8` speculative draft/verify steps).

## Build (`gfx1201`)

```bash
cmake -B build_gfx1201 -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++ \
  -DCMAKE_CXX_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++
ninja -C build_gfx1201
```

## Recommended 2× R9700 (`c=1`, `200k` Context) Config

See [`configs/ernie55_2x_r9700_c1_200k.yaml`](configs/ernie55_2x_r9700_c1_200k.yaml) (`139.2 tok/s` peak decode, `533.4 tok/s` median 3.3k prefill on 2× R9700 32 GiB with `expert_tiered` + `copyless-residents` + `kv-cache-dtype: i8`).
