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

### 2. RDNA4 WMMA Prefill Fastpaths (`M >= 64`) for `TP=2` (`heads=32`) & `TP=4` (`heads=16`)
Upstream `vha_postmix_wmma` was attached only to unsharded `vha_postmix` (`TP=1`), leaving head-sharded `TP=2` (`heads=32`) and `TP=4` (`heads=16`) prefill on scalar/VALU reductions. `radmath` synthesizes and Z3-proves exact **Ozaki-BF16×3 (`FP32 -> 3×BF16`)** and **`v_wmma_f32_16x16x16_bf16`** fastpaths across both standalone and multi-fused VHA split kernels (`max_ulp = 1`, `0` VGPR spills, `M < 64` decode untouched at `0` bit-diffs):

| Prefill Kernel (`M = 1024`, R9700 ABBA) | `TP=2` (`H=32`) Base → WMMA | `TP=2` Speedup | `TP=4` (`H=16`) Base → WMMA | `TP=4` Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `hca_irope_vha_partial` (2-Op Fused) | `219.9 µs` → **`60.8 µs`** | **`3.62×`** | `118.4 µs` → **`39.4 µs`** | **`3.01×`** |
| `vha_postmix_partial` (Standalone) | `187.1 µs` → **`55.8 µs`** | **`3.35×`** | `103.1 µs` → **`38.6 µs`** | **`2.67×`** |
| `vha_finish_had_quant_i8g` (2-Op Ozaki3) | `283.0 µs` → **`150.0 µs`** | **`1.89×`** | `173.3 µs` → **`62.3 µs`** | **`2.78×`** |
| `vha_finish_gate_had_quant_i8g` (3-Op DSA) | `173.8 µs` → **`81.4 µs`** | **`2.14×`** | `98.9 µs` → **`45.8 µs`** | **`2.16×`** |
| `vha_postmix_finish` (Standalone Ozaki3) | `219.6 µs` → **`189.9 µs`** | **`1.16×`** | `107.5 µs` → **`47.1 µs`** | **`2.28×`** |

### 3. Full-Tape AQL Chaining (`r4dchain`) & LDS Conflict Elimination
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

## End-to-End Live Benchmark on 2× R9700 (`c=1`, `max-model-len: 200000`)

Measured on **2× AMD Radeon AI PRO R9700 (64 GiB VRAM total)** serving `ernie55-u21.rad` (`121.42 GiB`, `expert_tiered` + `copyless-residents` + `kv-cache-dtype: i8` + bundled DSpark block-7 drafter):

| Workload (`c=1, 200k` Context) | Stock 2.9.0 | Decode Multi-Fuse (`1k`) | **WMMA Prefill + `4k` Chunk** | Total Gain vs Stock |
| :--- | :---: | :---: | :---: | :---: |
| **Prefill `3.3k` (`3,302` tok) Median** | `522.9 tok/s` (`6.31 s`) | `533.4 tok/s` (`6.19 s`) | **`1,359.9 tok/s` (`2.43 s`, `1,428.2` peak)** | **`2.60×` (`+160.1%`)** |
| **Prefill `6.6k` (`6,578` tok) Median** | `507.0 tok/s` (`12.98 s`) | `508.5 tok/s` (`12.94 s`) | **`1,370.3 tok/s` (`4.80 s`, `1,390.2` peak)** | **`2.70×` (`+170.3%`)** |
| **Decode (`temp=0`) Peak / Mean** | `138.5` / `99.8 tok/s` | `139.2` / `94.4 tok/s` | **`147.2` / `101.0 tok/s`** (`0` bit-diff SHA) | **`+6.3%` peak** |
| **Decode (`temp=1.0, p=0.95, k=20`) Peak / Mean** | `125.2` / `81.8 tok/s` | `123.4` / `97.3 tok/s` | **`130.8` / `92.7 tok/s`** | **`+13.3%` mean** |

## Recommended Configs (`TP=2` & `TP=4`, `c=1`, `200k` Context)

* **`2× R9700` (`TP=2`, `64 GiB` VRAM):** [`configs/ernie55_2x_r9700_c1_200k.yaml`](configs/ernie55_2x_r9700_c1_200k.yaml) — pairs `max-num-batched-tokens: 4096` with `checkpoint-interval: 4096` (unlocking true `4096`-token prefill chunks while Radiance's multilevel arena lends `4.01 GiB` back to the resident expert slab during decode).
* **`4× R9700` (`TP=4`, `128 GiB` VRAM):** [`configs/ernie55_4x_r9700_tp4_200k.yaml`](configs/ernie55_4x_r9700_tp4_200k.yaml) — pairs the `TP=4` (`heads=16`) WMMA prefill kernels with `max-num-batched-tokens: 8192`, `checkpoint-interval: 8192`, and `tp-wire: ti8` (`~96 GiB` of the `121.4 GiB` model resident directly in VRAM).
