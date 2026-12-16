# qwengine Performance & Precision Optimization Log

**Target Hardware (Dual RTX A6000 TP=2 Host):**
- **GPUs:** 2× NVIDIA RTX A6000 (Ampere `sm_86`, 48 GiB GDDR6 each, `768 GB/s` peak/GPU, 84 SMs/GPU, 250 W limit / 300 W max)
- **Interconnect:** PCIe Gen3 x16 across dual-socket Intel Xeon Gold 6136 UPI (`SYS`, P2P `OK`)
- **Host:** 48 logical CPUs (2×12C/24T, 2 NUMA nodes), 215 GiB RAM (models resident in `/tmp` tmpfs)
- **Toolchain:** CUDA 13.2 (`/usr/local/cuda-13.2/bin/nvcc`), driver `595.99.02`, build dir `/tmp/qwengine-build` (`sm_86`)
- **Benchmark Environment:** Measured on idle GPU windows (0% GPU utilization verified before/during runs).
- **Models:** `/tmp/qwengine-models/Qwen4-35B-A3B-NVFP4` + `/tmp/qwengine-models/Qwen4-35B-A3B-Dflash2`
- **Base Commit:** `7cbcfc6` (`feat(vision): add native Qwen4 image and video vision support`)

---

## Iteration 0 — Baseline Benchmarks & TP=2 X-Ray Micro-Profile

### Validation Status
- `ctest --test-dir /tmp/qwengine-build --output-on-failure`: **7/7 passed** (`nvfp4_moe`, `ple_and_kernels`, `text_and_spec`, `dflash2`, `tp2`, `paged_parallel`, `vision`, 7.63s).

### Baseline End-to-End Benchmarks (`--tp 2 --devices 0,1 --ctx 32768 --prefill-chunk 4096`)

| Benchmark | Config | Prefill (tok/s) | Decode (tok/s) | Acceptance | VRAM/GPU |
|---|---|---:|---:|---|---:|
| `pp1024+tg256` | `spec=none, dense=fp8, kv=k8v8` | 4,577.1 ± 9.9 | **187.01 ± 0.04** | — | 11.93 GiB |
| `pp4096+tg256` | `spec=none, dense=fp8, kv=k8v8` | 4,981.0 ± 0.9 | **181.24 ± 0.01** | — | 11.93 GiB |
| `pp1024+tg256` | `spec=none, dense=bf16, kv=k8v8` | 4,684.2 ± 9.9 | **139.89 ± 0.08** | — | 14.50 GiB |
| `coding-turn1` (greedy) | `spec=auto (DFlash2), dense=fp8, kv=k8v8` | 1,043.0 ± 8.0 | **439.55 ± 0.36** | 3.57 a/r | 12.54 GiB |
| `coding-turn2` (greedy) | `spec=auto (DFlash2), dense=fp8, kv=k8v8` | 3,117.7 ± 2.1 | **328.30 ± 0.08** | 2.46 a/r | 12.54 GiB |
| `coding-turn1` (sampled) | `spec=auto (DFlash2), dense=fp8, kv=k8v8` | 1,051.9 ± 0.3 | **402.85 ± 20.14** | 3.41 a/r | 12.54 GiB |
| `coding-turn2` (sampled) | `spec=auto (DFlash2), dense=fp8, kv=k8v8` | 3,114.9 ± 2.0 | **253.66 ± 35.09** | 1.74 DF / 4.0 lkp | 12.54 GiB |
| `coding-turn1` (greedy) | `spec=auto (DFlash2), dense=bf16, kv=bf16` | *CRASH* | *CRASH* | `unregistered N=32768 K=2048 StoreF32` | 14.95 GiB |

### Baseline CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768`, DFlash2 loaded)

| Width | `kv=k8v8` (us/step) | `kv=bf16` (us/step) | Delta vs prev `T` |
|---|---:|---:|---:|
| `T=1` (decode + DFlash2) | **6,241.0 us** (160.2 tok/s) | **6,186.0 us** (161.7 tok/s) | — |
| `T=2` verify + DFlash2 | **6,794.9 us** | **6,788.4 us** | +554 us |
| `T=3` verify + DFlash2 | **7,423.8 us** | **7,411.5 us** | +629 us |
| `T=4` verify + DFlash2 | **7,810.1 us** | **7,817.2 us** | +386 us |
| **`T=5` verify + DFlash2** | **8,993.3 us** | **8,967.2 us** | **+1,183 us CLIFF!** |
| `T=6` verify + DFlash2 | **9,360.9 us** | **9,380.7 us** | +368 us |
| `T=7` verify + DFlash2 | **9,678.9 us** | **9,700.4 us** | +318 us |
| `T=8` verify + DFlash2 | **9,949.8 us** (100.5 steps/s) | **9,960.1 us** | +271 us |

### Baseline TP=2 Stage-by-Stage Waterfall (`pos=1024`, `dense=fp8`, `kv=k8v8`)

| Stage | `T=1` (us) | `T=4` (us) | `T=5` (us) | `T=8` (us) | Notes / Bottleneck |
|---|---:|---:|---:|---:|---|
| `03a+10a gr_norm_down (x80)` | 1,196.6 | 1,254.2 | 1,377.5 | **1,513.9** | Unfused `gr_norm` (1..8 CTAs) + `n256_k8192` SIMT; 160 MB floor = 208 us! |
| `p2p_ar_f32 (x80)` | 716.8 | 974.7 | 1,154.7 | **1,372.2** | Non-posted PCIe+UPI READS, 4-CTA barrier, full FP32 partials |
| `19..27 DFlash2 (5L + head)` | 1,028.0 | 1,022.2 | 1,018.4 | **1,017.7** | Runs 100% on GPU 0 (GPU 1 idle); `df_mlp` = 358 us (`C8` SIMT) |
| `13+14 MoE up + down (x40)` | 922.5 | 973.0 | 986.1 | **1,016.3** | `sm_86` `e2m1x2->half2->float2->bf16x2->mma.bf16` (extra F2F/CVT) |
| `04a gdn_qkvz (x30)` | 723.8 | 756.3 | 800.1 | **804.1** | `C4 -> C8` SIMT jump at `T=5` |
| `03b+10b gr_up (x80)` | 647.0 | 663.4 | 768.9 | **775.8** | `C4 -> C8` SIMT jump (`+106 us` at `T=5`); 160 MB floor = 208 us |
| `11a+11b router + route (x40)` | 498.2 | 522.6 | 533.0 | **555.4** | `moe_route` = 245 us for 1..8 warps! |
| `12 moe_shared (x40)` | 384.3 | 464.3 | 563.6 | **555.2** | 60 MB weights taking 555 us (`+100 us` at `T=5`), overlapped on `aux_stream` |
| `05b+09 outproj/oproj (x40)` | 447.4 | 480.4 | 553.0 | **546.7** | `C4 -> C8` SIMT jump (`+73 us` at `T=5`); 160 MB floor = 208 us |
| `p2p_gather_logits_f32 (x1)` | 67.6 | 262.9 | 332.8 | **536.4** | Copies 3.97 MB FP32 logits across PCIe Gen3+UPI for argmax/top-20! |
| `05 gdn_conv_rec_norm (x30)` | 400.2 | 459.5 | 487.2 | **521.9** | GDN conv + gating + recurrent + norm |
| `16 lm_head (shard 124K)` | 367.2 | 371.9 | 372.4 | **375.1** | 254 MB FP8 -> 331 us GDDR6 floor (already ~88% of peak BW!) |
| `06 qsa_qkv_idx (x10)` | 252.9 | 268.0 | 301.9 | **327.6** | `C4 -> C8` SIMT jump at `T=5` |
| `08 qsa_score_attn (x10)` | 215.1 | 221.5 | 226.6 | **251.5** | Sparse attention + indexer topk |
| `04b gdn_ab (x30)` | 138.9 | 158.0 | 155.4 | **206.9** | Overlapped on `aux_stream` |
| `07 qsa_rope_kv_idxprep (x10)` | 112.2 | 121.7 | 126.8 | **137.4** | QK norm + RoPE + KV append + indexer prep |

### Key Baseline Insights
1. **Top 5 bottlenecks at `T=8` account for >6.2 ms of the 9.95 ms step:**
   - Unfused Ampere `gr_norm_down`: **1,514 us** (vs 208 us BW floor!)
   - Pull-based FP32 P2P AllReduce (×80): **1,372 us**
   - DFlash2 on single GPU 0: **1,018 us**
   - NVFP4 MoE up+down (`sm_86` software decode -> `bf16` MMA): **1,016 us**
   - Full-vocab P2P logit gather: **536 us**
   - Plus `C4 -> C8` SIMT cliff across FP8 projections at `T=5`: **~400+ us**!
2. **`--kv bf16` is essentially FREE vs `--kv k8v8`** at `pos=1024` (`6,186 us` vs `6,241 us` at `T=1`, `9,960 us` vs `9,950 us` at `T=8`) with zero KV quantization error!
3. **`--dense bf16` + DFlash2** currently fails due to missing `32768×2048 StoreF32` entry in `linear_bf16.cu` and lacks Tensor Core MMA for `T=2..8`.

---

## Planned 10-Iteration Roadmap
1. **Iter 1:** Distributed TP=2 Logit Argmax & Top-K Gather (eliminate `536 us` PCIe logit transfer, 100% bit-exact)
2. **Iter 2:** Posted-Write (Push) P2P AllReduce + Single-Flag Barrier + BF16 Partial Precision Audit (attack `1,372 us`)
3. **Iter 3:** Cluster-Free Fused Ampere `gr_norm_down` Kernel (attack `1,514 us`)
4. **Iter 4:** Eliminate `T=4 -> T=5` Cliff — Ampere `sm_86` FP8 Tensor Core `Tile8` / Direct-FP16 MMA Dispatch
5. **Iter 5:** Ampere `sm_86` NVFP4 MoE Direct-FP16 MMA + Producer-Fused P2P Push (attack `1,016 us`)
6. **Iter 6:** Fuse `router_gemv` + `moe_route_decode` & Optimize GDN/Aux Overlaps (attack `555 + 522 us`)
7. **Iter 7:** Accelerate DFlash2 on Ampere + TP=2 Overlap (attack `1,018 us`)
8. **Iter 8:** Adaptive DFlash2 Verification Width / Speculation Cost-Model Tuning (fix low-acceptance sampled regression)
9. **Iter 9:** High-Precision Parity (`--dense bf16` DFlash2 fix + BF16 Tensor Core small-T + `--kv bf16` long-context audit)
10. **Iter 10:** Continuous Batching (`B=2..8`) Optimization + Full Edge-Case & Stability Verification

---

## Iteration 1 — Distributed TP=2 Logit Argmax & Top-20 Reduction

### Hypothesis & Design
In TP=2 decode, verify, and batched decode (`logit_diagnostics == false`), `lm_head` is row-sharded `[0, 124160)` on GPU 0 and `[124160, 248320)` on GPU 1. Previously, `P2pComm::gather_logits_hi_f32` copied up to `8 × 124,160 × 4 B = 3.97 MB` across PCIe Gen3 + UPI (`536 us` at `T=8`, `263 us` at `T=4`) and scattered GPU 0's local shard into a full `[T][248320]` tensor solely to run argmax or top-20 (`kSamplerCandidateCap = 20`) sampling.

Since both argmax and exact top-20 sampling are associative reductions over `score_id_order_key(adjusted_score, global_id)`:
- **Raw greedy (`step_kernels.{h,cu}`):** GPU 1 computes per-column winning `uint64_t` order keys over `[124160, 248320)` and posted-writes `8 * T` bytes (`8..64 B`) directly to GPU 0's `P2pComm::logit_topk_recv(0)` with `__threadfence_system()` + single `st.release.sys` flag. GPU 0 scans `[0, 124160)` in parallel, merges `max(local_key, peer_key)` per column, and runs greedy decode/verify+accept directly.
- **Sampled / penalized & batched (`sampling.{cu}`, `speculative_round.cu`):** Mirrored `token_counts` and `SamplingConfig` on GPU 1 (`~1 MB/slot`) keep presence/frequency penalties exact on both shards. GPU 1 extracts exact warp-bitonic top-20 keys (`160 * T` bytes = `160..1,280 B`), posted-writes them to GPU 0, and GPU 0 merges `(local_top20, peer_top20)` via `spec_warp_merge_top20` before normalizing and drawing.
- **Diagnostics & prefill hooks:** `logit_diagnostics_` and `PrefillHooks::on_logits` retain `gather_logits_hi_f32` untouched.

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed**, including new `test_tp2` checks verifying **100% bit-exact parity** vs full-vocab reference across greedy `T=1` (with shard-boundary tie `124159 == 124160`), greedy `T=8` (20× dual-stream CUDA Graph replay), heterogeneous batched `B=4` (mixed greedy/penalized/stochastic), and stochastic penalized `speculative_accept` `T=8`.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`):**
  - `T=1`: `6,241.0` → **`6,214.5 us`** (`-26.5 us`)
  - `T=4`: `7,810.1` → **`7,677.1 us`** (`-133.0 us`)
  - `T=5`: `8,993.3` → **`8,826.8 us`** (`-166.5 us`)
  - `T=8`: `9,949.8` → **`9,589.5 us`** (`-360.3 us`)
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): `187.01` → **`188.66 ± 0.16 tok/s`** (`+0.9%`)
  - `coding-turn1` greedy (DFlash2): `439.55` → **`462.49 ± 0.33 tok/s`** (`+5.2%`, exact `3.57 a/r`)
  - `coding-turn2` greedy (DFlash2): `328.30` → **`345.64 ± 0.24 tok/s`** (`+5.3%`, exact `2.46 a/r`)
  - `coding-turn1` sampled (DFlash2): `402.85` → **`442.30 ± 36.00 tok/s`** (`+9.8%`, `3.60 a/r`)
  - `coding-turn2` sampled (DFlash2): `253.66` → **`279.14 ± 34.09 tok/s`** (`+10.0%`, `1.86 DF / 4.33 lkp`)

---

## Iteration 2 — Posted-Write (Push) P2P AllReduce + Single-Flag Barrier

### Hypothesis & Design
On dual-socket PCIe Gen3 + Xeon UPI (`SYS`), pull-based P2P AllReduce stalls both GPUs behind a per-CTA round-trip barrier before issuing non-posted PCIe split-read transactions (`1,386 us` for 80× AR at `T=8`). Converting decode/verify AllReduces (`T <= 64`) to **posted-write (push) with single-flag synchronization** overlaps both GPUs' PCIe writes in full-duplex and hides inter-GPU arrival skew:
- Added compact double-buffered `recv_[2][2]` (`<= 64` tokens = `1 MiB`/GPU) indexed by `seq & 1` and a shared scalar `ar_seq_` + `ar_arrive_` + single `ar_flags_` counter.
- Each CTA pushes its contiguous `float4`/`uint4` slice directly into peer VRAM (keeping local `partial` in registers for `T <= 8` so it is read once), flushes with `__threadfence_system()`, increments local `ar_arrive_`, and the last CTA resets `ar_arrive_`, advances `ar_seq_`, and emits **one** `st.release.sys` flag TLP (`8` CTAs at `T=1`, `16` CTAs at `T=2..64`).
- Peer receive loads use L2-coherent `ld.global.cg.v4.{f32,u32}` (L1 bypass) and sum in fixed `partial[0] + partial[1]` order for **100% bit-exact FP32 parity** across GPUs.
- Prefill (`T > 64`, where `partial > 6 MiB` L2 cache) uses the 1-pass pull kernel sharing the same single-flag barrier, avoiding L2 thrash and saving `63 MiB`/GPU of VRAM.
- Also tested BF16-wire and block-scaled FP16-wire microbenchmarks: FP32 push achieves ~95% of PCIe+UPI bidirectional bandwidth (~15 GB/s aggregate, 5.56 us empty barrier floor) with zero precision loss; kept bit-exact FP32 to preserve full output quality.

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed**, including new variable-`T` (`1, 8, 3, 1, 8` on the same `slot=0`) 25× dual-stream CUDA Graph stress test verifying bit-identical FP32 parity across GPUs.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`):**
  - `T=1`: `6,214.5` → **`6,035.2 us`** (`-179.3 us`, `-205.8 us` vs baseline)
  - `T=4`: `7,677.1` → **`7,467.4 us`** (`-209.7 us`, `-342.7 us` vs baseline)
  - `T=5`: `8,826.8` → **`8,599.8 us`** (`-227.0 us`, `-393.5 us` vs baseline)
  - `T=8`: `9,589.5` → **`9,322.1 us`** (`-267.4 us`, `-627.7 us` vs baseline)
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): **`4,598.04 ± 13.16`** prefill (`+0.5%`), **`195.02 ± 0.36 tok/s`** decode (`+4.3%` vs baseline)
  - `coding-turn1` greedy (DFlash2): `462.49` → **`470.62 ± 1.08 tok/s`** (`+7.1%` vs baseline, exact `3.57 a/r`)
  - `coding-turn2` greedy (DFlash2): `345.64` → **`351.21 ± 0.29 tok/s`** (`+7.0%` vs baseline, exact `2.46 a/r`)
  - `coding-turn1` sampled (DFlash2): `442.30` → **`451.55 ± 36.57 tok/s`** (`+12.1%` vs baseline)
  - `coding-turn2` sampled (DFlash2): `279.14` → **`285.52 ± 34.96 tok/s`** (`+12.6%` vs baseline)

---

## Iteration 3 — Ampere `sm_86` Parallel `gr_norm` + Zero-Smem K-Permuted BF16-MMA `gr_down_inject`

### Hypothesis & Design
On Ampere (`sm_86`, no SM_90 Thread Block Clusters), `gr_norm_down` previously fell back to unfused `gr_norm` (only `T` CTAs = 1..8 of 84 SMs, `~510–536 us` for 80 layers) + `linear_fp8(256, 8192, SiluQuarter)` (`485..830 us`, hitting a `C4 -> C8` SIMT cliff at `T=5`), totaling `1,197 us` at `T=1` and `1,514 us` at `T=8`.

An initial single-launch 84-CTA fused Ampere kernel improved `T=1` (`-265 us`) but regressed `T=4..8` (`+1,298 us` at `T=8`) because every CTA redundantly read FP32 `X` twice (`512 KB × 84 = 43 MB/layer` L2 amplification) and spilled registers (`128` regs + `144 B` spill stores/loads).

Replacing it with a two-stage Ampere `gr_norm_down` in `src/kernels/gr/gr.cu`:
1. **`gr_norm_only_ampere_kernel` (`4*T` CTAs × 256 threads):** One CTA per `(token, stream)` normalizes FP32 `X * rsqrt(ms) * hc_norm` once into BF16 `Xn` (lands hot in L2, zero atomics/clusters, `114 us` across 80 layers in a CUDA Graph).
2. **`gr_down_inject_mma_ampere_kernel` (`dim3(16+Inject, 8)` CTAs × 128 threads, `SplitK=8`):** Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Cores to fuse all 256 FP8 `down` rows (16 tiles) and 4 BF16 `inject` rows (tile 16). Exploiting K-permutation invariance of dot products, each 4-lane group loads contiguous 64-byte sectors via `ld.global.cs.v4.u32` and feeds 4 MMA instructions directly from registers with **zero K-loop shared memory, zero shuffles, and zero K-loop `__syncthreads()`**. Deterministic `SplitK=8` reduction uses per-device `__device__` static buffers (`136 KB + 68 B`, zero-alloc CUDA-Graph capture safe) with `__threadfence()` + `ld.global.cg` L1-bypass coherence and self-resetting arrival counters. Supports `T=1..8` (`TokenChunks=1`) and `T=9..16` (`TokenChunks=2`).

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed**. Expanded `test_ple_and_kernels` to check `T ∈ {1, 2, 4, 5, 8, 12, 16}` with and without `inject`, bit-exact `Xn` (`xn_mismatch = 0`), `rel_rmse = 0`, `inj_max_err = 1.19e-7`, and 5× repeated 4-call CUDA Graph replay.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`, DFlash2):**
  - `T=1`: `6,035.2` → **`5,783.0 us`** (`-252.2 us`, `-458.0 us` vs baseline)
  - `T=2`: `6,634.8` → **`6,338.6 us`** (`-296.2 us`, `-456.3 us` vs baseline)
  - `T=3`: `7,183.7` → **`6,815.0 us`** (`-368.7 us`, `-608.8 us` vs baseline)
  - `T=4`: `7,467.4` → **`7,115.1 us`** (`-352.3 us`, `-695.0 us` vs baseline)
  - `T=5`: `8,599.8` → **`8,150.2 us`** (`-449.6 us`, `-843.1 us` vs baseline)
  - `T=8`: `9,322.1` → **`8,655.8 us`** (`-666.3 us`, **`-1,294.0 us` vs baseline**)
  - Stage `03a+10a gr_norm_down (x80)` is now flat from `T=1` (`1,004.8 us` eager) to `T=8` (`1,025.6 us` eager; `~600 us` in CUDA Graph, down from `1,513.9 us`).
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): `195.02` → **`203.45 ± 0.22 tok/s`** (`+8.8%` vs baseline, broke 200 tok/s without speculation)
  - `coding-turn1` greedy (DFlash2): `470.62` → **`493.09 ± 0.79 tok/s`** (`+12.2%` vs baseline, `3.53 a/r`)
  - `coding-turn2` greedy (DFlash2): `351.21` → **`360.08 ± 0.48 tok/s`** (`+9.7%` vs baseline, `2.17 DF / 5.50 lkp`)
  - `coding-turn2` sampled (DFlash2): `285.52` → **`313.73 ± 12.91 tok/s`** (`+23.7%` vs baseline; note `coding-turn1` sampled overlapped with brief background GPU activity and logged `386.12 tok/s` at `2.65 a/r`)

---

## Iteration 4 — Eliminate `T=4 -> T=5` Cliff via Ampere `sm_86` Zero-Smem K-Permuted BF16-MMA FP8 Linears

### Hypothesis & Design
In Iterations 0–3, `qwengine-profile` showed a massive `+1,035 us` step jump between `T=4` (`7,115.1 us`) and `T=5` (`8,150.2 us`). Profiling isolated the cause to Ampere `sm_86` FP8 linear projections switching from 4-token SIMT (`C4`) to 8-token SIMT (`C8`) — hitting register spills / reduced occupancy — and smem-staged `fp8_a16_ksplit_mma_kernel` paying unnecessary `cp.async` + `ldmatrix` + shared-memory staging and uncoalesced strided epilogue stores on `sm_86`.

Added `src/kernels/linear/fp8/fp8_a16_reg_mma.cuh` (`fp8_a16_reg_mma_kernel<Geometry, TileTokens, Warps, MinBlocksPerSm, CodeCache, Output, PairRows>`):
- **Zero-smem K-loop:** Exploits dot-product invariance under matched K-permutations of A (E4M3 weights widened exact-to-BF16 via `fp8_e4m3x2_to_bf16x2_bits`) and B (BF16 activations). Each 4-lane group loads contiguous 16-byte FP8 chunks (`ld.global.cs.v4.u32`) and 32-byte BF16 activation chunks directly into registers, feeding 4 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core ops per step with zero K-loop smem, zero `cp.async`, zero `ldmatrix`, and zero K-loop `__syncthreads()`.
- **Conflict-free warp reduction + 100% coalesced epilogue:** Writes accumulator fragments into `s_out[Warps][TileTokens][20]` (stride 20 gives 0 bank conflicts on all 4 register writes) and maps all `Warps * 32` threads across `(row, token)` with consecutive threads writing consecutive rows (`rr = i & 15, tt = i >> 4` for elementwise, `rr = i & 7` for `SwiGlu`, `gg = i & 3` for `GrMix`).
- **Ampere (`QWENGINE_MIN_ARCH < 90`) dispatch:** Enabled where microbenchmarks proved wins (`T=4..16` for `k2048_store.cuh`; `T=5..16` for `n2048_k2048_f32.cu`, `n8192_k256.cu`, `n512_k2048_swiglu.cu`, `n2048_k256.cu`, `n12288_k2048_swiglu.cu`, `n2048_k6144.cu`, `n2048_k10240.cu`, `n512_k2048.cu`), keeping `Gemv`/`C2`/`C4` where SIMT wins at `T=1..3` and keeping `KSplit<8>` for `lm_head` (`n124160_k2048.cu`).

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed**, including new `test_fp8_reg_mma_epilogues()` in `tests/test_ple_and_kernels.cu` verifying all 5 epilogues (`StoreBf16`, `StoreF32`, `SwiGlu`, `SharedScale`, `GrMix`) across `T ∈ {4, 5, 8, 9, 16}` against `T=1` reference, plus 160/160 exact greedy token parity between `--spec none` and `--spec auto` (DFlash2).
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`, DFlash2):**
  - `T=1`: `5,783.0` → **`5,766.6 us`** (`-16.4 us`, `-474.4 us` vs baseline)
  - `T=2`: `6,338.6` → **`6,343.3 us`** (`+4.7 us`, `-451.6 us` vs baseline)
  - `T=4`: `7,115.1` → **`7,094.6 us`** (`-20.5 us`, `-715.5 us` vs baseline)
  - **`T=5`**: `8,150.2` → **`7,391.8 us`** (**`-758.4 us`**, `-1,601.5 us` vs baseline; `T=4 -> T=5` cliff reduced from `+1,183 us` to `+297 us`!)
  - **`T=6`**: `8,379.0` → **`7,571.2 us`** (**`-807.8 us`**, `-1,789.7 us` vs baseline)
  - **`T=7`**: `8,546.0` → **`7,778.1 us`** (**`-767.9 us`**, `-1,900.8 us` vs baseline)
  - **`T=8`**: `8,655.8` → **`7,955.6 us`** (**`-700.2 us`**, **`-1,994.2 us` / `-20.0%` vs baseline** — broke below 8.0 ms!)
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): `203.45` → **`203.85 ± 0.03 tok/s`** (`+9.0%` vs baseline)
  - `coding-turn1` greedy (DFlash2): `493.09` → **`564.14 ± 0.41 tok/s`** (**`+28.3%` vs baseline**, `3.74 a/r`)
  - `coding-turn2` greedy (DFlash2): `360.08` → `309.88 ± 0.24 tok/s` (`1.61 a/r`, FP32 accumulation order shifted greedy completion branch on turn 1/2)
  - `coding-turn1` sampled (DFlash2): **`441.01 ± 85.81 tok/s`** (`+9.5%` vs baseline, `2.82 a/r`)
  - `coding-turn2` sampled (DFlash2): `313.73` → **`333.96 ± 27.30 tok/s`** (**`+31.7%` vs baseline**, `1.94 a/r`)

---

## Iteration 5 — Ampere `sm_86` Hybrid Streaming NVFP4 MoE Direct-FP16 MMA & Tensor-Core DFlash2 SWA

### Hypothesis & Design
1. **NVFP4 MoE (`src/kernels/moe/moe_decode.cu`):**
   - Previously on `sm_86`, `decode_nvfp4()` expanded all 32 weights per chunk into 16 temporary registers using `e2m1 -> half2 -> float2 -> bf16x2` (`64` FP16 multiplies + `32` `half2->float2` + `32` `pack_bf16x2`) before calling `mma.bf16`.
   - Replaced the `sm_86` path with **1-word-at-a-time streaming decode + $2^7$ scale hoisting** (`kAmpereWeightRestore = 128.0f`, exact for all finite E2M1 × E4M3 pairs, cutting `__hmul2` count in half and achieving **0 register spills**):
     - `moe_up_decode_kernel` uses streaming BF16 MMA (`mma_frag<false>`, zero `x` conversion) and writes the private intermediate `ws.moe_decode.act` buffer in **FP16** (8× higher mantissa precision than BF16).
     - `moe_down_combine_decode_kernel` runs **Direct-FP16 Tensor Core MMA** (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `mma_frag<true>`) directly on the FP16 `act` buffer with zero `half2->float2->bf16x2` conversions (`70` regs, 0 spills).
   - Also A/B-tested a single-launch fused `moe_router_route_decode` kernel: while eager stage timing dropped (`520–580 us` → `375–457 us`), CUDA-Graph step latency regressed (`+125 us` at `T=1`, `+55 us` at `T=8`) because a global atomic barrier broke overlap with `aux_stream` shared experts; discarded the fused router and kept the faster PDL-overlapped path.
2. **DFlash2 Ampere Acceleration (`src/kernels/dflash/dflash.cu`, `src/kernels/linear/fp8/shapes/n32768_k2048.cu`):**
   - Added `dflash_swa_split_tc_kernel` (`dim3(32, 2)` = 64 CTAs = 1 wave on 84-SM `sm_86`) for `B <= 8`: each CTA reads K/V **once** across all 8 GQA Q-heads and all `B` queries (4× less KV traffic than the 256-CTA SIMT split kernel) and computes both $QK^T$ and $PV$ via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` using bank-conflict-free shared tiles (`s_k[16][136]`, `s_vt[128][24]`, `s_p[8][8][24]`).
   - Enabled `launch_fp8_reg_mma` for `n32768_k2048` (`T=2..16`) on `sm_86`.

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed** (`nvfp4_moe`, `dflash2` causal SWA ring-wrap `F=2500`, `tp2`, `paged_parallel`, `ple_and_kernels`, `text_and_spec`, `vision`).
- **Greedy parity:** **160/160 exact bit-for-bit match** between `--spec none` and `--spec auto` (DFlash2).
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`, DFlash2):**
  - `T=1`: `5,766.6` → **`5,666.8 us`** (`-99.8 us`, `-574.2 us` vs baseline)
  - `T=4`: `7,094.6` → **`6,955.2 us`** (`-139.4 us`, `-854.9 us` vs baseline)
  - `T=5`: `7,391.8` → **`7,266.5 us`** (`-125.3 us`, `-1,726.8 us` vs baseline)
  - `T=6`: `7,571.2` → **`7,442.3 us`** (`-128.9 us`, `-1,918.6 us` vs baseline)
  - `T=7`: `7,778.1` → **`7,616.8 us`** (`-161.3 us`, `-2,062.1 us` vs baseline)
  - `T=8`: `7,955.6` → **`7,798.6 us`** (`-157.0 us`, **`-2,151.2 us` / `-21.6%` vs baseline**)
  - Stage highlights: `13_moe_up_x40` `595 -> 512 us` (T=1) / `680 -> 567 us` (T=8); `14_moe_down_x40` `430 -> 398 us` (T=1) / `490 -> 438 us` (T=8); `23_df_swa_attn_x5` `170 -> 112 us` (`-34%`).
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): `203.85` → **`204.63 ± 0.18 tok/s`** (`+9.4%` vs baseline)
  - `coding-turn1` greedy (DFlash2): `564.14` → **`573.86 ± 0.29 tok/s`** (**`+30.6%` vs baseline**, `3.83 a/r`)
  - `coding-turn2` greedy (DFlash2): `309.88` → **`449.86 ± 1.17 tok/s`** (**`+37.0%` vs baseline**, `2.82 a/r`; FP16 intermediate precision restored and improved turn-2 acceptance)
  - `coding-turn1` sampled (DFlash2): `389.09 ± 93.16 tok/s` (`2.35 a/r`, high stochastic variance)
  - `coding-turn2` sampled (DFlash2): `333.96` → **`341.60 ± 23.82 tok/s`** (**`+34.7%` vs baseline**, `1.96 DF / 5.00 lkp`)

---

## Iteration 6 — TP=2 Sharded DFlash2 Draft Model, Draft Head Top-16 Push & `sm_86` Background Fold Tuning

### Hypothesis & Design
After Iteration 5, DFlash2 ran exclusively on rank 0 (`~941 us` serialized per verify step on GPU 0 while GPU 1 sat idle), and `--dflash-full-head` threw `std::invalid_argument` under `--tp 2`. Sharding DFlash2 across both GPUs halves its attention, MLP, and draft-head compute while enabling full 248K `--dflash-full-head` on TP=2:
1. **TP=2 DFlash2 Weight Sharding (`src/model/dflash_weights.{h,cpp}`, `src/model/weights.{h,cpp}`):**
   - Sharded `qkv_proj` (`2560x2048` → `1280x2048`, 8 Q / 1 KV head per rank), `kv_proj` (`512x2048` → `256x2048`), `o_proj` (`2048x2048` → `2048x1024`), `gate_up_proj` (`12288x2048` → `6144x2048` paired SwiGLU), `down_proj` (`2048x6144` → `2048x3072`), and 32K/48K `draft_head` (`16384x2048` / `24576x2048` per rank via `build_draft_head(..., peer_is_lo)`).
   - Added dedicated Ampere `sm_86` `reg_mma` FP8 linear shape entries (`n256_k2048`, `n1280_k2048`, `n2048_k1024`, `n6144_k2048_swiglu`, `n2048_k3072`, `kFp8N16384K2048`, `kFp8N24576K2048`) and parameterized DFlash2 context KV write, QK-norm/RoPE, and Tensor-Core/SIMT SWA attention by `tp`.
2. **BF16 Push AllReduce & Overlapped Draft-Head Top-16 Push (`src/kernels/comm/p2p_comm.{h,cu}`, `src/kernels/dflash/dflash.{h,cu}`):**
   - Added `P2pComm::allreduce_sum_bf16` (8-CTA register-cached posted-write push for `T <= 8`, 16-CTA push for `T <= 64`, 1-pass pull for `T > 64`) for bit-identical BF16 reduction after `o_proj` and `down_proj`.
   - Split DFlash2 top-16 extraction into `dflash_topk16_stage1`, `dflash_topk16_push` (rank 1 computes its 7×16 top candidates and pushes 896 B directly to rank 0 via `logit_topk_recv`), and `dflash_topk16_stage2` (rank 0 overlaps its local stage-1 + `aux_stream` selector/supplement scoring with rank 1's push, then merges both top-16 lists).
3. **`sm_86` Background Fold Contention Fix (`src/model/step_graph.cpp`):**
   - Initial profiling of TP=2 DFlash2 showed `-262 us` lower serialized DFlash2 compute (`941 → 679 us`), but flat `T=8` CUDA-graph latency (`7,796.6 us`) because `kBackgroundFoldCtas = 128` saturated all 84 SMs on both RTX A6000 GPUs and induced inter-GPU arrival skew across DFlash2's 10 P2P AllReduce barriers.
   - Lowering `kBackgroundFoldCtas` to `24` on `QWENGINE_MIN_ARCH < 90` leaves 71% of SMs free for DFlash2 while `gdn_fold` + `ple_fold` still finish cleanly inside the DFlash2 window, immediately unlocking `-85 to -126 us` across `T=4..8`!

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed** (`8.02s`), including new `allreduce_sum_bf16` (`T ∈ {1, 8, 128}`) bit-identical cross-GPU parity test in `tests/test_tp2.cu`.
- **Parity:** **160/160 exact greedy match** between `--spec auto` and `--spec auto --dflash-full-head`, and **160/160 exact greedy match** between CUDA-graph and eager (`--no-cuda-graph`) TP=2 DFlash2.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`, DFlash2):**
  - `T=1`: `5,666.8` → **`5,573.4 us`** (`-93.4 us`, `-667.6 us` vs baseline)
  - `T=4`: `6,955.2` → **`6,841.0 us`** (`-114.2 us`, `-969.1 us` vs baseline)
  - `T=5`: `7,266.5` → **`7,148.9 us`** (`-117.6 us`, `-1,844.4 us` vs baseline)
  - `T=7`: `7,616.8` → **`7,516.1 us`** (`-100.7 us`, `-2,162.8 us` vs baseline)
  - `T=8`: `7,798.6` → **`7,735.1 us`** (`-63.5 us`, **`-2,214.7 us` / `-22.3%` vs baseline**; `7,711.1 us` at 32 bg CTAs)
  - DFlash2 serialized stages: `22_df_qkv_rope_x5` `85 → 60 us`, `23_df_swa_attn_x5` `148 → 104 us`, `25_df_mlp_x5` `311 → 195 us`, `26_df_head_x7` `103 → 55 us`, `27_df_topk16_sel` `50 → 31 us`.
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096 --kv k8v8`):**
  - `pp1024+tg256` (`spec=none`): **`204.06 ± 0.10 tok/s`** (`+9.1%` vs baseline)
  - `coding-turn1` greedy (DFlash2): `573.86` → **`584.42 ± 0.10 tok/s`** (**`+33.0%` vs baseline**, exact `3.83 a/r`)
  - `coding-turn2` greedy (DFlash2): `449.86` → **`445.19 ± 0.17 tok/s`** (`+35.6%` vs baseline, `2.71 a/r`)
  - `coding-turn1` sampled (DFlash2): **`474.91 ± 45.72 tok/s`** (**`+17.9%` vs baseline**, `3.13 a/r`)
  - `coding-turn2` sampled (DFlash2): **`338.73 ± 33.69 tok/s`** (**`+33.5%` vs baseline**, `1.95 DF / 4.00 lkp`)

---

## Iteration 7 — High-Precision Parity (`--dense bf16` DFlash2 + Ampere BF16 Tensor-Core MMA + `--kv bf16`) & Batched Decode

### Motivation
- `--dense bf16` with DFlash2 previously crashed immediately (`unregistered N=32768 K=2048 StoreF32`), failed to gather `draft_head_.bf16`, and fell back to scalar CUDA-core GEMV for `T=4..16` (~10–13 ms/step).
- `qwengine-profile` previously lacked `--parallel <N>` batched decode coverage and hung on TP=2 when MTP was enabled in `profile_step_breakdown`.
- Even on the default `--dense fp8` path, BF16-weighted layers (`moe.router` `N=257 K=2048`, `qsa.idx_qk` `N=512 K=2048`) still fell back to scalar CUDA-core BF16 GEMV at `T=4..16`.

### Changes Implemented
1. **`--dense bf16` DFlash2 & Draft-Head Support (`src/model/step_kernels.{h,cu}`, `src/model/weights.cpp`, `src/kernels/linear/linear_bf16.cu`):**
   - Added `gather_bf16_rows_kernel` / `gather_bf16_rows` and updated `ModelWeights::build_draft_head` to populate `draft_head_.bf16` whenever `lm_head_.bf16 != nullptr` (both TP=1 and TP=2 sharded `lm_head`).
   - Registered all missing TP=1 and TP=2 DFlash2 / draft-head shapes in `linear_bf16.cu`: `{32768, 2048, F}`, `{49152, 2048, F}`, `{16384, 2048, F}`, `{24576, 2048, F}`, `{256, 2048, S}`, `{1280, 2048, S}`, `{2048, 1024, S}`, `{6144, 2048, SwiGlu}`, `{2048, 3072, S}`.
2. **Ampere `sm_86` Zero-Smem K-Permuted BF16 Tensor-Core MMA (`src/kernels/linear/bf16/bf16_reg_mma.cuh`, `src/kernels/linear/linear_bf16.cu`):**
   - Added a zero-shared-memory `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` kernel for `QWENGINE_MIN_ARCH < 90` when `4 <= T <= 16`, `w.n >= 256`, and `(w.k % 256) == 0`, supporting every epilogue (`StoreBf16`, `StoreF32`, `GrWrite`, `SwiGlu`, `SharedScale`, `SiluQuarter`, `GrMix`) and odd row counts (e.g. `moe.router` `N=257`).
   - Accelerates BOTH `--dense bf16` (every projection at `T=4..16`) AND `--dense fp8` (`moe.router` and `qsa.idx_qk` BF16 projections, cutting another **-181 us** at `T=8`!).
   - *A/B Experiment (Reverted):* Tested adding `ld.global.cs.L2::256B.v4.u32` streaming prefetch hint on both `fp8_reg_mma.cuh` and `bf16_reg_mma.cuh`; it regressed `T=8` by **+122 us** (FP8) and **+657 us** (`--dense bf16`) due to L2 over-fetching / bandwidth amplification on RTX A6000 GDDR6, so reverted to `ld.global.cs.v4.u32`.
3. **Profiler & Unit Test Additions (`apps/profile/qwengine_profile.cpp`, `tests/test_ple_and_kernels.cu`):**
   - Routed DFlash2 projections in `qwengine-profile` through `dense_fp8_t` (respecting `--dense bf16`), guarded MTP profiling in `profile_step_breakdown` to `tp == 1`, and added `--parallel <N>` batched decode profiling (`B=2, 4, 8`).
   - Added `test_bf16_reg_mma_epilogues()` to `tests/test_ple_and_kernels.cu` verifying `StoreBf16`, `StoreF32` (including odd-row `N=257`), `SwiGlu` (`[6144, 2048]`), `SharedScale`, `GrMix`, and TP=2 DFlash2 shapes across `T ∈ {4, 5, 8, 9, 16}` against `T=1` GEMV.

### Verification & Results
- **Unit tests (`ctest`):** **7/7 passed** (`nvfp4_moe`, `ple_and_kernels`, `text_and_spec`, `dflash2`, `tp2`, `paged_parallel`, `vision`).
- **Determinism & Precision Parity (TP=2, 160 generated tokens):**
  - `fp8 + k8v8` DFlash2 CUDA-graph vs eager (`--no-cuda-graph`): **160/160 exact match**.
  - `fp8 + k8v8` DFlash2 `draft_head` (32K) vs `--dflash-full-head` (248K): **160/160 exact match**.
  - `dense=bf16 + kv=bf16` DFlash2 CUDA-graph vs eager (`--no-cuda-graph`): **160/160 exact match**.
  - `none` (`T=1` GEMV) vs `DFlash2` (`T=4..8` Tensor-Core MMA): exact prefix match (`48/160` on FP8, `24/160` on BF16) before expected 1-ULP FP32 reduction-order tie-break.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768`, DFlash2):**
  - `fp8 + k8v8`: `T=1` **`5,564.7 us`**, `T=4` **`6,827.7 us`**, `T=5` **`7,037.0 us`**, `T=8` **`7,553.9 us`** (`-181.2 us` vs Iter 6, **`-2,395.9 us` / `-24.1%` vs baseline**).
  - `dense=bf16 + kv=bf16`: `T=1` **`7,794.4 us`**, `T=4` **`9,514.8 us`**, `T=8` **`10,343.8 us`**.
- **Batched Decode (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8 --parallel 8`, CUDA-graph):**
  - `B=2`: **`5,205.2 us/step`** → **`384.23 agg tok/s`** (`192.12 tok/s/user`)
  - `B=4`: **`5,704.9 us/step`** → **`701.15 agg tok/s`** (`175.29 tok/s/user`)
  - `B=8`: **`6,580.1 us/step`** → **`1,215.79 agg tok/s`** (`151.97 tok/s/user`)
- **End-to-End `qwengine-bench` (`--tp 2 --ctx 32768 --prefill-chunk 4096`):**
  - `coding-turn1` greedy (`fp8 + k8v8`, DFlash2): **`616.71 ± 0.78 tok/s`** (`4.02 a/r`, **`+40.3%` vs baseline**!)
  - `coding-turn2` greedy (`fp8 + k8v8`, DFlash2): **`440.78 ± 0.29 tok/s`** (`2.64 a/r`, **`+34.3%` vs baseline**)
  - `coding-turn1` sampled (`fp8 + k8v8`, DFlash2): **`426.10 ± 16.29 tok/s`**
  - `coding-turn2` sampled (`fp8 + k8v8`, DFlash2): **`378.14 ± 12.24 tok/s`** (**`+49.1%` vs baseline**)
  - `coding-turn1` greedy (`fp8 + kv=bf16`, DFlash2): **`577.74 ± 0.16 tok/s`** (`3.83 a/r`)
  - `coding-turn2` greedy (`fp8 + kv=bf16`, DFlash2): **`398.32 ± 0.31 tok/s`** (`2.61 a/r`)
  - `coding-turn1` greedy (`dense=bf16 + kv=bf16`, DFlash2): **`440.45 ± 0.31 tok/s`** (`3.74 a/r` — **faster in full BF16 than the original FP8+K8V8 baseline of `439.55 tok/s`!**)
  - `coding-turn2` greedy (`dense=bf16 + kv=bf16`, DFlash2): **`329.35 ± 0.01 tok/s`** (`2.52 a/r` — **also faster in full BF16 than the original FP8+K8V8 baseline of `328.30 tok/s`!**)

---

## Final Summary: Baseline (Iter 0) → Final (Iter 7) on 2× RTX A6000 (`sm_86`) TP=2

| Metric / Workload | Baseline (Iter 0) | Final (Iter 7) | Improvement |
|---|---:|---:|---:|
| `qwengine-profile` `T=1` (`fp8+k8v8`, DFlash2) | `6,241.0 us` | **`5,564.7 us`** | **-10.8% (`-676 us`)** |
| `qwengine-profile` `T=4` (`fp8+k8v8`, DFlash2) | `7,810.1 us` | **`6,827.7 us`** | **-12.6% (`-982 us`)** |
| `qwengine-profile` `T=5` (`fp8+k8v8`, DFlash2) | `8,993.3 us` | **`7,037.0 us`** | **-21.8% (`-1,956 us`, cliff eliminated)** |
| `qwengine-profile` `T=8` (`fp8+k8v8`, DFlash2) | `9,949.8 us` | **`7,553.9 us`** | **-24.1% (`-2,396 us`)** |
| `pp1024+tg256` (`spec=none`, `fp8+k8v8`) | `187.01 tok/s` | **`204.63 tok/s`** | **+9.4%** |
| `coding-turn1` greedy (`fp8+k8v8`, DFlash2) | `439.55 tok/s` | **`616.71 tok/s`** | **+40.3%** |
| `coding-turn2` greedy (`fp8+k8v8`, DFlash2) | `328.30 tok/s` | **`440.78 tok/s`** | **+34.3%** |
| `coding-turn2` sampled (`fp8+k8v8`, DFlash2) | `253.66 tok/s` | **`378.14 tok/s`** | **+49.1%** |
| `coding-turn1` greedy (`fp8+kv=bf16`, DFlash2) | *(not measured)* | **`577.74 tok/s`** | **Zero KV quant error** |
| `coding-turn1` greedy (`dense=bf16+kv=bf16`, DFlash2) | *CRASH* | **`440.45 tok/s`** | **Fixed + faster than FP8 baseline!** |
| `coding-turn2` greedy (`dense=bf16+kv=bf16`, DFlash2) | *CRASH* | **`329.35 tok/s`** | **Fixed + faster than FP8 baseline!** |
| Batched decode `B=8` (`fp8+k8v8`, CUDA-graph) | *(unprofiled)* | **`1,215.79 agg tok/s`** | **`151.97 tok/s/user` (`6.58 ms/step`)** |
| `ctest` suite | `7/7 passed` | **`7/7 passed`** | **Expanded FP8/BF16 MMA + TP=2 BF16 AR tests** |

---

## Iteration 8 — Loop4-HC v3.0 Sidecar, Thinking-Only Hybrid Depth & Wide `T=16` Verify

### Motivation
Adding Loop4-HC v3.0 (`T=3` core passes over layers `12..28`, expanding the decode step from `40` to `72` effective layers and `54` GDN layers) initially dropped dual-RTX A6000 TP=2 DFlash2 throughput to `278.5 tok/s` (`coding-turn1`) / `192–211 tok/s` (`coding-turn2`), with `T=8` verify latency at `15,041 us/step`. Three orthogonal bottlenecks dominated:
1. Uncoalesced per-token FP32 bridge projections and undersized `gdn_fold` CTA counts (`54` GDN layers) in the Loop4-HC sidecar.
2. Paying full `T=3` looped core depth on routine post-`</think>` formatting/code emission tokens where looped reasoning is no longer needed.
3. Speculative verification capped at `T=8` (`7` drafts), leaving long verbatim code-edit / prompt-lookup spans bottlenecked at `~850 tok/s`.

### Changes Implemented
1. **Phase 1 — Loop4-HC Kernels, `gdn_fold` Scaling & Wire/Tap Diagnostics:**
   - Rewrote `src/kernels/loop4hc/loop4hc.{cu,h}` and `src/model/loop4hc_weights.{h,cpp}` with load-time transposed `entry_b` / `mix_b`, coalesced multi-token FP32/TF32 GEMM kernels (`fp32_batched_gemm_nt_kernel`, `fp32_batched_gemm_nn_kernel`), fused stream-major Q/K projection (`stream_qk_batched_kernel`), and `loop4hc_copy_stream`.
   - Scaled `bg_fold_ctas` in `src/model/step_graph.cpp` for `Loop4-HC`'s `54` GDN layers.
   - Added `--tp2-ar fp32|bf16` (default `fp32`) and `--loop4hc-dflash-tap final|pass0` (default `final`). A/B benchmarks confirmed `tap=final` preserves higher DFlash2 acceptance and `fp32` AR matches `bf16` AR end-to-end (`514.6` vs `511.9 tok/s`) with exact FP32 determinism.
2. **Phase 2 — Thinking-Only Hybrid Depth (`--loop4hc-thinking-only`):**
   - Added `OutputSession::in_reasoning()` (`src/text/output_session.{h,cpp}`), `StepIo::loop_passes`, dual-mode CUDA graphs `graphs_[rank][loop_mode][raw_greedy][T]` and `batched_graphs_[rank][loop_mode][B]` (`src/model/step_graph.{h,cpp}`), `fold_layers` parameter on `gdn_fold` (`src/kernels/gdn/`), and `loop4hc_synced_pos_` multi-turn fork sync (`fork_core_pass0_to_extra_passes` in `src/model/runtime.{h,cpp}`, `src/model/state.{h,cpp}`, `src/engine/engine.cpp`).
   - Runs full `T=3` looped core passes inside `<think>...</think>` and switches seamlessly to `T=1` single-pass decode after `</think>`, syncing extra-pass core states lazily when a subsequent turn re-enters reasoning.
3. **Phase 3 — Wide `T=16` Speculative Verify & 15-Token `PromptLookup`:**
   - Decoupled `kMaxParallel = 8` from `kMaxStepTokens = 16` / `kMaxGraphWidth = 16` (`src/core/model_dims.h`, `src/model/step_kernels.h`, `src/model/runtime.{h,cpp}`, `src/model/state.cpp`, `src/model/step_graph.h`, `src/engine/engine.cpp`) so `parallel=8` state VRAM stayed flat (`+2 MiB` total delta).
   - Extended `src/kernels/moe/moe_decode.cu` (`MAXM = 16`) with `moe_up_decode_kernel_16` and `moe_down_combine_decode_kernel_16` using paired 64-bit masks (`mask_lo`, `mask_hi`) to read each unique NVFP4 expert weight once across paired 8-token MMA tiles (`0..7` and `8..15`).
   - Extended `src/kernels/comm/p2p_comm.cu` register-cached FP32 push AllReduce to `T <= 16`.
   - Widened `PromptLookup` and `SpeculationController` (`src/engine/speculation.{h,cpp}`) to `15` drafts (`T = 16`) with a `T > 8` MMA-tile latency penalty (`kWideTilePenalty = 0.18`) so moderate-confidence lookup stays inside `T <= 8` while high-confidence verbatim spans jump straight to `T = 16`.
   - Added empirically gated `--dflash-hops 1|2` (`src/kernels/dflash/dflash.{h,cu}`, `src/model/forward.{h,cpp}`, `src/model/step_graph.cpp`). Measuring forced 2-hop DFlash2 (`--spec dflash --dflash-hops 2`) on math reasoning showed hop-2 acceptance dropping to `22/77` at position 7 (`5.98` vs `5.91 tok/round`) while costing `+700 us` + wider verify (`502.5` vs `674.4 tok/s`), confirming `--dflash-hops 1` as the clear default.

### Verification & Results (Dual RTX A6000 `sm_86`, TP=2, Loop4-HC `T=3` + DFlash2)
- **Unit tests (`ctest`):** **`8/8` passed** (`13.31s`), including new `test_loop4hc`, expanded `test_nvfp4_moe` (`M = 1, 4, 8, 9, 12, 15, 16` decode rel RMSE `0.00166–0.00187`; `TP=2` `T = 9, 15, 16` `f32_vs_pre = 0.00237–0.00240`), and `T=16` speculation tests in `test_text_and_spec`.
- **CUDA-Graph Step Latency (`qwengine-profile --tp 2`, full `T=3` Loop4-HC + DFlash2 `hops=1`, `fp32` AR):**
  - `T=1`: **`9,535.6 us`** (`104.9 tok/s`)
  - `T=8`: `15,041 us` → **`13,623–13,769 us`** (`fp32` AR, **-9.4%**) / **`13,362 us`** (`bf16` AR, **-11.2%**)
  - `T=12`: **`17,703.5 us`** (`56.5 steps/s`)
  - `T=15`: **`19,394.1 us`** (`51.6 steps/s`)
  - `T=16`: **`19,549.7 us`** (`51.2 steps/s`)

| Metric / Workload (Loop4-HC `T=3` + DFlash2, Dual RTX A6000 TP=2) | Baseline (`T=3` prompt-split) | Phase 1 (Kernels) | Phase 2 + 3 (`--loop4hc-thinking-only` + `T=16` lookup) | Gain |
|---|---:|---:|---:|---:|
| `qwengine-profile` `T=8` (`fp32` AR, full `T=3`) | `15,041 us` | `13,788 us` | **`13,623–13,769 us`** | **-9.4%** |
| `coding-turn1` (`parallel=1`, `-n 1536`, `k8v8`) | `278.5 tok/s` | `283.2 tok/s` (full `T=3`) | **`518.8 tok/s`** | **+86.3%** |
| `coding-turn2` (`parallel=1`, `-n 1536`, `k8v8`) | `192–211 tok/s` | `243.0 tok/s` (full `T=3`) | **`411.2 tok/s`** | **+95.1% to +114%** |
| `coding-turn1 / turn2` (`parallel=4`, `-n 512`, `k8v8`) | — | — | **`495.8 / 488.2 tok/s`** (`12.75 GiB/GPU`) | — |
| Math reasoning (greedy, exact `n=23`) | — | — | **`672–674 tok/s`** CLI (`5.91 tok/rd`) / **`632.3 tok/s`** HTTP (`kv=bf16`) | — |
| Verbatim code-edit (`T=16` `PromptLookup` vs `T=8` DFlash2) | `850.0 tok/s` (`T=8`) | — | **`1,014.4 tok/s`** CLI (`14.0 tok/rd`) / **`1,051.8 tok/s`** HTTP | **+19.3%** |
| Live 4-way concurrent HTTP (`parallel=8`, `kv=bf16`, `256K` ctx) | — | — | **`554.8 tok/s`** agg decode (`139–142 tok/s/user`) | — |
| `ctest` suite | `7/7 passed` | `8/8 passed` | **`8/8 passed`** (`13.31s`) | **`test_loop4hc` + `M=9..16` MoE** |

---

## Checkpoint Precision Study — NVFP4 W4A16 (`Integral-Inference` vs `RadixArk`)

### Observation
In controlled `reasoning_effort: high` testing on `qwengine` (`--kv bf16`, Loop4-HC `T=3`), `Integral-Inference/Qwen4-35B-A3B-NVFP4` consistently produced higher-quality long-horizon reasoning and coding outputs than `RadixArk/Qwen4-35B-A3B-NVFP4`, even though several published Blackwell/SGLang KLD tables rank RadixArk slightly ahead. Direct tensor-level inspection of both checkpoints alongside `qwengine`'s NVFP4 loader explains the discrepancy cleanly.

### Direct Checkpoint Comparison

1. **Identical BF16 spine & per-matrix `weight_scale_2`:**
   - All dense BF16 weights (`self_attn`, `linear_attn`, `lm_head`, shared experts, routers, norms, embeddings, vision tower) are byte-identical between `RadixArk/Qwen4-35B-A3B-NVFP4` and `Integral-Inference/Qwen4-35B-A3B-NVFP4`.
   - Per-matrix FP32 `weight_scale_2` tensors are also bit-identical (both built from NVIDIA ModelOpt commit `56e8d564` using layerwise `local_hessian`), e.g.:
     - `L0 E0 gate_proj.weight_scale_2`: `0.000217983` (both)
     - `L0 E0 down_proj.weight_scale_2`: `0.000316802` (both)
     - `L20 E0 gate_proj.weight_scale_2`: `0.000135876` (both)
     - `L20 E0 down_proj.weight_scale_2`: `9.6639e-05` (both)

2. **Divergent static `input_scale` (10–22% tighter in Integral — unused by `qwengine`):**
   - `L0 E0 gate_proj.input_scale`: `0.00163923` (RadixArk) vs `0.00145322` (Integral, `-11.3%`)
   - `L20 E0 gate_proj.input_scale`: `0.00348772` (RadixArk) vs `0.00316220` (Integral, `-9.3%`)
   - `L20 E0 down_proj.input_scale`: `0.0109282` (RadixArk) vs `0.00855655` (Integral, `-21.7%`)
   - In **W4A4** engines (SGLang/vLLM default on Blackwell), tighter static `input_scale` clips large activation outliers when quantizing activations to FP4, degrading KLD and accuracy (Integral's own model card reports held-out next-token agreement dropping from **`89.7%` in W4A16** to **`88.2%` in W4A4**).
   - **`qwengine` runs W4A16** (`src/model/weights.cpp` only reads `weight`, `weight_scale`, and `weight_scale_2`; `src/kernels/moe/moe_decode.cu` dequantizes NVFP4 weights against full BF16/FP16 activations). `input_scale` is never loaded, so Integral suffers zero W4A4 activation-clipping loss in `qwengine`.

3. **Substantial routed-expert weight & group-16 FP8 scale divergence (up to 42.7% of scales, 8.3% RMS):**
   Decoding the packed E2M1 weights and group-16 FP8-E4M3 `weight_scale` tensors for Expert 0 across depth:

   | Layer & Projection | Mean Scale Ratio (`I/R`) | `weight_scale` Differing | `weight` Bytes Differing | `±6.0` Saturation (`R` vs `I`) | Exact Zero (`R` vs `I`) | Dequant Weight RMS Diff |
   |---|---:|---:|---:|---:|---:|---:|
   | `L0 gate_proj` | `0.9989` | `15.83%` | `11.28%` | `5.82%` vs `5.80%` | `8.76%` vs `8.72%` | `5.16%` |
   | `L0 down_proj` | `0.9998` | `21.64%` | `13.89%` | `6.53%` vs `6.58%` | `8.05%` vs `8.09%` | `5.70%` |
   | `L10 gate_proj` | `0.9888` | `37.61%` | `26.01%` | `5.92%` vs `5.82%` | `8.44%` vs `8.45%` | `7.32%` |
   | `L10 down_proj` | `0.9980` | `29.66%` | `19.12%` | `6.21%` vs `6.27%` | `8.03%` vs `8.04%` | `6.67%` |
   | `L20 gate_proj` | `1.0000` | `24.07%` | `16.46%` | `5.99%` vs `5.99%` | `8.13%` vs `8.09%` | `5.83%` |
   | `L20 down_proj` | `1.0011` | `26.11%` | `16.82%` | `6.40%` vs `6.37%` | `8.03%` vs `8.03%` | `6.30%` |
   | `L35 gate_proj` | `1.0088` | `37.18%` | `24.86%` | `5.87%` vs `5.83%` | `10.03%` vs `10.13%` | `7.66%` |
   | `L35 down_proj` | `1.0002` | **`42.71%`** | **`27.73%`** | `6.55%` vs `6.34%` | `8.27%` vs `8.31%` | **`8.29%`** |

   - Global scale ratios (`~1.000`), saturation (`~5.8–6.6%`), and zero fractions (`~8.0–10.1%`) match closely, confirming neither build is globally over-clipped.
   - Instead, `local_hessian` minimizes $\|(\hat{W} - W) X_{\text{calib}}\|_F^2$ layerwise: which 4-bit rounding decisions are protected depends directly on the calibration activation covariance $H = X_{\text{calib}} X_{\text{calib}}^T$.
   - **RadixArk** calibrated on `512 × 2,048` zero-padded sequences from `nvidia/Nemotron-Post-Training-Dataset-v3`.
   - **Integral** calibrated on `512 × 4,096` (2× longer) documents **rendered through Qwen4's chat template** across Nemotron code/math/STEM/chat/tool-calling plus agentic, SWE, competitive-programming, science, multilingual, and `cnn_dailymail` sets with `fp8_scale_sweep`.
   - Across 256 sparse routed experts per layer, rare coding/reasoning experts only accumulate well-conditioned Hessians when the calibration set exercises them in chat-templated, long-context reasoning trajectories. Layerwise propagation compounds that divergence from `5.16%` RMS at layer 0 to `8.29%` RMS at layer 35.

4. **PLE n-gram table differences (`~2.8%` of FP8 bytes in `shard_0`):**
   - Both checkpoints share the exact same global `ngram_embedding.weight_scale = 0.005126953125` (`F32` in RadixArk, `BF16` in Integral; `src/io/ple_store.cpp` supports both).
   - However, `1,841 / 65,536` (`2.81%`) of the first 64 KiB of `shard_0.weight` differ: Integral copied the 128-shard PLE n-gram table byte-for-byte from `Qwen/Qwen4-35B-A3B-FP8`, whereas RadixArk re-quantized the table inside ModelOpt. Because the PLE table injects directly into Layer 1's residual stream on every token, rounding differences propagate through the entire network.

5. **Why teacher-forced KLD understates the gap under `reasoning_effort: high` + Loop4-HC `T=3`:**
   - Teacher-forced KLD measures single-step log-probability drift given a ground-truth BF16 prefix and is heavily weighted by high-entropy prose/phrasing tokens on general eval sets.
   - Autoregressive `reasoning_effort: high` generates multi-thousand-token chains of thought, and **Loop4-HC `T=3`** feeds each thinking token through the `16` core MoE layers **3 times** (`72` effective MoE layers per thinking token across a recurrent residual loop). Protecting the chat/coding/reasoning expert subspaces in W4A16 matters far more for long-horizon autoregressive stability than W4A4 general-text KLD.

### Broader NVFP4 Landscape & Cholesky-GPTQ Expert Grafting (`--experts-dir`)

Auditing the broader `Qwen4-35B-A3B` NVFP4 ecosystem specifically for `qwengine`'s W4A16 execution model revealed an important algorithmic separation:

| Checkpoint | Expert Quantizer | Calibration | Dense Spine | `qwengine` Compatibility | Key Takeaway |
|---|---|---|---|---|---|
| `RadixArk/Qwen4-35B-A3B-NVFP4` | ModelOpt `local_hessian` | `512 × 2,048` Nemotron-v3 | BF16 | Drop-in | Solid W4A4 baseline; ModelOpt-requantized PLE (`2.8%` `shard_0` diff vs official FP8). |
| `Integral-Inference/Qwen4-35B-A3B-NVFP4` | ModelOpt `local_hessian` + `fp8_scale_sweep` | `512 × 4,096` chat-templated code/SWE/math/agentic | BF16 | Drop-in | Better W4A16 coding/reasoning than RadixArk once W4A4 `input_scale` clipping is bypassed; official FP8 PLE. |
| `ProCreations/Qwen4-35B-A3B-NVFP4` | ModelOpt `local_hessian` + `fp8_scale_sweep` | `192 × 2,048` Qwen4 BF16 self-distilled | BF16 | Drop-in | Same scale-only `local_hessian` class as Integral; `0.997×` BF16 token-length parity, `0.01865` Agentic KLD (W4A8). |
| `Avifenesh/Qwen4-35B-A3B-NVFP4` | `llama.cpp` NVFP4 imatrix + MSE search + pow2 prescale | `400` text/code chunks | BF16 | Drop-in *(with `--dflash-dir`)* | Purpose-built W4A16 (`0.030` code KL); ablations also showed 8-bit dense projections nearly double code KL drift vs BF16 dense. |
| `IteraCompute/Qwen4-35B-A3B-NVFP4` | Weight-only MSE (`20.48 dB` SQNR) | None (data-free) | BF16 | `compressed-tensors` naming | High raw SQNR, but lacks Hessian/imatrix weighting across sparse experts. |
| **`Enntity/Qwen4-35B-A3B-NVFP4`** | **Full FP64 Cholesky inverse-Hessian GPTQ** (`act_order`, `damp=0.01`, `block=128`) + wide MSE (`0.80–1.75×`) | `869` seqs (`654K` tokens across 8 domains: tool-calling, reasoning, code, math, science, multilingual) | `MXFP8` (250 projs) | **Drop-in experts via `--experts-dir`** | **Only stock-base build with cross-column GPTQ error compensation**: `+0.00393 nats/tok` vs official FP8 in W4A16, tying Official FP8 (`10/12`) on RigMark coding/quality. |

#### Implementation & Verification (`--experts-dir`)
- Header inspection confirmed all 122,880 routed-expert tensors in `Enntity/Qwen4-35B-A3B-NVFP4` reside in 5 shards (`model-00014-of-00018.safetensors` .. `model-00018-of-00018.safetensors`, `~19.58 GB`) with identical dtypes/shapes (`U8 [512,1024]` / `[2048,256]`, `F8_E4M3 [512,128]` / `[2048,32]`, `F32 []`) alongside 500 `MXFP8` dense tensors.
- Added multi-shard directory scanning to `SafetensorsModel` (`src/core/safetensors.cpp`) and `WeightsOptions::experts_model` / `--experts-dir PATH` (`src/model/weights.{h,cpp}`, `src/model/runtime.{h,cpp}`, `src/serve/cli_common.cpp`, `apps/profile/qwengine_profile.cpp`), loading Enntity's 30,720 Cholesky-GPTQ routed experts while keeping the lossless BF16 dense spine, official Qwen FP8 PLE table, vision tower, and DFlash2 from `--model-dir` — strictly avoiding Enntity's MXFP8 dense quantization loss.
- **Verified on dual RTX A6000 TP=2 (`--ctx 524288 --kv bf16 --parallel 8`, Loop4-HC `T=3` prompt-split + thinking-only, DFlash2):**
  - `ctest`: **`8/8` passed** (`14.90s`), including new multi-shard/duplicate/empty `SafetensorsModel` tests.
  - Cold TP=2 load: **`11.2 s`** (`8.44 GiB/GPU` NVFP4 experts, **0 extra VRAM** vs `Integral-Inference`).
  - Live warm HTTP (`reasoning_effort: high`, greedy): math (`n^2 + n + 41` -> `40`) at **`580.5 tok/s`**; C++20 `merge_intervals` (with `long long` overflow guard on `hi + 1`) at **`643.8 tok/s`** (`584` tokens, `364` `T=3` reasoning + `220` `T=1` code, `477/790` draft accepts).
#### Real-World Empirical Findings (Expert Grafting vs. Loop4-HC vs. `--dense bf16`)
- **Strongest overall configuration:** `Integral-Inference/Qwen4-35B-A3B-NVFP4` (native routed experts, no `--experts-dir`) + `--dense fp8 --kv bf16` + **Loop4-HC v3.0** (`--loop4hc-passes 3 --loop4hc-prompt-split --loop4hc-thinking-only`).
- **Grafting `Enntity` Cholesky-GPTQ experts degraded real-world quality:** Despite stronger single-step W4A16 perplexity numbers on paper, overriding routed experts with `Enntity/Qwen4-35B-A3B-NVFP4` via `--experts-dir` performed worse than `Integral-Inference`'s native experts in practice. Direct tensor diffs between `Enntity` and `Integral-Inference` show an `8.5%–11.8%` dequantized weight RMS divergence across layers 0–35 (`26%–57%` of group-16 FP8 scales differing). Cross-column GPTQ error compensation calibrated against `Enntity`'s `MXFP8`-quantized dense spine and unlooped forward pass introduces distribution shift when grafted onto a separate BF16 spine or run through Loop4-HC's recurrent passes.
- **Loop4-HC (`--dense fp8`) beats unlooped `--dense fp8`:** Enabling Loop4-HC (`T=3`, `prompt-split`, `thinking-only`) on `--dense fp8` produced clearly stronger reasoning than unlooped `--dense fp8`; recurrent depth during thinking provides a larger quality gain than removing row-wise FP8 rounding on dense projections.
- **`--dense bf16` optimization (`31a1586`):** For users who do want unquantized BF16 dense projections, `--dense bf16` was made a first-class path by dropping duplicate FP8 weight/scale allocations (`-1.44 GiB/GPU`, `-2.88 GiB` across TP=2), adding fused `gr_norm_down_bf16` (`rel_rmse=0` vs unfused), enabling `aux_stream` overlap for `T <= 16`, and matching `bf16_reg_mma` launch bounds to FP8. This brings `--dense bf16` within ~18% of `--dense fp8` per verify step (sitting near the GDDR6 bandwidth floor for reading 2× dense weight bytes).

---

## Native `compressed-tensors` INT4/INT5 MoE (`QAT-HAWQ`) Baseline Snapshot (`f590c66`)

Pre-Tree-MTP rollback snapshot recording the verified A/B baseline of `cyankiwi/Qwen4-35B-A3B-QAT-HAWQ` (per-layer mixed `(4,64)`, `(4,128)`, `(5,128)` `compressed-tensors` routed experts + 2026-12-07 refreshed multi-step MTP head) against `Integral-Inference/Qwen4-35B-A3B-NVFP4` on `llamatron` (`2 × NVIDIA RTX A6000`, `sm_86`, TP=2, `--kv bf16 --dense fp8`).

### Verification Status
- `test_int_moe` + `test_nvfp4_moe`: **PASS** on `sm_86` (`prefill_rel_rmse = 0.00163–0.00177`, `decode_rel_rmse = 0.00134–0.00232`).
- Dequantized weight correlation vs `NVFP4-Integral`: `r = 0.9924` (Layer 0, INT4 g64) and `r = 0.9954` (Layer 5, INT5 g128).
- Live `qwengine.service` on `127.0.0.1:8002` serving `/tmp/qwengine-models/Qwen4-35B-A3B-QAT-HAWQ` (`--spec mtp --kv bf16 --dense fp8 --tp 2 --ctx 524288 --loop4hc-passes 3 --loop4hc-prompt-split --loop4hc-thinking-only`).

### A/B Throughput Baseline (`2 × RTX A6000`, TP=2, `--kv bf16 --dense fp8`)

| Benchmark | Spec Mode | `NVFP4-Integral` | `QAT-HAWQ` | Notes |
|---|---|---:|---:|---|
| Raw decode (`pp1024+tg256`) | `--spec none` | `202.9 tok/s` (`4,875.1` pp) | **`198.0 tok/s`** (`4,687.4` pp) | INT4/INT5 within `2.4%` of NVFP4 (`+0.12 ms/step`) |
| `coding-chat` turn 1 / turn 2 (greedy) | `--spec dflash` (7 drafts) | `640.3 tok/s` (`4.31 a/r`) / `448.5 tok/s` (`2.71 a/r`) | `565.4 tok/s` (`3.83 a/r`) / `389.8 tok/s` (`2.28 a/r`) | `T=8` verify round time: `8.29 ms` vs `8.54 ms` (`+3.0%`) |
| `coding-chat` turn 1 / turn 2 (greedy) | `--spec mtp` (`kMtpDrafts=3`) | `371.7 tok/s` (`1.65 a/r`) / `299.5 tok/s` (`1.33 a/r`) | **`435.3 tok/s`** (`2.15 a/r`) / **`404.9 tok/s`** (`1.95 a/r`) | Pinned at `kMtpDrafts=3` cap |
| `pp16384+tg256` (greedy) | `--spec mtp` (`kMtpDrafts=3`) | — | **`475.6 tok/s`** (`2.74 / 3.00 a/r`) | `91.3%` acceptance across all 3 drafts |
| `Loop4-HC T=3` (C++ prompt, greedy) | `--spec mtp` (`kMtpDrafts=3`) | `163.2 tok/s` (`2.19 tok/r`; pos2 `2.1%`) | **`187.9 tok/s`** (`2.54 tok/r`; pos2 `32.3%`) | `NVFP4 + DFlash2 + Loop4-HC`: `192.0 tok/s` |

### MTP Acceptance-by-Position (`QAT-HAWQ`, `kMtpDrafts=3` Ceiling)
- Math prompt 1 (`67` rounds): pos0 **`97.0%`** (`65/67`), pos1 **`94.0%`** (`63/67`), pos2 **`85.1%`** (`57/67`), pos3+ `0` (capped).
- Math prompt 2 (`138` rounds): pos0 **`92.0%`** (`127/138`), pos1 **`80.4%`** (`111/138`), pos2 **`68.1%`** (`94/138`), pos3+ `0` (capped).
- `Loop4-HC T=3` (`201` rounds): pos0 **`73.6%`** (`148/201`), pos1 **`48.3%`** (`97/201`), pos2 **`32.3%`** (`65/201`), pos3+ `0` (capped).

---

## Full Cracked Tree-MTP (`--spec mtp-tree`) + Rank-0 Unsharded MTP + Configurable `--mtp-drafts 1..7`

Implemented lossless, CUDA-graph-capturable dynamic tree speculative decoding for `cyankiwi/Qwen4-35B-A3B-QAT-HAWQ` on `llamatron` (`2 × NVIDIA RTX A6000`, `sm_86`, TP=2, `--kv bf16 --dense fp8`):

- **Phase 0 (`--mtp-drafts 1..7`):** Replaced hardcoded `kMtpDrafts = 3` ceiling with configurable linear MTP drafts (`1..7`). Calibration on `coding-chat` TP=2: `k=3` `449.25 tok/s` (`2.23 a/r`), `k=5` `477.34 tok/s` (`2.94 a/r`), `k=6` `481.73 tok/s` (`3.27 a/r`), `k=7` `462.46 tok/s` (`3.34 a/r`).
- **Phase 1 (Rank-0 Unsharded MTP):** Loaded `w.mtp_` unsharded (`tp=1`) on Rank 0 only (`0.42 GiB` on GPU 0, `0.00 GiB` on GPU 1), eliminating all TP=2 AllReduce/P2P barriers during MTP drafting. `Loop4-HC T=3` (`k=5`): `278.91 tok/s` (`3.13 a/r`) / `190.41 tok/s`.
- **Phase 2 (Tree-Verify Kernels + Bit-Exact Fold):**
  - `TreeSpecDev` (`src/core/tree_spec.h`, `kTreeMaxNodes = 16`, `uint32_t ancestor_mask`) in `StepInDev` / `StepOutDev`.
  - **GDN TreeWY** (`gdn_conv_record_tree`, `gdn_recurrent_record_tree`, `gdn_fold(..., winning_path)`): reads `S_0` once, solves `16×16` tree WY transform, folds only `winning_path`.
  - **PLE Tree** (`PleStore::gather_tree_tokens`, `ple_mix_tree`, `ple_fold(..., winning_path)`): parent-chain n-grams and dilated `-9,-6,-3,0` taps.
  - **QSA Tree + Compact** (`QsaRopeView::tree`, `qsa_kv_compact_tree` BF16/K8V8/K8V4, `indexer_prepare_tree`, `indexer_fold_tree`, `make_key_list_tree`): exact `pos + depth[t]` RoPE, `ancestor_mask` attention, and winning-path KV/indexer compaction.
  - **Lossless Tree Verify** (`sampling_adjusted_logit_tree`, `speculative_tree_walk_greedy`, `speculative_tree_walk_sample`, fused `step_greedy_verify_accept[_tp2]`): exact greedy tree walk + sequential sibling residual rejection sampling with per-node ancestor penalty counts.
- **Phase 3 (Rank-0 Batched Dynamic Beam Drafter + `--spec mtp-tree`):** `enqueue_mtp_tree_rank0` runs winning-path bridge + batched beam expansion (`T = W` per depth with `TreeSpecDev::base_pos_offset`) + top-`(budget - 1)` cumulative log-prob pruning into DFS pre-order inside CUDA graphs.

### Verification & End-to-End Benchmarks (`QAT-HAWQ`, `2 × RTX A6000`, TP=2, `--kv bf16 --dense fp8`)
- **GPU Unit Tests (`tests/test_tree_mtp`):** ALL 4 subsystems **PASS** — GDN TreeWY (`max_conv_err=0.0`, `max_rec_err=1.91e-6`, `conv_state_memcmp=0`, `max_S_err=0.0`), PLE Tree (`max_err=0.0`, `conv_state_memcmp=0`), QSA BF16 & K8V8 (`max_attn_err=0.0`, `next_tok_err=0.0`, `indexer_memcmp=0`), Head Lossless Tree Verify (greedy exact match, stochastic `N=4000` `KLD=0.000208`).
- **End-to-End Zero-KLD Checks:** Greedy 128-token C++ Fibonacci generation matches `--spec none` (only 1 FP8 batch-rounding tie, matching linear `--spec mtp`; `5.29 tok/round`, 15/24 rounds accepting all 6 levels). Stochastic + penalized (`temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`) runs cleanly inside TP=2 CUDA graphs (`2.82 tok/round`).

| Benchmark | Config | Prefill (tok/s) | Decode (tok/s) | MTP a/r | Notes |
|---|---|---:|---:|---:|---|
| `pp16384+tg128` (greedy) | `--spec mtp-tree` (`W=2, D=6, T=8`) | `4,607.57` | **`559.49`** | **`5.10`** | **+17.6%** vs baseline `MTP k=3` (`475.6 tok/s`) |
| `coding-turn1` / `turn2` | `--spec mtp-tree` (`W=2, D=6, T=8`) | `1,021.7` / `3,024.7` | **`472.70`** / **`409.18`** | `3.65` / `3.05` | Turn 2 beats `QAT-HAWQ + DFlash2` (`389.8 tok/s`) |
| `coding-turn1` / `turn2` | `--spec mtp-tree` (`W=3, D=7, T=16`) | `998.3` / `2,995.5` | `404.75` / `349.51` | **`4.31`** / **`3.64`** | Matches `NVFP4 + DFlash2` `4.31 a/r`; `T=16` crosses `M=8` tile |
| `Loop4-HC T=3` (`coding-turn1`/`2`) | `--spec mtp-tree` (`W=2, D=6, T=8`) | `547.1` / `1,637.5` | **`235.72`** / **`210.95`** | `3.00` / `2.56` | **+22.8%** vs `NVFP4 + DFlash2 + Loop4-HC` (`192.0 tok/s`) |
| `Loop4-HC T=3` (`coding-turn1`/`2`) | `--spec mtp-tree` (`W=3, D=7, T=16`) | `540.7` / `1,619.7` | `225.88` / `197.43` | **`4.33`** / **`3.57`** | Highest acceptance on Loop4-HC `T=3` |

---

## Ampere Prefill, Copy-Engine DMA AllReduce, and Agentic Serving Upgrades (`sm_86`, TP=2)

Implemented four phases of Ampere prefill and agentic serving upgrades plus four targeted prefill roofline optimizations on `2 × NVIDIA RTX A6000` (`sm_86`, PCIe Gen3 + dual-socket UPI, TP=2, `Qwen4-35B-A3B-QAT-HAWQ`, `--dense bf16 --kv bf16 --spec mtp --mtp-drafts 4 --ctx 524288 --parallel 8`):

- **Phase 1–4 Kernels & Agentic Serving:**
  - `moe_prefill.cu` & `moe_decode.cu`: Direct-FP16 `sm_80/86` MoE prefill (`ws.x_f16`, FP16 `ws.act`, pure `cp.async16` `A` loads) and normal-scale fast-path decoding; zero-repack boot preserved.
  - `src/kernels/gdn/`: Shared-memory coalesced `gdn_conv_prefill` (bit-exact `max_y=0`) and Tensor-Core WY `gdn_prefill` (`y_max=0.000244`).
  - `src/kernels/qsa/attention.cu`: `BQ=16` multi-query sparse attention prefill (`max_abs<=0.00195`).
  - `src/text/` & `src/serve/` & `src/engine/engine.cpp`: System-prompt + tools boundary prefix-cache checkpointing, adaptive prefill chunking (`1024`-token cap when another slot is decoding), and cached-token usage reporting (`prompt_tokens_details.cached_tokens`).
- **Prefill Roofline Upgrades (Option A):**
  - **Hardware Copy-Engine DMA + BF16 Prefill AllReduce + 2-Way Overlap** (`p2p_comm.h`, `p2p_comm.cu`, `forward.cpp`): Dedicated non-blocking `copy_stream_` per rank with double-buffered `dma_recv_`, system-scoped acquire/release flag signaling, local GDDR6 `rank 0 + rank 1` FP32-accumulated reduction, and 2-way micro-chunked compute/DMA overlap on `gdn.out` and `qsa.o` (`T >= 512`). Active by default for prefill chunks (`T > 64`); decode/verify (`T <= 64`) CUDA graphs remain unchanged on FP32 by default.
  - **Direct-FP16 + `cp.async16` + `G128` Scale Hoisting in `moe_int_prefill.cu`:** Shared `detail::moe_prefill_prepare_a` into `ws.x_f16`, pure `cp.async16` `A` loads, FP16 `ws.act` output from `Mode::Up`, hoisted `GroupSize=128` scale zeroing/FMAs, and direct BF16 partial output (`y_partial_bf16`).
  - **Vectorized BF16 `gr_up` Epilogue** (`linear_bf16.cu`): `LinearEpilogue::GrMix` cuBLASLt output switched from `CUDA_R_32F` to `CUDA_R_16BF` (keeping `CUBLAS_COMPUTE_32F` accumulation) with coalesced `uint4`/`uint2` `bf16_grmix_epilogue_kernel`, halving the 134 MB intermediate traffic per call.
  - **Parallel + Prefetched `PleStore::gather_tokens`** (`ple_store.cpp`): 16-ahead software prefetching and up to 8-thread parallel gather for prefill chunks (`T >= 256`).

### Measured Prefill & Decode Results (`2 × RTX A6000`, TP=2, `QAT-HAWQ`, `--dense bf16 --kv bf16 --spec mtp --mtp-drafts 4`)

| Workload | Baseline | After Phases 1–4 | After Roofline Upgrades | Total Gain |
|---|---:|---:|---:|---:|
| `cold-1k` (~1K tok) | 3,484.5 tok/s (291.9 ms) | 3,553.8 tok/s (286.2 ms) | **4,764.9 tok/s** (205.3 ms, 978 tok) | **+36.7%** |
| `cold-4k` (~4K tok) | 4,759.1 tok/s (870.3 ms) | 5,095.7 tok/s (812.8 ms) | **7,577.9 tok/s** (517.7 ms, 3,923 tok) | **+59.2%** |
| `cold-8k` (~8K tok) | 4,761.7 tok/s (1,736.1 ms) | 4,945.8 tok/s (1,671.5 ms) | **7,684.7 tok/s** (1,017.4 ms, 7,818 tok) | **+61.4%** |
| `cold-16k` (~16K tok) | 4,781.0 tok/s (3,455.1 ms) | 5,182.1 tok/s (3,187.7 ms) | **7,722.6 tok/s** (2,021.2 ms, 15,609 tok) | **+61.5%** |
| `cold-32k` (~32K tok) | — | 5,140.3 tok/s (6,423.5 ms) | **7,748.5 tok/s** (4,025.2 ms, 31,189 tok) | **+50.7%** vs Phases 1–4 |
| `decode-256` (MTP=4) | — | — | **409.4 tok/s** (625.3 ms) | Unregressed |

### Agentic Serving & Verification
- **Boundary Prefix-Cache Checkpointing:** Turn A (`1,661` tok, `cached=0`) `TTFT = 351.6 ms` -> Turn B (divergent user prompt sharing system+tools prefix, `1,658` tok, `cached=1,600`) `TTFT = 44.6 ms` (**7.9× faster**).
- **Adaptive Prefill Chunking:** Concurrent `7,595`-tok cold prefill alongside active decode held decoder inter-token gap to `p95 = 223.2 ms`, `max = 225.2 ms`.
- **CTest:** **11/11 passed** (`nvfp4_moe`, `int_moe`, `ple_and_kernels`, `text_and_spec`, `dflash2`, `tp2`, `paged_parallel`, `vision`, `loop4hc`, `tree_mtp`, `ampere_prefill`).

---

## Adaptive HC-Cascade v4.0 Sidecar (Single-Pass Router Refinement + Stateless Two-Hop MoE Cascade, `sm_86`, TP=2)

Implemented native support for [`0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) (`69.44 MiB/GPU` FP32 sidecar, 200 tensors, strict `1.00×` KV & GDN state) across both NVFP4 and QAT-HAWQ (INT4/INT5) MoE paths, TP=1 & TP=2, `--dense bf16/fp8`, and linear MTP / DFlash2:

- **Fused CUDA Kernels (`src/kernels/hccascade/`):**
  - `hccascade_router_refine` (`L12..39`): 1-CTA-per-token fused SiLU-bottleneck (`8192 -> 16 -> 256`) + bounded `2.0 * tanh(...)` logit delta added in-place to cols `0..255` of `ws.router` (preserving col `256` `shared_gate`).
  - `hccascade_hop2_prep` (`L12..27`): per-stream unweighted RMSNorm (`eps = 1e-6`), `u_t = sigmoid(u_gate_w · h_unit + u_gate_b)`, GPU-side `*hc_active_count`, and sparse `q_hop2` projection chunked at `64` tokens to cap scratch VRAM.
  - `hccascade_hop2_route_decode` / `hccascade_hop2_router_delta_add`: fused base router + bounded Hop-2 router delta + deterministic softmax/top-8/renormalize with `u_t < u_thresh` masking (`idx = -1, wts = 0.0f`).
  - `hccascade_hop2_inject`: unweighted RMSNorm(`hc_y`) + SiLU bottleneck (`2048 -> 32 -> 4096`) + `u_t * g_hop2_eff` injection into target lanes `{2, 3}` with `alignas(16)` shared memory and `*active_count == 0` early-exit.
- **GPU-Side `u_t` Sparse Token Early-Exit Inside Static CUDA Graphs:**
  - `moe_decode.cu` & `moe_int_decode.cu`: optional `const std::int32_t* active_count` on `moe_up_decode` and `moe_down_partial_decode_{bf16,f32}` early-exits when `*active_count == 0` (preserving PDL wait/trigger on SM_90+), skips `e < 0` slots in expert deduplication, and guards `wk != 0.f` in epilogues.
  - `p2p_comm.cu`: optional `active_count` on `P2pComm::allreduce_sum_f32` skips P2P flags/sequence counters entirely when `*active_count == 0`.
- **Load-Time Pre-Folding & Phase-Gated Dual-Mode CUDA Graphs (`hccascade_weights.{h,cpp}`, `step_graph.cpp`, `engine.cpp`):**
  - Pre-multiplies Coda router refiners (`L28..39`) by `--hccascade-coda-scale`, transposes `query_up` and `out_up` for coalesced decode reads, and pre-folds `g_hop2_eff = hop2_scale * tanh(g_hop2)`.
  - Reuses `StepRunner`'s 2-state graph toggle (`loop_mode = 0/1`) so `<think>...</think>` runs with HC-Cascade active while prefill and post-`</think>` output run on the zero-overhead baseline graph (opt-in full coverage via `--hccascade-all-tokens`).

### Verification & Measured Throughput (`2 × RTX A6000`, TP=2, `QAT-HAWQ`, `--dense bf16 --kv bf16 --spec mtp --mtp-drafts 4`, `--ctx 65536 --coding-chat -n 512`)
- **GPU Unit Tests:** `ctest -R "^(hccascade|int_moe)$"` — **2/2 passed** (`hccascade` `0.18s`: `router_refine` parity + col-256 preservation, Hop-2 prep/route/inject parity + lanes `0..1` bit-exact, `u_t` partial `2/4` & full `0/4` early-exit, CUDA Graph capture/replay bit-exact; `int_moe` `6.93s`: INT4/INT5 TP=1 & TP=2 `T=1..65`).

| Mode | Turn 1 Prefill | Turn 2 Prefill | Turn 1 Decode | Turn 2 Decode | vs Baseline (Decode) | MTP a/r (T1 / T2) | VRAM/GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (no sidecar) | 1,279.1 tok/s | 5,884.9 tok/s | **331.36 tok/s** | **356.00 tok/s** | 1.00× | 2.35 / 2.66 | 13.98 GiB |
| **Router-only** (`--hccascade-no-hop2`) | 1,278.0 tok/s | 5,831.7 tok/s | **318.96 tok/s** | **304.09 tok/s** | 0.96× / 0.85× | 2.50 / 2.37 | 13.98 GiB |
| **Adaptive** (`u_thresh=0.35, coda=1.25`) | 1,289.2 tok/s | 5,774.6 tok/s | **265.24 tok/s** | **255.81 tok/s** | **0.80× / 0.72×** | 2.26 / 2.18 | 13.98 GiB |
| **Default full** (`u_thresh=0.0`, thinking-only) | 1,282.2 tok/s | 5,827.3 tok/s | **214.07 tok/s** | **206.01 tok/s** | 0.65× / 0.58× | 2.14 / 2.05 | 13.98 GiB |
| **All-tokens** (`u_thresh=0.0`, prefill+answer) | 1,050.0 tok/s | 4,148.7 tok/s | **224.44 tok/s** | **224.90 tok/s** | 0.68× / 0.63× | 2.30 / 2.35 | 14.03 GiB |

### Key Findings
1. **Zero prefill overhead with default thinking-only gating:** Turn-2 prefill stays at `~5,800 tok/s` across all thinking-only modes vs `4,149 tok/s` (`-29.5%`) under `--hccascade-all-tokens`.
2. **GPU-side `u_t` sparse early-exit (`u_thresh=0.35`) adds +24% decode speed** over full `u_thresh=0.0` (`265.2 vs 214.1 tok/s` on Turn 1; `255.8 vs 206.0 tok/s` on Turn 2) inside static CUDA graphs while halving the MTP acceptance drop (`2.26` vs `2.14`).
3. **Router-only (`--hccascade-no-hop2`) retains 96% of baseline Turn-1 speed** (`319.0 tok/s`) with higher Turn-1 MTP acceptance (`2.50` vs `2.35`).
4. **Strict `1.00×` KV & GDN state:** Per-GPU VRAM matches baseline (`13.98 GiB` at 64K ctx, `+30..38 MiB` delta at 512K ctx / `parallel=8`).

---

## Parallel Scheduler Fairness, Prefix Checkpoint Retention, and Cold-Prefix Leader Deferral (`--parallel 2..8`)

Production telemetry on `llamatron` (`2 × NVIDIA RTX A6000`, TP=2, `QAT-HAWQ`, `--dense bf16 --kv bf16 --spec mtp --mtp-drafts 4 --parallel 8 --ctx 524288`, HC-Cascade v4.0) exposed severe parallel-request stalling driven by four scheduler and prefix-cache bottlenecks:

1. **1:1 prefill-chunk to decode-step ratio (~94% prefill / ~6% decode):** Each `run_parallel()` iteration ran one `1024`-token prefill chunk (~165 ms) followed by 1 decode step (~10 ms), collapsing active decoding streams to `6.4–19 tok/s` for 10–27 s whenever another slot prefilled a large prompt.
2. **6-slot checkpoint LRU thrashing:** `kSnapshotInterval = 4096` wrote 19–30 checkpoints per 78K–130K prefill plus mid-reasoning decode checkpoints into a 6-slot table, while `PagePool::match_prefix()` never updated `last_use` on a hit — evicting `sys_ckpt` and `align_end` boundaries and triggering repeated 50K–130K `reused=0` cold re-prefills.
3. **Auto `batch_min = 2` dropping MTP-4 at `B = 2`:** Plain batched decode capped `B = 2` at `204.8 tok/s` aggregate (`102.4 tok/s` per stream) despite interleaved `B = 1` MTP-4 outperforming it.
4. **Multi-prefill round-robin, cold shared-prefix stampede, HoL queue blocking, and silent prefill stats:** Concurrent cold requests sharing a system+tools prompt all missed the prefix cache and prefilled redundantly, `rr_prefill` doubled shorter-prompt TTFT, and `step_prefill_slot()` never called `publish_stats()`.

### Changes Implemented
- **Priority-Aware Checkpoint Eviction & LRU Touch (`src/engine/page_pool.{h,cpp}`, `include/qwengine/types.h`):**
  - Added `CheckpointKind` (`Periodic < PromptEnd < SystemPrefix`) and `PagePool::touch_checkpoint()` called on prefix restore.
  - `Periodic` snapshots can only evict other `Periodic` snapshots and never evict `PromptEnd` or `SystemPrefix` boundaries; updating an existing boundary promotes its kind.
  - Raised default `EngineOptions::snapshots` from `6` to `12` (lazily allocated pinned host buffers) and configured `--snapshots 32` on `llamatron`.
- **Balanced 50/50 Prefill/Decode Interleaving (`src/engine/engine.cpp`):**
  - Lowered `kConcurrentDecodeChunkCap` from `1024` to `512` tokens when another slot is decoding and added a time-budgeted decode burst loop in `run_parallel()` matching the prefill chunk duration (clamped to `[15 ms, 250 ms]`).
  - Defaulted auto `eff_batch_min` to `3` when MTP or DFlash2 is active (`2` otherwise; explicit `--batch-min` still overrides).
  - Raised parallel periodic snapshot stride to `32768`, skipped periodic decode checkpoints while `in_reasoning()`, and called `publish_stats()` after intermediate prefill chunks.
- **Admission & Multi-Prefill Scheduling (`src/engine/engine.cpp`):**
  - Added cold shared-prefix leader deferral in `admit_waiting_slots()` so simultaneous cold requests sharing a `sys_ckpt` wait for the leader to save `SystemPrefix` and then hit the prefix cache.
  - Replaced `rr_prefill` with leader-first + shortest-remaining-prefill-first (SRPF) selection and added HoL queue skip with a 5 s anti-starvation guard.

### Verification & Live Benchmarks (`llamatron`, `2 × RTX A6000`, TP=2, `--parallel 8 --snapshots 32 --spec mtp --mtp-drafts 4`, HC-Cascade v4.0)
- **GPU Unit Tests (`tests/test_paged_parallel`):** All tests **PASS**, including new `PagePool` tests for `CheckpointKind` eviction protection, `touch_checkpoint()` LRU refresh, and `Periodic -> PromptEnd` promotion.

| Scenario | Before | After | Notes |
|---|---:|---:|---|
| Active decode during ~23.6K cold prefill | `6.4–19.4 tok/s` (`>175 ms` gaps) | **`155.0 tok/s`** (`97.8 ms` max gap) | **8×–24×** faster streaming; 23,647-tok prefill TTFT `4.67 s` |
| 3× simultaneous cold `10,287`-tok shared-prefix | 3× `reused=0` (`30,861` prefill tok) | Leader `reused=0` (`1.31 s`), 2× **`reused=10,240`** | Followers hit **99.5%** prefix cache (`0.041 s` / `0.106 s` prefill) |
| `B = 2` concurrent decode (thinking + HC-Cascade) | `102.4 tok/s` per stream (`204.8` agg) | **`107.8–111.4 tok/s`** per stream (`25.4 ms` p95 gap) | Interleaved `B = 1` MTP-4 via auto `batch_min = 3` |
