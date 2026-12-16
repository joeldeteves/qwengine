# qwengine

A C++20 / CUDA inference engine for **Qwen4-35B-A3B** ([`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated), [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), or [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4); companion imatrix GGUFs at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)) on single or dual (TP=2) **NVIDIA Blackwell** (`sm_120a`, e.g. RTX 5090) or **NVIDIA Ampere** (`sm_80` / `sm_86`, e.g. A100, RTX A6000, A40, RTX 3090) GPUs and system RAM.

Loads Hugging Face safetensors checkpoints directly with zero offline pack conversion, keeps all 40 layers of NVFP4 routed experts + FP8-row dense weights + optional **DFlash2** block-diffusion drafter (or built-in MTP draft layer) in VRAM (~21 GiB), and serves the 20.5 GB FP8-E4M3 per-layer n-gram embedding (PLE) table directly from `mmap`'d host RAM.

## Highlights

- **Direct Hugging Face safetensors loading**: ~4.0 s cold load on RTX 5090 (~8–9 s on RTX A6000) with no repack step, keeping `embed_tokens` in VRAM when `>= 4 GiB` headroom is available.
- **Blackwell + Ampere support (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_120a`)**: Preserves native Blackwell PTX (`cvt.rn.bf16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, SM_90+ PDL, and Thread Block Clusters) on `sm_120a` while providing exact branchless FP16-product NVFP4/FP8 codecs and automatic SM_90+ fallbacks for Ampere (`sm_80`/`sm_86`) GPUs.
- **Native DFlash2 block-diffusion speculative decoding (`--dflash-dir`)**: 5-layer parallel 7-token drafter (`block_size = 8`) with 10 MiB sliding-window KV ring (`window = 2048`), dynamic 2-tap grouped convolutions, B=8 shared-KV split-K attention, Tensor Core SwiGLU MLP, lazy rank-256 candidate selector, and an L2-resident 32K draft head + per-sequence 512-token supplement (default on; opt out with `--dflash-full-head`). Replaces MTP when enabled, using **0.44 GiB less VRAM** at 256K context (`23.85 GiB` total).
- **Loop4-HC v3.0 zero-LoRA looped-transformer sidecar (`--loop4hc-sidecar`)**: Supports [0xBakeer's Loop4-HC v3.0](https://huggingface.co/collections/0xBakeer/loop4-hc-v30-qwen4-35b-a3b) sidecar, running `1..4` recurrent core passes across layers `12..28` (`64.82 MiB` FP32 sidecar) with coalesced multi-token FP32/TF32 bridge kernels, `--loop4hc-prompt-split` (`T_prompt=1 -> T_gen=N`), and `--loop4hc-thinking-only` (full `T=3` looped reasoning inside `<think>...</think>`, fast single-pass `T=1` output after `</think>` with lazy multi-turn core-state fork sync). Reaches **518.8 tok/s** on `coding-turn1`, **672–674 tok/s** on math reasoning, and **1,014–1,052 tok/s** on verbatim code edits on dual RTX A6000 TP=2.
- **Adaptive HC-Cascade v4.0 single-pass sidecar (`--hccascade-sidecar`)**: Native support for [0xBakeer's HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) (`69.44 MiB` FP32 sidecar, strict `1.00×` KV & GDN state), combining 28-layer four-stream router refinement (`L12..39`) with a 16-layer stateless two-hop MoE cascade (`L12..27`), phase-gated dual-mode CUDA graphs (thinking-only by default, zero prefill/answer overhead), load-time Coda scaling (`--hccascade-coda-scale`), and GPU-side `u_t` sparse token early-exit (`--hccascade-u-thresh`) inside static CUDA graphs. Reaches **265.2 / 255.8 tok/s** (adaptive `u_thresh=0.35`, **+24%** over full `u_thresh=0.0`) and **319.0 / 304.1 tok/s** (router-only) on dual RTX A6000 TP=2 (`QAT-HAWQ`, `dense=bf16`, `kv=bf16`, linear MTP 4 drafts).
- **100% GPU-resident NVFP4 MoE**: All 40 layers × 256 routed experts (top-8 softmax routing, `H=2048`, `I=512`) stay in VRAM (`16.88 GiB`), decoded with native Blackwell PTX on `sm_120a` or branchless FP16-product unpack on Ampere (`sm_80`/`sm_86`), with single-read expert deduplication across `T = 1..16` (paired 8-token MMA tiles for `T = 9..16`).
- **FP8-row dense weights & L2-resident draft head**: Dense linear projections quantized BF16 → FP8-E4M3 row-scaled on GPU at startup (`2.20 GiB` VRAM; `--dense bf16` validation mode available), plus a 32,768-row (64 MiB) L2-resident draft head.
- **RAM/mmap FP8 PLE n-gram table**: 128-shard `160M × 128` FP8-E4M3 table (`19.07 GiB`) `mmap`'d directly from the safetensors shards and gathered into pinned device-mapped staging (`2 KiB/token`).
- **Long context on single GPUs**: Fits **256K context** (`k8v8`) in **23.85 GiB** VRAM on 32 GB GPUs, and full **1M context (`--ctx 1048576`)** on 48 GB Ampere GPUs (`~33.3 GiB` total VRAM with `--kv k8v8`, or `~43.2 GiB` with unquantized `--kv bf16`).
- **Single-process Tensor Parallelism (`--tp 2 --devices 0,1`)**: Shards MoE experts, GDN heads, QSA heads + KV cache, DFlash2 drafter + 32K/48K draft head, and `lm_head` across two P2P-capable GPUs inside one process (zero NCCL / MPI dependency) using single-flag posted-write (push) P2P AllReduce (register-cached up to `T = 16`), distributed logit argmax/top-20 reduction, and dual-GPU CUDA Graphs (`T = 1..16`). Cuts per-GPU VRAM nearly in half (`~11.6 GiB/GPU` at 8K ctx with DFlash2; `~14.9 GiB/GPU` at 512K ctx) while reaching **616.7 tok/s** on `coding-turn1` greedy (**+40.3%** over initial TP=2) and **440.5 tok/s** in full `--dense bf16 --kv bf16`.
- **Unified Paged KV Pool & Concurrent Batched Decode (`--parallel 1..8`)**: Unified 64-token physical KV + indexer page pool with hash-keyed refcounted prefix page sharing (APC) and coupled recurrent checkpoints. Preserves full single-request `--ctx` capacity and full **DFlash2/MTP** CUDA-Graph speed at `B = 1` while automatically switching to **true batched decode CUDA Graphs** for `B = 2..8` across both TP=1 and TP=2 (up to **1,215.8 tok/s** aggregate at `B = 8` in `qwengine-profile` on dual RTX A6000 TP=2).
- **CUDA-graphed decode & verify (`T = 1..16`)**: Cost-model speculation over DFlash2 (`--dflash-hops 1` default = 7 drafts; optional `2` = 14 drafts) / MTP (up to 3 drafts) and wide prompt lookup (up to 15 drafts, `T = 16` verify with `T > 8` MMA-tile latency modeling), with 100% bit-exact greedy parity and zero-overhead warp-bitonic top-20 exact speculative sampling.
- **Native Image & Video Vision (`model.visual.*`)**: Loads all 333 BF16 ViT weights (`851.8 MiB`, 27 blocks, 2D axial RoPE, bilinear `pos_embed`, spatial `2×2` merger) directly from the existing Qwen4 safetensors checkpoint with zero conversion. Supports 3D interleaved M-RoPE across QSA, indexer, and DFlash2, inline base64 images & video frame arrays, encoded video containers (`.mp4`/`.webm`/`.mkv` via `ffmpeg`/`ffprobe`), opt-in SSRF-guarded remote URLs (`--allow-remote-media`), anti-injection token expansion, and SHA-256 content-hashed multimodal APC prefix caching.
- **OpenAI-compatible HTTP server (`qwengine-serve`)**: Streaming multimodal `/v1/chat/completions` (text, `image_url`/`image`, `video_url`/`video`), `/v1/models`, `/health`, reasoning splitting (`xhigh` / `high` / `low` / `off`), thinking-budget control, XML tool-call parsing, and multi-turn KV/state prefix snapshots.

## Measured Performance

### NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GB)

Measured on NVIDIA GeForce RTX 5090 (`sm_120a`, CUDA 13.4) with `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`, `--kv k8v8`, `--dense fp8`, `--prefill-chunk 4096`:

| Workload | `--spec none` | `--spec auto` (MTP) | `--spec auto` / `dflash` (DFlash2) | DFlash2 Acceptance |
|---|---:|---:|---:|---|
| `coding-turn1` (greedy) | 395.8 tok/s | 765.8 tok/s | **1,144.6 tok/s** (`auto`) | 4.57 a/r (`5.57 tok/rd`) |
| `coding-turn2` (greedy) | 402.4 tok/s | 624.8 tok/s | **694.7 tok/s** (`auto`) | 2.46 a/r (`3.46 tok/rd`) |
| `coding-turn1` (`--sample`) | 330.2 tok/s | — | **882.2 tok/s** (`dflash`, peak 1,032) | 3.34 a/r (`4.34 tok/rd`) |
| `coding-turn2` (`--sample`) | 353.6 tok/s | — | **590.9 tok/s** (`dflash`) | 1.96 a/r (`2.96 tok/rd`) |
| `pp1024+tg256` | 402.4 tok/s | 661.3 tok/s | **1,174.3 tok/s** (`auto`, 11,781 pp) | 5.21 DF / 5.28 lkp |
| `pp4096+tg256` | 381.3 tok/s | 655.5 tok/s | **1,274.4 tok/s** (`auto`, 13,650 pp) | 5.43 DF / 6.54 lkp |
| `pp16384+tg256` | — | 1,453.0 tok/s | **1,434.2 tok/s** (`auto`, 13,321 pp) | 6.76 lkp |
| `pp32768+tg256` | 364.6 tok/s | 1,346.0 tok/s | **1,448.7 tok/s** (`auto`, 13,179 pp) | 7.00 lkp |

- CUDA-graph step latency (`qwengine-profile`): **3,080 us** (`T=1`), **3,697 us** (`T=4 verify+DFlash2`), **4,543 us** (`T=8 verify+DFlash2`, down from `5,276 us` initial integration).
- Cold startup time: **4.1–4.3 s** (including `0.14 s` DFlash2 load from page cache / NVMe).
- VRAM usage (DFlash2): **21.19–21.45 GiB** at 8K–33K ctx, **23.85 GiB** at 256K ctx (`k8v8`, `prefill-chunk 4096`, VRAM-resident `embed_tokens`).

### NVIDIA RTX A6000 (Ampere `sm_86`, 48 GB)

Measured on a single NVIDIA RTX A6000 (`sm_86`, CUDA 13.2) with `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`, `--kv k8v8`, `--dense fp8`, `--prefill-chunk 4096`:

| Workload | `--spec none` | `--spec auto` (MTP) | `--spec auto` (DFlash2) | DFlash2 Acceptance |
|---|---:|---:|---:|---|
| `coding-turn1` (greedy) | 145.0 tok/s | 261.3 tok/s | **343.5 tok/s** | 3.44 a/r (`4.44 tok/rd`) |
| `coding-turn2` (greedy) | 144.7 tok/s | 252.9 tok/s | **311.7 tok/s** | 3.12 a/r (`4.12 tok/rd`) |
| `pp1024+tg256` | 146.2 tok/s (`4,868 pp`) | 205.0 tok/s | **199.2 tok/s** (`4,704 pp`) | 1.41 DF / 5.75 lkp |
| `pp4096+tg256` | 142.5 tok/s (`5,332 pp`) | 257.8 tok/s | **527.6 tok/s** (`5,177 pp`) | 6.53 lkp |
| `pp16384+tg256` | 141.2 tok/s (`5,133 pp`) | 243.3 tok/s | **540.7 tok/s** (`4,997 pp`) | 2.00 DF / 6.67 lkp |

- CUDA-graph step latency (`qwengine-profile`): **7,663 us** (`T=1`, `130.5 tok/s`), **9,373 us** (`T=4 verify+DFlash2`), **11,617 us** (`T=8 verify+DFlash2`).
- Cold startup time: **~8.9–9.4 s** (including `0.35 s` DFlash2 load from RAM-cached safetensors).
- VRAM usage (DFlash2, `prefill-chunk 4096`, VRAM-resident `embed_tokens`):
  - **~21.2 GiB** at short context (`8K–32K`, `k8v8`)
  - **~33.3 GiB** (`34,098 MiB` total process VRAM) at **1M context** (`--ctx 1048576 --kv k8v8`, `10.79 GiB` KV/state)
  - **~43.2 GiB** at **1M context** with unquantized BF16 KV (`--ctx 1048576 --kv bf16`, `20.71 GiB` KV/state)

### Dual NVIDIA RTX A6000 (TP=2 over PCIe, `sm_86`, 2× 48 GB)

Measured on dual PCIe RTX A6000 (`--tp 2 --devices 0,1`, `--ctx 32768`, `--prefill-chunk 4096`, no NVLink) with `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (see [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md) for the full 7-iteration breakdown):

| Workload | Config | TP=2 (2× A6000) | Notes |
|---|---|---:|---|
| `pp1024+tg256` (`--spec none`) | `dense=fp8, kv=k8v8` | **204.6 tok/s** | `+9.4%` vs initial TP=2 (`187.0 tok/s`) |
| `coding-turn1` greedy (DFlash2) | `dense=fp8, kv=k8v8` | **616.7 tok/s** | `4.02 a/r` · `+40.3%` vs initial TP=2 (`439.6 tok/s`) |
| `coding-turn2` greedy (DFlash2) | `dense=fp8, kv=k8v8` | **440.8 tok/s** | `2.64 a/r` · `+34.3%` vs initial TP=2 (`328.3 tok/s`) |
| `coding-turn1` sampled (DFlash2) | `dense=fp8, kv=k8v8` | **426.1 tok/s** | `--sample` |
| `coding-turn2` sampled (DFlash2) | `dense=fp8, kv=k8v8` | **378.1 tok/s** | `+49.1%` vs initial TP=2 (`253.7 tok/s`) |
| `coding-turn1` greedy (DFlash2) | `dense=fp8, kv=bf16` | **577.7 tok/s** | Zero KV quantization error (`3.83 a/r`) |
| `coding-turn1` greedy (DFlash2) | `dense=bf16, kv=bf16` | **440.5 tok/s** | Full BF16 dense + KV (`3.74 a/r`) |
| `coding-turn2` greedy (DFlash2) | `dense=bf16, kv=bf16` | **329.4 tok/s** | Full BF16 dense + KV (`2.52 a/r`) |

- CUDA-graph step latency (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8`, DFlash2): **5,565 us** (`T=1`), **6,828 us** (`T=4`), **7,037 us** (`T=5`, `T=4→5` cliff eliminated), **7,554 us** (`T=8`, down from `9,950 us`, **-24.1%**).
- Batched decode CUDA-graph step throughput (`qwengine-profile --tp 2 --pos 1024 --ctx 32768 --kv k8v8 --parallel 8`): **384.2 agg tok/s** at `B=2` (`192.1 tok/s/user`), **701.2 agg tok/s** at `B=4` (`175.3 tok/s/user`), **1,215.8 agg tok/s** at `B=8` (`152.0 tok/s/user`, `6.58 ms/step`).
- Per-GPU VRAM at **512K context** (`--ctx 524288 --kv k8v8`): **~13.9–15.0 GiB/GPU** (with MTP or DFlash2), leaving >32 GiB/GPU free on 48 GB GPUs.

#### Concurrent Continuous Batching (`--parallel 8 --ctx 524288 --kv k8v8`, Dual RTX A6000 TP=2, DFlash2)

Measured streaming 256 output tokens per request (`temperature = 0.7`) with a shared system prompt (`APC` prefix page reuse):

| Concurrency (`B`) | Decode Mode | Aggregate Throughput | Per-User Throughput | Avg TTFT |
|---:|---|---:|---:|---:|
| `B = 1` | DFlash2 CUDA Graph | **190.1 tok/s** | 190.1 tok/s | 44.7 ms |
| `B = 2` | Batched Decode Graph | **300.3 tok/s** | 150.2 tok/s | 75.2 ms |
| `B = 4` | Batched Decode Graph | **468.5 tok/s** | 117.1 tok/s | 133.2 ms |
| `B = 8` | Batched Decode Graph | **629.6 tok/s** | 78.7 tok/s | 245.9 ms |

- Unified paged KV pool keeps total KV VRAM identical to `--parallel 1` (one active request can still consume the full `--ctx`); per-slot recurrent/ring state adds only **~40 MiB/GPU per slot** (`~+140 MiB/GPU` at `--parallel 4`, `~+290 MiB/GPU` at `--parallel 8`).
- On high-acceptance greedy/structured prompts, single-slot `B = 1` DFlash2 on dual RTX A6000 TP=2 reaches **420–580 tok/s** (and **438.4 tok/s** on `coding-turn1`); open-ended sampled prose (`temperature = 0.7`) runs ~190 tok/s at `B = 1` and scales to **629.6 tok/s** aggregate at `B = 8`.

#### Loop4-HC v3.0 (`T=3` Core Passes) + DFlash2 + `T=16` Lookup (Dual RTX A6000 TP=2)

Measured on dual PCIe RTX A6000 (`--tp 2 --devices 0,1`, `dense=fp8`, DFlash2 `--dflash-hops 1`, `--loop4hc-passes 3 --loop4hc-prompt-split`):

| Workload | Baseline (`T=3` prompt-split) | Optimized (`--loop4hc-thinking-only` + `T=16` lookup) | Notes |
|---|---:|---:|---|
| `coding-turn1` (`parallel=1`, `-n 1536`, `k8v8`) | 278.5 tok/s | **518.8 tok/s** | `+86.3%` (`283.2 tok/s` full `T=3`) |
| `coding-turn2` (`parallel=1`, `-n 1536`, `k8v8`) | 210.7 tok/s | **411.2 tok/s** | `+95.1%` (`219.9 tok/s` full `T=3`) |
| `coding-turn1 / turn2` (`parallel=4`, `-n 512`, `k8v8`) | — | **495.8 / 488.2 tok/s** | `12.75 GiB/GPU` VRAM (`ctx=32768`) |
| Math reasoning (greedy, exact `n=23`) | — | **672–674 tok/s** (CLI) / **632.3 tok/s** (HTTP `kv=bf16`) | `5.91 tok/round` |
| Verbatim code-edit (`T=16` `PromptLookup`) | 850.0 tok/s (`T=8` cap) | **1,014.4 tok/s** (CLI) / **1,051.8 tok/s** (HTTP decode) | `14.0 tok/round`, `+19.3%` over `T=8` |
| Live 4-way concurrent HTTP (`parallel=8`, `kv=bf16`, `256K` ctx) | — | **554.8 tok/s** aggregate | `139–142 tok/s/user` (`active=4`) |

- Full `T=3` Loop4-HC CUDA-graph verify latency (`qwengine-profile --tp 2`, DFlash2 `hops=1`): **9,536 us** (`T=1`), **13,623–13,769 us** (`T=8`, down from `15,041 us`, `-9.4%`), **17,703 us** (`T=12`), **19,550 us** (`T=16`).
- `--loop4hc-thinking-only` runs full `T=3` looped reasoning inside `<think>...</think>` and switches to `T=1` single-pass output after `</think>` with dual-mode CUDA graphs and lazy multi-turn core-state fork sync (`loop4hc_synced_pos_`).

#### Adaptive HC-Cascade v4.0 + Linear MTP (Dual RTX A6000 TP=2)

Measured on dual PCIe RTX A6000 (`--tp 2 --devices 0,1`, `cyankiwi/Qwen4-35B-A3B-QAT-HAWQ`, `--spec mtp --mtp-drafts 4 --dense bf16 --kv bf16 --ctx 65536 --coding-chat -n 512`):

| Mode | Turn 1 / Turn 2 Prefill | Turn 1 / Turn 2 Decode | vs Baseline (Decode) | MTP a/r (T1 / T2) |
|---|---:|---:|---:|---:|
| **Baseline** (no sidecar) | 1,279 / 5,885 tok/s | **331.4 / 356.0 tok/s** | 1.00× | 2.35 / 2.66 |
| **Router-only** (`--hccascade-no-hop2`) | 1,278 / 5,832 tok/s | **319.0 / 304.1 tok/s** | 0.96× / 0.85× | 2.50 / 2.37 |
| **Adaptive** (`--hccascade-u-thresh 0.35 --hccascade-coda-scale 1.25`) | 1,289 / 5,775 tok/s | **265.2 / 255.8 tok/s** | **0.80× / 0.72×** | 2.26 / 2.18 |
| **Default full** (`u_thresh=0.0`, thinking-only) | 1,282 / 5,827 tok/s | **214.1 / 206.0 tok/s** | 0.65× / 0.58× | 2.14 / 2.05 |
| **All-tokens** (`--hccascade-all-tokens`, `u_thresh=0.0`) | 1,050 / 4,149 tok/s | **224.4 / 224.9 tok/s** | 0.68× / 0.63× | 2.30 / 2.35 |

- Strict `1.00×` KV & GDN state (`13.98 GiB/GPU` reported in all thinking-only modes, identical to baseline; `69.44 MiB/GPU` FP32 sidecar).
- Thinking-only phase gating keeps prefill at `1.00×` (`~5,800 tok/s`), while GPU-side `u_t` sparse early-exit (`u_thresh=0.35`) recovers **+24% decode throughput** over full `u_thresh=0.0` inside static CUDA graphs.

## Requirements

- **GPU (one of):**
  - NVIDIA Blackwell (`sm_120a`, e.g. RTX 5090, >= 32 GB VRAM, driver >= 580)
  - NVIDIA Ampere (`sm_80` e.g. A100 40/80 GB, or `sm_86` e.g. RTX A6000 48 GB, A40 48 GB, RTX 3090 24 GB)
  - Ada (`sm_89`) and Hopper (`sm_90a`) targets are also accepted by `CMAKE_CUDA_ARCHITECTURES`
- **VRAM sizing:**
  - **24 GB (e.g. RTX 3090):** Fits model + DFlash2 (`~21.2 GiB` with `embed_tokens` automatically offloaded to host RAM when headroom `< 4 GiB`, leaving room for short-to-medium contexts with `--kv k8v8`).
  - **32 GB (e.g. RTX 5090):** Fits full **256K context** (`k8v8`) with `embed_tokens` in VRAM (`23.85 GiB`).
  - **48 GB+ (e.g. RTX A6000, A40, A100 80 GB):** Fits full **1M context** (`--ctx 1048576`) in either `--kv k8v8` (`~33.3 GiB`) or `--kv bf16` (`~43.2 GiB`).
- **System RAM:** `>= 32 GB` (64 GB+ recommended so the `19.07 GiB` `mmap`'d PLE table stays hot in the Linux page cache; SSD paging will heavily bottleneck decode).
- **Toolchain:** Linux x86_64, `git`, `curl`, `libcurl` dev headers (optional, required for `--allow-remote-media`), CMake >= 3.28, Ninja, C++20 compiler, CUDA Toolkit (12.8+ / 13.x; `nvcc` supporting your target arch).
- **Optional runtime tool:** `ffmpeg` and `ffprobe` on `PATH` for decoding encoded video containers (`.mp4`, `.webm`, `.mkv`) sent via `video_url`; still images (PNG/JPEG/BMP/GIF) and video frame arrays require no external tools.

## Quick Install (RTX 5090 / `sm_120a`, Linux x86_64)

For RTX 5090 (`sm_120a`), the upstream installer pulls a private CUDA 13.4 toolkit via `uv`, builds `qwengine`, installs the P0 NVIDIA profile, and downloads & SHA-256-verifies `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` (`46.1 GB`):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

In the menu:
1. Choose **1** to install software, build `qwengine`, and download the model (set `QWENGINE_MODEL_DIR=/path/to/existing` beforehand to reuse an existing download).
2. Choose **5** to install the `qwengine` CLI (`~/.local/bin/qwengine`), then manage the server with:
   ```bash
   qwengine start    # starts systemd user unit on http://127.0.0.1:8004/v1 (256K ctx)
   qwengine status   # /health, /v1/models, GPU memory
   qwengine logs -f  # follow server logs
   qwengine stop     # stop and release VRAM
   qwengine update   # pull updates, rebuild, and check model revision
   ```

> **Ampere / non-Blackwell GPUs:** Build manually with the Ampere CMake presets below rather than `get.sh` (which defaults to `sm_120a`).

## Building from Source

### Ampere GPUs (`sm_86` / `sm_80`)

Use the built-in Ampere presets (`ampere-sm86` for RTX A6000 / A40 / RTX 3090, or `ampere-sm80` for A100):

```bash
# RTX A6000 / A40 / RTX 3090 (sm_86)
cmake --preset ampere-sm86
cmake --build --preset ampere-sm86 -j
ctest --preset ampere-sm86
```

```bash
# A100 (sm_80)
cmake --preset ampere-sm80
cmake --build --preset ampere-sm80 -j
ctest --preset ampere-sm80
```

Binaries are written to `./build-sm86/apps/` (or `./build-sm80/apps/`). Pass `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` if `nvcc` is not on your `PATH`.

### Blackwell (`sm_120a`) or Custom Architecture

```bash
# Default Blackwell (sm_120a) release build
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset release -j

# Development build with unit & GPU kernel tests
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build --preset dev -j
ctest --preset dev --output-on-failure

# Custom CUDA architecture (supported: 80, 86, 89, 90, 90a, 100, 100a, 120, 120a)
cmake --preset release -DCMAKE_CUDA_ARCHITECTURES=89 -B build-sm89
cmake --build build-sm89 -j
```

## Download Checkpoints

```bash
# Option A: Abliterated NVFP4 checkpoint (KL divergence < 0.03 vs base)
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated --local-dir /path/to/qwen4-nvfp4

# Option B: RadixArk NVFP4 checkpoint + DFlash2 drafter
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir /path/to/qwen4-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /path/to/qwen4-dflash2
```

You can also run the original non-abliterated Hessian-calibrated NVFP4 quantization by **Integral Inference** directly: [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).

### Choosing an NVFP4 Checkpoint (`qwengine` Runs W4A16, Not W4A4)

`qwengine` executes routed MoE experts in **W4A16** (`src/model/weights.cpp`, `src/kernels/moe/moe_decode.cu`): it loads `weight`, `weight_scale`, and `weight_scale_2`, dequantizes NVFP4 weights on the fly, and multiplies against full **BF16/FP16 activations**. Static per-tensor `input_scale` tensors are never loaded.

Because of this, online **W4A4** Blackwell benchmarks (SGLang/vLLM) do not map 1:1 to `qwengine` quality:
- **No W4A4 activation-clipping penalty:** `Integral-Inference/Qwen4-35B-A3B-NVFP4` has 10–22% tighter static `input_scale` values than `RadixArk/Qwen4-35B-A3B-NVFP4`, which penalizes Integral in W4A4 benchmarks (Integral's own card reports next-token agreement dropping from `89.7%` in W4A16 to `88.2%` in W4A4). In `qwengine` W4A16, that penalty disappears completely.
- **Longer chat/SWE/agentic Hessian calibration:** Although both checkpoints share the same BF16 dense weights, identical per-matrix `weight_scale_2`, and the same ModelOpt `local_hessian` commit, `37–43%` of deep-layer group-16 FP8 scales differ (`5.2%` -> `8.3%` dequantized weight RMS divergence from layer 0 to layer 35). Integral calibrated on `512 × 4,096` chat-templated code/math/SWE/agentic/tool-calling documents (vs RadixArk's `512 × 2,048` zero-padded Nemotron-v3 chunks), better conditioning sparse 256-expert Hessians for multi-thousand-token `reasoning_effort: high` and Loop4-HC `T=3` rollouts.
- **Official Qwen FP8 PLE table:** Integral copies the 20.5B FP8-E4M3 PLE n-gram table byte-for-byte from `Qwen/Qwen4-35B-A3B-FP8` rather than re-quantizing it through ModelOpt (`~2.8%` of `shard_0` bytes differ vs RadixArk at the same global `weight_scale`).

For long-context `reasoning_effort: high`, agentic coding, and Loop4-HC workloads in `qwengine`, **`Integral-Inference/Qwen4-35B-A3B-NVFP4`** (or [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated), which preserves Integral's routed experts and PLE table byte-for-byte) paired with `--dense fp8 --kv bf16` and **Loop4-HC v3.0** (`--loop4hc-passes 3 --loop4hc-prompt-split --loop4hc-thinking-only`) is the strongest tested configuration:

- **Loop4-HC beats unlooped dense precision:** `--dense fp8` with Loop4-HC (`T=3`, `prompt-split`, `thinking-only`) consistently outperforms unlooped `--dense fp8` on multi-step reasoning while keeping high decode throughput and lower VRAM usage.
- **Native `Integral-Inference` experts outperform grafted Cholesky-GPTQ experts:** Although [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) scores slightly better on single-step W4A16 perplexity via full-matrix FP64 Cholesky GPTQ (`act_order`, `damp=0.01`, `block=128`), grafting its routed experts onto `Integral-Inference`'s BF16 spine via `--experts-dir` **degraded real-world quality** relative to keeping `Integral-Inference`'s native experts. Direct tensor diffs show an `8.5%–11.8%` dequantized weight RMS shift (`26%–57%` differing group-16 scales across layers 0–35); cross-column GPTQ error compensation solved against a different (`MXFP8`-dense, unlooped) upstream distribution does not transfer cleanly when grafted across checkpoints or iterated under Loop4-HC.

#### Experimental Expert Override (`--experts-dir`)

`--experts-dir PATH` remains supported for benchmarking or experimenting with alternative NVFP4 routed-expert packs (full checkpoints or partial expert-only `.safetensors` shards) while keeping dense BF16 weights, PLE, vision, and MTP from `--model-dir`, with zero extra VRAM and zero speed loss:

```bash
./build-sm86/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --experts-dir /path/to/alt-nvfp4-experts \
  --dflash-dir /path/to/qwen4-dflash2 ...
```

See [OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md#checkpoint-precision-study--nvfp4-w4a16-integral-inference-vs-radixark) for the full tensor-level and candidate-checkpoint study.

Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj`) for llama.cpp / Ollama / LM Studio are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

Optional **Loop4-HC v3.0** zero-LoRA looped-transformer sidecars by **0xBakeer** are available in the [`0xBakeer/loop4-hc-v30-qwen4-35b-a3b`](https://huggingface.co/collections/0xBakeer/loop4-hc-v30-qwen4-35b-a3b) Hugging Face collection.

## Usage

Replace `./build/apps/` with `./build-sm86/apps/` or `./build-sm80/apps/` when using the Ampere presets.

### CLI (`qwengine`)

```bash
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --prompt "Explain how Gated DeltaNet differs from softmax attention." \
  --reasoning-effort low \
  --max-new 512 \
  --stats
```

Disable thinking with `--no-thinking` or `--reasoning-effort off`. Supported Qwen4 reasoning efforts: `xhigh`, `high` (default), `low`, `off`.

### OpenAI-Compatible Server (`qwengine-serve`)

```bash
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 \
  --port 8004 \
  --ctx 262144 \
  --kv k8v8
```

On 48 GB+ GPUs (such as RTX A6000, A40, or A100 80 GB), you can raise `--ctx` up to `1048576` (1M tokens):

```bash
./build-sm86/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 \
  --port 8004 \
  --ctx 1048576 \
  --kv k8v8
```

To split weights and KV cache across two P2P-capable GPUs (e.g. dual RTX A6000 or dual RTX 3090) and serve concurrent requests with shared-prefix paging and batched decode, add `--tp 2 --devices 0,1 --parallel 4`:

```bash
./build-sm86/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --tp 2 \
  --devices 0,1 \
  --parallel 4 \
  --host 127.0.0.1 \
  --port 8004 \
  --ctx 524288 \
  --kv k8v8
```

To enable a Loop4-HC v3.0 zero-LoRA sidecar with full `T=3` looped thinking and fast single-pass output (`--loop4hc-thinking-only`):

```bash
./build-sm86/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --loop4hc-sidecar /path/to/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors \
  --loop4hc-passes 3 \
  --loop4hc-prompt-split \
  --loop4hc-thinking-only \
  --tp 2 \
  --devices 0,1 \
  --parallel 8 \
  --host 127.0.0.1 \
  --port 8004 \
  --ctx 262144 \
  --kv bf16
```

Additional Loop4-HC / speculation / TP=2 flags:
- `--loop4hc-sidecar PATH`: Load a Loop4-HC v3.0 zero-LoRA FP32 sidecar (`64.82 MiB/GPU`).
- `--loop4hc-passes N`: Core loop passes `1..4` (default `3` when sidecar is set).
- `--loop4hc-prompt-split`: Run `1` pass during prefill and `N` passes during generation (`T_prompt=1 -> T_gen=N`).
- `--loop4hc-thinking-only`: Run `N` passes inside `<think>...</think>` and `1` pass after `</think>`.
- `--loop4hc-cd-omega F`: Optional LoopCD-Hidden extrapolation weight in `[-1.0, 1.0]` (default `0.0`).
- `--loop4hc-dflash-tap final|pass0`: DFlash2 core tap source (default `final`).
- `--hccascade-sidecar PATH`: Load an [HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) single-pass sidecar (`69.44 MiB/GPU` FP32; file, dir, or `auto`; mutually exclusive with `--loop4hc-sidecar`). Phase-gated to `<think>...</think>` by default with strict `1.00×` KV/GDN state.
- `--hccascade-u-thresh F`: GPU-side sparse Hop-2 early-exit threshold in `[0.0, 1.0]` (default `0.0`; `0.35` recommended for adaptive Pareto throughput).
- `--hccascade-coda-scale F`: Load-time scaling factor for Coda router refiners (`L28..39`, default `1.0`; e.g. `1.25`).
- `--hccascade-hop2-scale F`: Load-time scaling factor for Hop-2 injection gain (default `1.0`).
- `--hccascade-no-hop2`: Disable Hop-2 MoE cascade and keep only the 28-layer router refiner (`L12..39`).
- `--hccascade-all-tokens`: Run HC-Cascade on prefill and post-`</think>` tokens as well (default: `<think>` only).
- `--experts-dir PATH`: Optional override directory (full checkpoint or partial expert-only `.safetensors` shards) supplying the 40×256 NVFP4 routed experts while keeping dense BF16 weights, PLE, vision, and MTP from `--model-dir` (experimental; native `Integral-Inference` experts are recommended over grafted Cholesky-GPTQ experts).
- `--tp2-ar fp32|bf16`: TP=2 decode/verify AllReduce wire precision (default `fp32`).
- `--dflash-hops 1|2`: DFlash2 chained draft hops (`1` = 7 drafts default; `2` = 14 drafts).

Exposes:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE, `reasoning_effort`, `enable_thinking`, `tools`, `timings_per_token`, and multimodal `image_url` / `image` / `video_url` / `video` content parts; audio parts return `400 modality_not_supported`)

### Benchmark (`qwengine-bench`)

```bash
# Two-turn coding chat with DFlash2
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/qwen4-dflash2 --coding-chat -r 3 --spec auto

# Prompt-processing + token-generation sweep
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/qwen4-dflash2 -p 1024,4096,16384 -n 256 -r 3 --spec auto
```

## Ampere Port Details (`sm_80` / `sm_86`)

Ampere lacks native FP8 (`e4m3fn`) and NVFP4 (`e2m1`) conversion instructions, SM_90+ Programmatic Dependent Launch (`griddepcontrol`), and Thread Block Clusters. The Ampere backend preserves full bit-exact compatibility with the upstream NVFP4/FP8 formats without altering the `sm_120a` code paths:

- **Exact branchless FP8 & NVFP4 codecs (`src/kernels/common/fp4_fp8_codec.cuh`)**: On `sm_80`/`sm_86`, `E4M3FN -> half2/bf16x2` and `E2M1 <-> half2/bf16x2/float` use branchless integer bit-manipulation and FP16-product arithmetic instead of slow CUDA software fallbacks, while `sm_89+` / `sm_100+` continue compiling to native PTX instructions.
- **Ampere Tensor-Core decode/verify kernels**: Zero-shared-memory K-permuted `mma.sync.m16n8k16` BF16 Tensor-Core kernels for FP8 (`fp8_reg_mma.cuh`) and BF16 (`bf16_reg_mma.cuh`) linear projections at `T = 4..16`, parallel `gr_norm` + Split-K BF16-MMA `gr_down_inject` (`gr.cu`), hybrid streaming Direct-FP16 NVFP4 MoE MMA (`moe_decode.cu`), and Tensor-Core DFlash2 sliding-window attention (`dflash.cu`).
- **SM_90+ feature guards**: Programmatic Dependent Launch (`pdl.cuh`, `moe_decode.cu`) compiles to no-ops below `sm_90`, and the `A8W8` FP8-activation path (`launch_fp8_a8`, requiring `sm_89+`) is compile-time guarded.
- **Validation**: All 8 `ctest` suites (`nvfp4_moe`, `ple_and_kernels`, `text_and_spec`, `dflash2`, `tp2`, `paged_parallel`, `vision`, `loop4hc`) pass on `sm_86` (single- and dual-GPU), including `M = 1..16` TP=1/TP=2 NVFP4 MoE accuracy, Loop4-HC kernel/multi-pass parity, and 27-layer `Qwen3VLVisionModel` PyTorch FP32 oracle parity (`cos = 0.9989–0.9998`).

## Tensor Parallelism (`--tp 2`) & Concurrent Batching (`--parallel N`)

### Single-Process TP=2 (`--tp 2 --devices D0,D1`)
- **Zero external collectives**: Runs both GPUs inside one process using direct CUDA P2P (`P2pComm`) with single-flag posted-write (push) FP32/BF16 AllReduce (register-cached up to `T = 16`), distributed logit argmax/top-20 reduction, and lockstep dual-GPU CUDA Graphs (`T = 1..16`, decoupled from `kMaxParallel = 8`). No NCCL or MPI required.
- **Sharding layout**:
  - **MoE routed & shared experts**: Column/row split across ranks (`inter = 256/rank`, `8.44 GiB/GPU` NVFP4 experts).
  - **GDN linear attention**: Head-sharded (`8` QK heads, `16` V heads per rank; `30.7 MiB/GPU` recurrent+conv state per slot).
  - **QSA sparse attention & KV cache**: Head-sharded (`8` Q heads, `1` KV head per rank; KV VRAM halved per GPU).
  - **DFlash2 drafter & draft head**: Sharded across both ranks (`qkv_proj`, `kv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, and 32K/48K `draft_head`) with BF16 push AllReduce and overlapped top-16 candidate push.
  - **`lm_head`**: Vocab-sharded (`124,160` rows/rank) with distributed per-rank argmax and top-20 reduction (no full-vocab PCIe logit copy).
- **Single-slot speed**: Reaches **616.7 tok/s** on `coding-turn1` greedy (peaking at **648–680 tok/s** during live HTTP code generation) and **440.5 tok/s** in full `--dense bf16 --kv bf16` on dual RTX A6000 while cutting per-GPU VRAM nearly in half (`~14.6 GiB/GPU` at 512K ctx + DFlash2).

### Unified Paged KV Pool, Prefix Sharing & Continuous Batching (`--parallel 1..8`)
- **Unified 64-token physical page pool**: All concurrent slots draw dynamically from one shared QSA KV + indexer `block_keys` pool sized to `--ctx`. A single active request can still use the full `--ctx` (e.g. 512K tokens) with zero static context fragmentation; each additional slot adds only **~40 MiB/GPU** of recurrent/ring state (GDN, PLE conv, QSA raw-key rings, DFlash2 ring, and device page table).
- **Refcounted Prefix Page Sharing (APC)**: Complete 64-token pages are hashed (`RollingHash64` + exact token verification) and shared read-only across concurrent slots (`++refcount`) with LRU eviction and coupled pinned-host recurrent checkpoints (`--snapshots`). Shared system prompts and multi-turn histories reuse cached KV pages across slots without duplicating KV VRAM.
- **Dual-Mode CUDA Graphs (`B=1` speculative + `B=2..N` true batched decode)**:
  - At `B = 1` (or `B < --batch-min`), the scheduler runs slot-indexed **DFlash2 / MTP / PromptLookup CUDA Graphs** (`T = 1..16`) at full single-user speed (and dual-mode `T=3` / `T=1` graphs when `--loop4hc-thinking-only` is active).
  - At `B >= --batch-min` (default `--batch-min 0` → `2`), the scheduler switches automatically to **true batched decode CUDA Graphs** (`B = 2..8`) across TP=1 and TP=2, updating every slot's DFlash2/MTP KV ring at the tail of each batched step so transitions back to `B = 1` DFlash2 are immediate and bit-exact.
  - Long prompts are interleaved via **Sarathi-style chunked prefill** so active decoding requests keep streaming while new requests prefill.
- **Key flags**:
  - `--parallel N`: Number of concurrent sequence slots (`1..8`, default `1`; `--parallel 1` stays on the contiguous single-slot path).
  - `--batch-min N`: Minimum active decoding slots required to enter batched decode (`0` = auto `2`, or `2..8` to keep small batches on interleaved DFlash2).
  - `--snapshots N`: Pinned-host recurrent checkpoint slots backing prefix cache hits (default `6`).

## Native Vision Support (Images & Video)

`Qwen4-35B-A3B` checkpoints include a 27-block Qwen3-VL vision tower (`model.visual.*`, `851.8 MiB` BF16, `hidden_size=1152`, `num_heads=16`, `patch_size=16`, `spatial_merge=2`, `temporal_patch=2`, `out_hidden_size=2048`). When present, `qwengine` loads it automatically (on TP=2, placed on GPU 1 to balance VRAM against DFlash2 on GPU 0; disable with `--no-vision`).

### Supported OpenAI Multimodal Content Parts

| Part Type | Payload | Notes |
|---|---|---|
| `image_url` / `image` | `{"url": "data:image/png;base64,..."}` or string | PNG, JPEG, BMP, GIF decoded via embedded `stb_image`, smart-resized to multiples of 32 px |
| `video_url` | `{"url": "data:video/mp4;base64,..."}` | Decoded via `ffprobe` + `ffmpeg` (`-fps_mode passthrough`), sampled at `--vision-video-fps` (default `2.0`) with Qwen4 `<t.t seconds>` timestamp tokens |
| `video` (frame array) | `{"video": ["data:image/...", ...], "fps": 2.0}` | Decoded directly via `stb_image` with no `ffmpeg` dependency |
| `input_audio` / `audio` | — | Rejected cleanly with HTTP `400` (`modality_not_supported`) |

### Security & Caching Guarantees

- **Offline-by-default media**: Only inline `data:<mime>;base64,...` URIs are accepted by default. Remote `http(s)://` URLs require `--allow-remote-media` and enforce an SSRF guard blocking loopback, RFC1918, link-local, CGNAT, and IPv6 ULA/link-local addresses (override only for trusted local networks with `--allow-private-media-urls`) plus redirect re-validation and `--vision-max-media-bytes` caps.
- **Anti-injection token expansion**: Literal special tokens inside user text (e.g. `<|vision_start|><|image_pad|><|vision_end|>`) are isolated from structural media placeholders so user text can never forge visual slots or misalign embeddings.
- **Content-hashed Multimodal APC**: Every media item is SHA-256 hashed over its preprocessed patches, `grid_thw`, and timestamps and salted into the KV page hash. Multi-turn conversations reuse cached image/video KV pages and skip re-running the ViT, while swapping two same-dimension images never causes a false prefix cache hit.

### Vision CLI Flags

- `--no-vision`: Skip loading `model.visual.*` (saves `851.8 MiB` VRAM; rejects image/video inputs).
- `--vision-min-pixels N` / `--vision-max-pixels N`: Per-image pixel bounds (default `65536` .. `16777216`).
- `--vision-video-max-pixels N`: Total video pixel budget across sampled frames (default `16777216`).
- `--vision-video-fps F` / `--vision-max-frames N`: Default video sampling rate (`2.0` fps) and frame cap (`64`).
- `--vision-max-media-bytes N`: Max raw/decoded payload size per media item (default `64 MiB`).
- `--allow-remote-media` / `--allow-private-media-urls`: Opt-in `http(s)://` fetching and private-IP override.

## Architecture Notes (`Qwen4-35B-A3B`)

- `hidden_size = 2048`, `hc_count = 4` gated-residual streams (`stream_hidden = 8192`, `gr_lowrank = 256`), `vocab_size = 248320`
- 40 decoder layers: 30 Gated DeltaNet layers (`16` QK heads, `32` V heads, `head_dim = 128`, `conv_kernel = 4`) interleaved 3:1 with 10 Qwen Sparse Attention (QSA) layers (`16` Q heads, `2` KV heads, `head_dim = 256`, `rotary_dim = 64`, 4-head block-4 indexer with top-512 blocks)
- MoE in every layer: 256 NVFP4 routed experts (`top_k = 8`, `inter = 512`, softmax renormalized) + BF16→FP8 shared expert (`inter = 512`) with sigmoid gate
- PLE n-gram injection at layer 1 (`16` heads = 8 bigram + 8 trigram × `128` FP8-E4M3, single `weight_scale`, dilated depthwise conv `[t-9, t-6, t-3, t]`)
- 1-layer QSA + MoE MTP head (default when `--dflash-dir` is omitted), or optional 5-layer DFlash2 block-diffusion drafter (`block_size = 8`, `sliding_window = 2048`, target taps at `attn_gr` mix of layers `[20, 24, 28, 32, 36]`, rank-256 candidate selector)

## Credits

- **Upstream Engine**: [satellitedown/qwengine](https://github.com/satellitedown/qwengine) for the original Blackwell `Qwen4-35B-A3B` inference engine.
- **NVFP4 Quantizations**: [Integral Inference](https://huggingface.co/Integral-Inference) for [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) (base of [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated)), [RadixArk](https://huggingface.co/RadixArk) for [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [`Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and [Enntity](https://huggingface.co/Enntity) for the FP64-Cholesky GPTQ routed experts in [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4).
- **Loop4-HC v3.0 & HC-Cascade v4.0 Sidecars**: [0xBakeer](https://huggingface.co/0xBakeer) for the [`Loop4-HC v3.0`](https://huggingface.co/collections/0xBakeer/loop4-hc-v30-qwen4-35b-a3b) and [`HC-Cascade v4.0`](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B) architectures and weights.
- **Base Model**: [Qwen](https://huggingface.co/Qwen) for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
