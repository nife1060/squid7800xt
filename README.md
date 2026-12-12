# squid7800xt

Single-binary, zero-Python **Zig + Vulkan 1.4 Compute (`SPIR-V 1.6`)** inference engine built and hand-tuned for the **AMD Radeon RX 7800 XT (16 GiB GDDR6, RDNA 3 `gfx1101`)** on Windows 11.

Supports two model families auto-detected from `config.json`:
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (+ DSpark 3-layer MTP speculative decoding)
- **Qwen4-35B-A3B** — both **[`AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6`](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)** (`compressed-tensors` 4-over-6 NVFP4) and **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (ModelOpt NVFP4), with per-row FP8 E4M3 dense weights (`KLD 0.071`, `93.95%` top-1) and **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** block-diffusion speculative decoding

Inspired by [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) and tuned with [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

---

## Highlights

- **>100 tok/s on both architectures (RX 7800 XT, 16 GiB VRAM):**
  - **Inkling-2-Mini:** **`100.58 tok/s`** on 512-token codegen with DSpark MTP (`78.6–80.6 tok/s` without MTP) — **4.1× faster** than `UD-IQ4_XS` GGUF (`24–25 tok/s`).
  - **Qwen4-35B-A3B + DFlash2:** **`103.99 tok/s`** on 256-token codegen with DFlash2 (`74.8 tok/s` `B=1` at `pos=128`, **`71.3 tok/s` `B=1` at 64K context**), **`405–412 tok/s`** `B=64` WMMA prefill, and **Coupled Gumbel-Max** speculative verification for both greedy (`T = 0`) and sampled (`T > 0`) generation.
- **Fits 35B MoE + 20 GB N-gram Tables natively in 16 GiB VRAM:**
  - **Inkling-2-Mini:** all 998 target + DSpark MTP weights packed on-the-fly to **NVFP4** (`13.63 GiB` VRAM), with embeddings (`0.86 GiB`), `markov_w1` (`98 MiB`), and an automatic host-RAM expert tier at 64K–128K context so the full Q4 KV cache stays in VRAM.
  - **Qwen4-35B-A3B:** **Dynamic LRU Hot-Expert VRAM Cache** (~166–205 / 256 experts/layer in VRAM with async DMA promotions between steps) + **zero-VRAM NVMe `mmap()`** for Layer-1 PLE n-gram tables (`20.48 GB` on disk, reading only `2 KB/tok`) + pre-packed **`qwen4.squid`** binary cache (`19.28 GiB`) cutting load time **5.0×** (`51.46 s → 10.34 s`, `1.86 GiB/s` double-buffered async DMA).
- **Hand-Tuned RDNA 3 Vulkan 1.4 Compute Kernels (42 compute shaders):**
  - Wave64 + 256-entry LDS `f16vec2` LUT NVFP4 GEMV (`562.1 GB/s` effective on LM head) + `Grid.y` batch tiling for narrow `B=64` projections
  - `VK_KHR_cooperative_matrix` (WMMA) `B=64` batched prefill (`240–301 tok/s` Inkling, `355–412 tok/s` Qwen4) and 27-layer Qwen4 Vision ViT (`qwen4_vision_gemm.comp` + `qwen4_vision.comp`, exact BF16 in pinned DDR5 = `0 MiB` permanent VRAM, `cosine = 0.9999990` vs. FP32 reference)
  - Qwen4 hybrid architecture kernels: fused 4-stream Gated Hyper-Connections (`qwen4_hc_up_mix.comp`), 512-thread register-resident Gated DeltaNet (`qwen4_gdn.comp`, `8 vec4` VGPRs), Interleaved M-RoPE `[11, 11, 10]` (`qwen4_qsa_prep.comp`), deterministic O(N) 2-pass 11-bit Radix Top-512 + LDS bitonic sort + GQA-8 Split-K Sparse FlashAttention (`qwen4_qsa_attn.comp`, **`1.35 ms` at 64K**)
  - Speculative decoding: DSpark 3-layer MTP (Inkling) & DFlash2 5-layer block-diffusion + bilinear candidate selector (Qwen4), both with adaptive `{2,4,8}` verification and O(1) prompt n-gram lookup
  - GPU Gumbel-Max sampling (`--temperature`, `--seed`)
- **3-Slot Host-RAM + Live-GPU Prefix State Cache (Both Models):**
  - **Inkling-2-Mini:** `11×` faster multi-turn prefill on cache hits (100K-token prompt re-sent: `548 s → 11 s`).
  - **Qwen4-35B-A3B:** `3 × 73.1 MiB` host-RAM checkpoints (`state_buf` + DFlash2 10 MiB KV + PLE history) plus zero-copy live-GPU reuse: **3.4× – 23.2× faster** multi-turn & shared-system/tools prefill with bit-exact parity.
- **Universal OpenAI + `llama.cpp` Router-Mode HTTP/SSE Server (Both Models):**
  - Zero post-init heap allocations, dual-stack IPv4/IPv6 (`127.0.0.1` + `[::1]`), `Transfer-Encoding: chunked`, `Expect: 100-continue`, optional `--api-key`, `/health`, `/props`, `/slots`, `/models`, `/v1/models`, `/models/load`, `/tokenize`, `/detokenize`, `/v1/chat/completions`, `/v1/completions`, and `/completion`.
  - Full OpenAI multimodal vision (`image_url` base64 PNG/JPEG/WebP/BMP decoded via zero-dependency Win32 WIC, 16-slot ViT cache + multimodal prefix cache) and tool calling (`tools`, `tool_calls`, `role: "tool"`, schema-aware JSON typing, streaming SSE tool calls, `reasoning_content` split, `cached_tokens`, and `timings`) — compatible with **`pi`**, **OpenCode**, **Cline**, **Cursor**, and standard OpenAI SDKs.

---

## Measured Performance (RX 7800 XT + 7800X3D, Windows 11)

### Inkling-2-Mini

| Benchmark | `unsloth` `UD-IQ4_XS` GGUF | `squid7800xt` (NVFP4 + Vulkan 1.4) |
| :--- | :---: | :---: |
| Short-context decode (`mtp=0`) | 24–25 tok/s | **78.6 – 80.6 tok/s** (`11.99 ms/step` at `pos=0`) |
| 512-tok codegen (`mtp=7`, DSpark MTP) | 24–25 tok/s | **100.58 tok/s** (`acc=61.0%`, `dl=2.65`) |
| Cold prefill (`B=64` WMMA) | — | **240 – 301 tok/s** |
| Cached multi-turn prefill (Prefix KV) | full re-prefill | **207.3 ms** (`667/688` cached, `11×` faster) |
| Long context (`pos=65,000`, `ctx=65536`, Q4 KV) | OOM / PCIe spill | **54.6 tok/s** (`18.3 ms` `B=1`) |
| Long context (`pos=130,000`, `ctx=131072`, Q4 KV) | OOM / PCIe spill | **44.7 tok/s** (`22.4 ms` `B=1`), **~48–52 tok/s** with MTP |
| Cold model load (pinned staging upload) | — | **7.2 – 9.6 s** (`13.70 / 15.98 GiB` VRAM) |

### Qwen4-35B-A3B + DFlash2

| Benchmark | Result (`squid7800xt`, NVFP4 + Q4\_1 QSA KV) | Notes |
| :--- | :---: | :--- |
| Short-context decode (`B=1`, `pos=128`) | **74.8 tok/s** (`13.37 ms/step`) | Warm LRU expert cache |
| 64K-context decode (`B=1`, `pos=65,408`) | **71.3 tok/s** (`14.02 ms/step`) | Only `0.65 ms` overhead vs. 128 tokens (`1.35 ms` QSA @64K) |
| 256-tok codegen (`mtp=7`, DFlash2) | **103.99 tok/s** | Adaptive `{2,4,8}` verify + `PromptLookupIndex` |
| Sampled decode (`T=0.7`, `mtp=7`) | **Coupled Gumbel-Max (`AL=2.24`)** | Bit-exact speculative verification for `T > 0` |
| Cold prefill (`B=64` WMMA, `pos=128` / `64K`) | **405.7 tok/s** / **354.9 tok/s** | `412.4 tok/s` sustained 32K prefill |
| Cached multi-turn prefill (3-slot Prefix Cache) | **197.8 ms** (Slot 0, `1242/1262`, **23.2×**) / **1.27 s** (Slot 1, `2048/2564`, **5.6×**) | Live-GPU + Slot 0 (sys/tools) + Slot 1 (2K) + Slot 2 (prefill end) |
| Model load (`qwen4.squid` vs. safetensors) | **10.34 s** (`1.86 GiB/s`) vs. `51.46 s` | **5.0× faster**; bit-exact `128/128` token parity |
| Vision (`Qwen4MoeVisionModel` 27L BF16 + M-RoPE) | **`56.8 ms` (256×256) / `220 ms` (640×320)** | `0 MiB` permanent VRAM (pinned DDR5); `cosine=0.9999990`, `max_err=0.0012` vs. FP32 ref; `114–127 tok/s` visual QA with DFlash2 |

Full roofline analysis, active roadmap, and A/B experiment logs (including reverted regressions) are in [THEORY.md](THEORY.md), [ROADMAP.md](ROADMAP.md), and [ledger.jsonl](ledger.jsonl).

---

## Requirements

- **OS / GPU:** Windows 11, AMD Radeon RX 7800 XT (or RDNA 3 `gfx11xx` with 16 GiB+ VRAM and Vulkan 1.4 driver; works with or without Resizable BAR)
- **System RAM:** DDR4 or DDR5 (32 GiB recommended; holds embeddings, prefix cache, and cold/spilled experts)
- **Build tools:** [Zig 0.17.1](https://ziglang.org/) and Khronos [`glslang`](https://github.com/KhronosGroup/glslang/releases) (`vulkan1.4` / `SPIR-V 1.6`)
- **Model files:**
  - **Inkling-2-Mini:** `thinkingmachines/Inkling-2-Mini` (`model-00001-of-00001.safetensors`, `tokenizer.json`, optionally `mtp.safetensors` + `draft_vocab_49k.bin`) in `models/inkling-2-mini/`
  - **Qwen4-35B-A3B / Swift:** `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` in `models/swift-qwen4-35b-a3b-nvfp4/` or `RadixArk/Qwen4-35B-A3B-NVFP4` in `models/qwen4-35b-a3b-nvfp4/` (all safetensors shards, `model.safetensors.index.json`, `config.json`, `tiktoken.model`), and optionally `RadixArk/Qwen4-35B-A3B-Dflash2` in `models/qwen4-35b-a3b-dflash2/` (auto-discovered sibling folder, or specify `--draft-model <dir>`)

---

## Build

```powershell
# Using glslang on PATH:
zig build -Doptimize=fast -Dglslang=glslang

# Or using portable binaries in tools/:
.\tools\zig\zig.exe build -Doptimize=fast
```

Output binary: `zig-out\bin\squid7800xt.exe` (all 42 compiled SPIR-V shaders are embedded directly in the executable).

---

## Usage

### 1. (Optional, Recommended for Qwen4) Pre-Pack Fast-Load `.squid` Cache

Packs Qwen4 dense weights, FP8 LM head, BF16 embeddings, and all 10,240 NVFP4 routed experts once into `models/qwen4-35b-a3b-nvfp4/qwen4.squid` (`~19.3 GiB`), cutting subsequent loads from ~51 s to ~10 s (PLE shards `00001..00005` remain mmap'd directly from safetensors):

```powershell
.\zig-out\bin\squid7800xt.exe pack models/qwen4-35b-a3b-nvfp4
```

Subsequent `serve` / `generate` / `bench` runs automatically detect and load `qwen4.squid` (pass `--no-cache` to bypass it, or `--save-cache` to create it during a normal run).

### 2. Start the OpenAI / `llama.cpp` API Server

```powershell
# Inkling-2-Mini (auto-detected)
.\zig-out\bin\squid7800xt.exe serve models/inkling-2-mini --host 127.0.0.1 --port 8000 --ctx 65536 --mtp 7

# Swift-Qwen4-35B-A3B + DFlash2 (auto-detected, defaults to model=swift-qwen4-35b-a3b, --effort xhigh)
.\zig-out\bin\squid7800xt.exe serve models/swift-qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8000 --ctx 65536 --mtp 7

# Qwen4-35B-A3B + DFlash2 (auto-detected)
.\zig-out\bin\squid7800xt.exe serve models/qwen4-35b-a3b-nvfp4 --host 127.0.0.1 --port 8000 --ctx 65536 --mtp 7
```

Common flags:
- `--ctx 8192` / `--ctx 32768` / `--ctx 65536` / `--ctx 131072` — context window (`Q4` KV cache by default, or `--kv bf16`)
- `--mtp 7` (default) or `--mtp 0` — speculative draft tokens (DSpark MTP for Inkling; DFlash2 for Qwen4)
- `--draft-model <dir>` — explicit path to DFlash2 draft model directory (Qwen4)
- `--expert-tier auto|N` — (default `auto`) experts per layer placed in host RAM instead of VRAM. `auto` probes free VRAM at startup so the full KV cache for `--ctx` stays in VRAM
- `--port 8000` / `--host 127.0.0.1` — binds dual-stack `127.0.0.1` and `[::1]` (use `0.0.0.0` or `::` for LAN)
- `--api-key <key>` — optional auth (`Authorization: Bearer` / `X-API-Key`; disabled by default)
- `--effort off|low|high|xhigh` (Qwen4; `none`/`medium` also accepted) or `--effort none|low|medium|high` (Inkling) — default thinking effort
- `--no-prefix-cache` — disable the 3-slot host-RAM prefix cache
- `--no-cache` / `--save-cache` — bypass or generate the Qwen4 `.squid` weight cache
- `--vision` / `--no-vision` — preload Qwen4 Vision weights (`852 MiB` pinned DDR5, `0 MiB` VRAM) at startup or disable vision (default: auto-detected & lazy-loaded on first image)
- `--image <path>` — attach one or more local images (PNG/JPEG/WebP/BMP) to `squid7800xt generate` (Qwen4)

Connect any client:
- **`pi` (`llama.cpp` provider):** URL `http://127.0.0.1:8000`, API key `none`
- **OpenCode / Cline / Cursor / OpenAI SDK:** Base URL `http://127.0.0.1:8000/v1`, Model `qwen4-35b-a3b` or `inkling-2-mini`, API key `none`

### 3. CLI Generation, Profiling & Verification

```powershell
# Inkling-2-Mini speculative generation
.\zig-out\bin\squid7800xt.exe generate models/inkling-2-mini --prompt "Write a lock-free ring buffer in Zig." --max-tokens 512 --mtp 7

# Qwen4-35B-A3B + DFlash2 speculative generation (text, sampled Coupled Gumbel-Max, or multimodal --image!)
.\zig-out\bin\squid7800xt.exe generate models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python LRU cache with tests." --max-tokens 256 --mtp 7
.\zig-out\bin\squid7800xt.exe generate models/qwen4-35b-a3b-nvfp4 --prompt "Explain RDNA 3 Wave64 vs Wave32." --max-tokens 256 --mtp 7 --temperature 0.7 --seed 42
.\zig-out\bin\squid7800xt.exe generate models/qwen4-35b-a3b-nvfp4 --image screenshot.png --prompt "Read all text and numbers in this image." --max-tokens 256 --mtp 7

# Benchmarks & per-stage GPU profiler
.\zig-out\bin\squid7800xt.exe bench models/qwen4-35b-a3b-nvfp4 --max-tokens 256 --mtp 7 --runs 3
.\zig-out\bin\squid7800xt.exe profile models/qwen4-35b-a3b-nvfp4 --ctx 65536 --mtp 7

# Long-context latency sweep & needle-in-a-haystack verification
.\zig-out\bin\squid7800xt.exe longctx models/inkling-2-mini --ctx 131072 --mtp 7
.\zig-out\bin\squid7800xt.exe longctx models/qwen4-35b-a3b-nvfp4 --ctx 65536 --mtp 7

# Hardware ceilings & kernel self-tests
.\zig-out\bin\squid7800xt.exe ceilings
.\zig-out\bin\squid7800xt.exe attncheck models/inkling-2-mini --ctx 8192 --mtp 0
.\zig-out\bin\squid7800xt.exe dflashcheck models/qwen4-35b-a3b-nvfp4 --ctx 8192
.\zig-out\bin\squid7800xt.exe visioncheck models/qwen4-35b-a3b-nvfp4 --image screenshot.png
```

> **Tip for maximum VRAM / hot-expert capacity:** on Windows the desktop compositor reserves ~1.6–1.8 GiB of VRAM on the display GPU. Driving your monitor from the CPU's iGPU frees that VRAM for larger contexts (Inkling 128K all-experts-in-VRAM) and higher Qwen4 hot-expert cache residency.

---

## Project Layout

```text
build.zig              # Zig + glslang SPIR-V 1.6 build pipeline (embeds all 42 compute shaders)
src/
  main.zig             # CLI entry point (ceilings, pack, load, generate, bench, profile, longctx, attncheck, dflashcheck, score, serve)
  model_arch.zig       # Auto-detection of Inkling-2-Mini vs. Qwen4-35B-A3B from config.json
  vulkan.zig           # Zero-dependency dynamic vulkan-1.dll loader (Vulkan 1.4, BDA, WMMA, timestamps)
  vram_arena.zig       # Multi-slab BDA VRAM allocator with host-RAM fallback
  safetensors.zig      # Single-file & multi-shard mmap safetensors reader (up to 262K tensors)
  kernels.zig          # Vulkan compute pipeline & SPEC_B specialization manager
  tiger.zig            # Win32/Winsock2 primitives, sequential file I/O, timing, always-on assertions
  bench_ceilings.zig   # RX 7800 XT memory bandwidth, NVFP4 GEMV, and WMMA roofline microbenchmarks
  score.zig            # Teacher-forced full-vocab logit scoring for quality & perplexity evaluation
  # Inkling-2-Mini + DSpark backend
  constants.zig        # Comptime-verified Inkling-2-Mini & DSpark geometry
  weights.zig          # Streaming safetensors -> NVFP4 GPU packer
  engine.zig           # Pre-recorded Vulkan command buffers, DSpark MTP, WMMA prefill, 3-slot prefix cache
  tokenizer.zig        # Zero-malloc o200k_base BPE tokenizer & Inkling chat template
  server.zig           # Zero-malloc Winsock2 OpenAI + llama.cpp router-mode HTTP/SSE server
  # Qwen4-35B-A3B + DFlash2 backend
  qwen4_constants.zig  # Comptime-verified Qwen4-35B-A3B & DFlash2 geometry & special token IDs
  qwen4_weights.zig    # NVFP4/FP8 loader, Dynamic LRU Expert Cache, mmap PLE tables, .squid cache packer/loader
  qwen4_dflash.zig     # DFlash2 5-layer block-diffusion drafter + bilinear candidate path selector
  qwen4_engine.zig     # Pre-recorded B=1/8/64 & adaptive verify/commit engine + 3-slot prefix cache + GPU profiler
  qwen4_tokenizer.zig  # Zero-malloc Qwen4 tiktoken BPE tokenizer (248,320 vocab)
  qwen4_vision.zig     # Zero-dependency Win32 WIC image loader + 27L BF16 ViT + 16-slot encoded image cache
  qwen4_server.zig     # Zero-malloc Winsock2 OpenAI + llama.cpp server + Qwen4 XML tools & multimodal vision
shaders/               # 42 GLSL 4.60 / SPIR-V 1.6 compute shaders + 2 shared headers (common.glsl, nvfp4_scale_search.glsl)
THEORY.md              # RX 7800 XT roofline & memory-budget model
ROADMAP.md             # Current baseline, completed tracks, and prioritized next steps
ledger.jsonl           # Machine-readable experiment results (Exps 0-23)
```
