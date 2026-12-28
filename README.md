# squid7800xt

Single-binary, zero-Python **Zig + Vulkan 1.4 Compute (`SPIR-V 1.6`)** inference engine built and hand-tuned for the **AMD Radeon RX 7800 XT (16 GiB GDDR6, RDNA 3 `gfx1101`)** on Windows 11.

Supports three model families auto-detected from `config.json`:
- **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (30B dense, 52L hybrid SWA-2048 BF16 + 13L Global NoPE **QAT-native NVFP4 16K-chunk tiered KV up to 256K+**, **[`Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** DFlash-2 `block_size=16` drafter, and zero-weight-edit runtime `--abliterate` GGUF refusal-direction steering)
- **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (+ DSpark 3-layer MTP speculative decoding)
- **Qwen4-35B-A3B** — both **[`AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6`](https://huggingface.co/AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6)** (`compressed-tensors` 4-over-6 NVFP4) and **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (ModelOpt NVFP4), with register-direct per-row **INT8** dense weights (`v3`, full 417-conv KLD **`0.07965`**, **`93.21%`** top-1; smoke KLD **`0.068–0.069`**, **`94.1%`** top-1) and **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** block-diffusion speculative decoding

Inspired by [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) and tuned with [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

---

## Highlights

- **>135–165 tok/s Qwen4-35B-A3B & >100 tok/s Inkling-2-Mini (RX 7800 XT, 16 GiB VRAM):**
  - **Qwen4-35B-A3B / Swift + DFlash2:** **`136.07 tok/s`** median (`136.27 tok/s` warm, **`142.64 tok/s`** cold 256-tok gen) on Swift `xhigh`, **`145.34 tok/s`** on Base `xhigh`, **`164.75–166.10 tok/s`** on Base default, **`80.8–81.0 tok/s`** `B=1` without MTP (`71.3 tok/s` at 64K context), **`2,218–2,334 tok/s`** `1,024`-token super-chunk prefill (`2,620 tok/s` all-VRAM bound; `32K` prompt in `19.75 s`), and **bit-exact** `mtp=0`/`mtp=7` parity for both greedy (`T = 0`) and **Coupled Gumbel-Max** sampled (`T > 0`, **`131.8–136.4 tok/s`**) generation.
  - **Inkling-2-Mini:** **`100.58 tok/s`** on 512-token codegen with DSpark MTP (`78.6–80.6 tok/s` without MTP) — **4.1× faster** than `UD-IQ4_XS` GGUF (`24–25 tok/s`).
- **Fits 35B MoE + 20 GB N-gram Tables natively in 16 GiB VRAM:**
  - **Inkling-2-Mini:** all 998 target + DSpark MTP weights packed on-the-fly to **NVFP4** (`13.63 GiB` VRAM), with embeddings (`0.86 GiB`), `markov_w1` (`98 MiB`), and an automatic host-RAM expert tier at 64K–128K context so the full Q4 KV cache stays in VRAM.
  - **Qwen4-35B-A3B:** **Frequency-Pre-Seeded Dynamic LRU Hot-Expert VRAM Cache** (`~155–166 / 256` experts/layer in VRAM, pre-seeded via `expert_order.bin` for `94.9–97.7%` Turn-1 / `98.8–99.3%` warm hit rate, ReBAR VRAM indirection table + `29 GB/s` transfer-barrier DMA bursts) + **zero-VRAM NVMe `mmap()`** for Layer-1 PLE n-gram tables (`20.48 GB` on disk, reading only `2 KB/tok`) + pre-packed **`qwen4.squid` v3** binary cache (`20.01 GiB`, all-INT8 dense + concatenated projections) cutting load time **~6×** (`51.46 s → 8.44–8.78 s`, `2.3+ GiB/s`).
- **Hand-Tuned RDNA 3 Vulkan 1.4 Compute Kernels (51 compute shaders):**
  - Wave64 register-direct per-row symmetric **INT8** dense GEMV (`linear_i8.comp`, zero LDS LUTs, 4-way split-K `hc.down` fused into `qwen4_hc_up_mix.comp`) & NVFP4 GEMV (`562.1 GB/s` effective on LM head)
  - Dedicated Qwen4 MoE verify kernels (`qwen4_moe_up.comp` dual-queue PCIe+GDDR6 overlapping work-stealing + 128-bit `uvec4` X loads; `qwen4_moe_down.comp` 512-WG 1-iter `K=512`) and online **Dinkelbach Renewal-Reward** adaptive verify width selector across `B ∈ {1, 2, 4, 8}`
  - **128-bit `shared uvec4` `VK_KHR_cooperative_matrix` (WMMA)** prefill (**`46.43 TFLOPS`** microbench, `2.62×` over scalar `float16_t` LDS): `128×128` INT8 GEMM (`linear_wmma_i8_128.comp`), fused WMMA `hc.up` + 4-stream mix (`qwen4_hc_up_mix_wmma.comp`), `B=N` (`1024`/`256`) layer-major super-chunk dense prefill with `+0` VRAM (`32 MiB` aliased `sc_pool`), `KS=64` `1×4` `MT=64` expert-grouped MoE WMMA (`qwen4_moe_wmma.comp`), 256-WG parallel ExpertTable compaction, and 27-layer Qwen4 Vision ViT (`qwen4_vision_gemm.comp` + `qwen4_vision.comp`, exact BF16 in pinned DDR5 = `0 MiB` permanent VRAM, `cosine = 0.9999990` vs. FP32 reference)
  - Qwen4 hybrid architecture kernels: fused 4-stream Gated Hyper-Connections, zero-spill 64-WG Wave64 S-resident Gated DeltaNet (`qwen4_gdn_state_fast.comp` + `qwen4_gdn_prep.comp` + 128-WG in-place causal conv1d), Interleaved M-RoPE `[11, 11, 10]` (`qwen4_qsa_prep.comp`), deterministic O(N) 2-pass 11-bit Radix Top-512 + LDS bitonic sort + GQA-8 Split-K Sparse FlashAttention (`qwen4_qsa_attn.comp`, **`1.35 ms` at 64K**)
  - Speculative decoding: DSpark 3-layer MTP (Inkling) & DFlash2 5-layer block-diffusion + bilinear candidate selector (Qwen4), both with adaptive verification and O(1) prompt n-gram lookup
  - GPU Gumbel-Max sampling (`--temperature`, `--seed`)
- **Multi-Branch Host-RAM + Live-GPU Prefix State Cache (Both Models):**
  - **Qwen4-35B-A3B:** **12-slot self-contained Host-RAM LRU pool** (lazy per-slot allocation, 0 extra VRAM) snapshotting GDN/PLE/QSA-tail state (`63.1 MiB`), DFlash2 KV (`10.0 MiB`), and tight-packed QSA KV + Indexer K (`7.04 KiB/tok` `Q4_1`, up to `32K`/slot) with partial-suffix QSA KV restore, shared-root recency touch, and automatic live-GPU spill-on-switch for multi-agent sessions and branching tool calls (`prefixcheck` verified **`0/66,179,072` bit-exact** cross-agent restore).
  - **Inkling-2-Mini:** 3-slot Host-RAM prefix cache (`11×` faster multi-turn prefill on cache hits; 100K-token prompt re-sent: `548 s → 11 s`).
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

### Qwen4-35B-A3B / Swift + DFlash2

| Benchmark | Result (`squid7800xt`, v3 INT8 dense + NVFP4 MoE + Q4\_1 QSA KV) | Notes |
| :--- | :---: | :--- |
| Quality (Full 417 convs, `205,459` rows, up to `32K`) | **KLD `0.07965`** · **top-1 `93.21%`** · **PPL `1.0570`** | `2.01×` lower KLD vs. NVFP4 dense (`0.16026`); `code` `0.0176` (`97.39%`), `reason` `0.0215` (`97.35%`), `long` `0.0606` (`93.62%`) |
| Swift `bench` (`256 tok`, `xhigh`, `mtp=7`) | **136.07 tok/s** median / **136.27 tok/s** warm | Run 1 cold **`130.06 tok/s`**, cold `generate` **`142.64 tok/s`**; Dinkelbach `{1,2,4,8}` selector + `128/128` `dflashcheck` parity |
| Base `bench` (`256 tok`, `mtp=7`) | **164.75 tok/s** (default) / **145.34 tok/s** (`xhigh`) | Warm peak **`166.10 tok/s`** (default) / **`146.18 tok/s`** (`xhigh`) |
| Sampled decode (`T=0.7`, Swift `xhigh`, `mtp=7`) | **131.81 tok/s** median / **136.41 tok/s** warm | Bit-exact Coupled Gumbel-Max speculative verification (`T > 0`) |
| Decode without MTP (`B=1`, `mtp=0`) | **80.8 – 81.0 tok/s** (`13.5 ms/step`) · **71.3 tok/s** @64K | Only `0.65 ms` overhead at 64K (`1.35 ms` QSA @64K) |
| Super-chunk prefill (`1,024`-tok `B=N` `uvec4` WMMA) | **2,218 – 2,334 tok/s** (`2,620 tok/s` all-VRAM bound) | Cold `7,281`-tok WikiText-2: **`1,496 tok/s`**; `32K` prompt: **`19.75 s` (`1,659 tok/s`)**; `B=64` WMMA: **`592–603 tok/s`**; bit-exact `sccheck` |
| Cached multi-turn & cross-agent prefill (`12×` LRU Pool) | **Bit-exact (`0/66,179,072` bytes)** cross-agent restore | Self-contained GDN + QSA KV + DFlash2 KV snapshots (`0 VRAM`, lazy RAM); live-GPU spill-on-switch & `23.2×` multi-turn speedup |
| Model load (`qwen4.squid` v3 vs. safetensors) | **8.44 – 8.78 s** (`2.3+ GiB/s`) vs. `51.46 s` | **~6× faster** with frequency-sorted `expert_order.bin` pre-seeding |
| Vision (`Qwen4MoeVisionModel` 27L BF16 + M-RoPE) | **`56.8 ms` (256×256) / `220 ms` (640×320)** | `0 MiB` permanent VRAM (pinned DDR5); `cosine=0.9999990`, `max_err=0.0012` vs. FP32 ref; `114–127 tok/s` visual QA with DFlash2 |

### Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (256K Context + Optional `--abliterate`)

| Benchmark | Result (`squid7800xt`, Native ModelOpt NVFP4 + QAT NVFP4 Global KV) | Notes |
| :--- | :---: | :--- |
| Cold model load (5 shards, `16.2 GiB`) | **6.69 – 7.98 s** (`13.94 GiB` VRAM, **`0.000 GiB` spill**) | `embed_tokens` (`0.705 GiB`) zero-copy in pinned DDR5; DFlash-2 loads in `~0.85–1.1 s` |
| Decode without MTP (`B=1`, `--mtp 0`) | **25.76 tok/s** (`pos=150`) · **24.8 tok/s** (`pos=1K`) | All 52 dense layers + LM head (`13.892 GiB`) + RT/SWA KV (`108 MiB`) 100% in VRAM |
| Speculative decode (`B=16` WMMA, `--mtp 15`) | **30.90 tok/s** (512-tok Python RB-Tree, `AL=4.73`) · **38.17 tok/s** (SSE) | **128/128 bit-exact** `dflashcheck` greedy parity; specialized 3-kernel software-pipelined WMMA trio (`16×32×64`, `16×64×64`, `16×64×128`) |
| Prefill (`B=64` WMMA) | **397.7 tok/s** raw (`257–274 tok/s` end-to-end) | `42,199`-token prompt prefilled cleanly across 3×16K NVFP4 chunks |
| 256K Long Context (`--ctx 262144`, tiered 16K NVFP4 KV) | **15.4 tok/s** (`64K`) · **11.4 tok/s** (`128K`) · **7.6 tok/s** (`260K`) | **100% verbatim NIAH passkey retrieval** (`OBSIDIAN-7492-FALCON`) at **42,199 tokens** (20× past SWA-2048) |
| Zero-weight-edit `--abliterate` (GGUF control vector) | **51 unit refusal directions** (`1.32 MiB` VRAM, **0 weights modified**) | Supports `--abliterate [scale|path[:scale]]` + `--abliterate-clamped` (one-sided 0-KLD projection); live OpenAI SSE `reasoning_content` split verified |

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

Output binary: `zig-out\bin\squid7800xt.exe` (all 51 compiled SPIR-V shaders are embedded directly in the executable).

---

## Usage

### 1. (Optional, Recommended for Qwen4) Pre-Pack Fast-Load `.squid` Cache

Packs Qwen4 per-row INT8 dense weights, FP8 LM head, BF16 embeddings, and all 10,240 NVFP4 routed experts once into `models/swift-qwen4-35b-a3b-nvfp4/qwen4.squid` (`20.01 GiB`, `v3`), cutting subsequent loads from ~51 s to ~8.6 s (PLE shards remain mmap'd directly from safetensors):

```powershell
.\zig-out\bin\squid7800xt.exe pack models/qwen4-35b-a3b-nvfp4
```

Subsequent `serve` / `generate` / `bench` runs automatically detect and load `qwen4.squid` (pass `--no-cache` to bypass it, or `--save-cache` to create it during a normal run).

### 2. Start the OpenAI / `llama.cpp` API Server

```powershell
# Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (256K ctx + optional zero-weight-edit --abliterate)
.\zig-out\bin\squid7800xt.exe serve models/muse-glimmer-1.5-nvfp4 --host 127.0.0.1 --port 8000 --ctx 262144 --mtp 15 --effort xhigh
.\zig-out\bin\squid7800xt.exe serve models/muse-glimmer-1.5-nvfp4 --host 127.0.0.1 --port 8000 --ctx 262144 --mtp 15 --effort high --abliterate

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
- `--no-prefix-cache` — disable the host-RAM prefix cache (12-slot LRU pool on Qwen4, 3-slot on Inkling)
- `--no-cache` / `--save-cache` — bypass or generate the Qwen4 `.squid` weight cache
- `--abliterate [scale|path[:scale]]` / `--abliterate-clamped` — (Muse Glimmer 1.5) zero-weight-edit runtime refusal-direction orthogonalization using a GGUF control vector (defaults to `models/muse-glimmer-1.5-refusal/Muse-Glimmer-1.5-30B-refusal-direction.gguf`, `scale=1.0`); stock model untouched when omitted
- `--prompt-file <path>` — read long prompts (up to 256K tokens) from a UTF-8 file for CLI `generate` / `bench`
- `--vision` / `--no-vision` — preload Qwen4 Vision weights (`852 MiB` pinned DDR5, `0 MiB` VRAM) at startup or disable vision (default: auto-detected & lazy-loaded on first image)
- `--image <path>` — attach one or more local images (PNG/JPEG/WebP/BMP) to `squid7800xt generate` (Qwen4)

Connect any client:
- **Pi / OpenCode / Cline / Cursor / OpenAI SDK:** Base URL `http://127.0.0.1:8000/v1`, Model `qwen4-35b-a3b` or `inkling-2-mini`, API key `none`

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
.\zig-out\bin\squid7800xt.exe dflashcheck models/swift-qwen4-35b-a3b-nvfp4 --ctx 8192
.\zig-out\bin\squid7800xt.exe sccheck models/swift-qwen4-35b-a3b-nvfp4 --ctx 8192 --mtp 7
.\zig-out\bin\squid7800xt.exe prefixcheck models/swift-qwen4-35b-a3b-nvfp4 --ctx 8192 --mtp 7
.\zig-out\bin\squid7800xt.exe visioncheck models/swift-qwen4-35b-a3b-nvfp4 --image screenshot.png
```

> **Tip for maximum VRAM / hot-expert capacity:** on Windows the desktop compositor reserves ~1.6–1.8 GiB of VRAM on the display GPU. Driving your monitor from the CPU's iGPU frees that VRAM for larger contexts (Inkling 128K all-experts-in-VRAM) and higher Qwen4 hot-expert cache residency.

---

## Project Layout

```text
build.zig              # Zig + glslang SPIR-V 1.6 build pipeline (embeds all 51 compute shaders)
src/
  main.zig             # CLI entry point (ceilings, pack, load, generate, bench, profile, longctx, prefixcheck, sccheck, attncheck, dflashcheck, visioncheck, score, kld, calibrate-experts, serve)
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
  qwen4_weights.zig    # INT8/FP8/NVFP4 loader, Frequency-Pre-Seeded Dynamic LRU Expert Cache, mmap PLE tables, .squid v3 packer/loader
  qwen4_dflash.zig     # DFlash2 5-layer block-diffusion drafter + bilinear candidate path selector
  qwen4_engine.zig     # Pre-recorded B=1/8/64/1024 super-chunk & Dinkelbach adaptive verify/commit engine + 12-slot LRU prefix pool + GPU profiler
  qwen4_tokenizer.zig  # Zero-malloc Qwen4 tiktoken BPE tokenizer (248,320 vocab)
  qwen4_vision.zig     # Zero-dependency Win32 WIC image loader + 27L BF16 ViT + 16-slot encoded image cache
  qwen4_server.zig     # Zero-malloc Winsock2 OpenAI + llama.cpp server + Qwen4 XML tools & multimodal vision
  # Muse Glimmer 1.5 30B NVFP4 + DFlash-2 backend
  muse_constants.zig   # Comptime-verified Muse Glimmer 1.5 (52L SWA/Global) & DFlash-2 (block_size=16) geometry
  muse_weights.zig     # Native ModelOpt NVFP4 loader, fused QKVG & MLP Gate+Up, pinned-DDR5 embeddings, GGUF --abliterate loader
  muse_dflash.zig      # DFlash-2 5-layer block-diffusion drafter + raw-logit bilinear candidate path selector + Coupled Gumbel-Max
  muse_engine.zig      # Tiered 16K-chunk QAT NVFP4 Global KV (256K+), 3-kernel pipelined B=16 WMMA trio, zero-spill 8-Wave64 FlashAttention
  muse_tokenizer.zig   # Zero-malloc o200k_base BPE tokenizer & Muse Glimmer 1.5 chat template (low/medium/high/xhigh)
  muse_server.zig      # Zero-malloc Winsock2 OpenAI HTTP/SSE server with to=self reasoning_content split
shaders/               # 58 GLSL 4.60 / SPIR-V 1.6 compute shaders + 2 shared headers (common.glsl, nvfp4_scale_search.glsl)
THEORY.md              # RX 7800 XT roofline & memory-budget model
ROADMAP.md             # Current baseline, completed tracks, and prioritized next steps
ledger.jsonl           # Machine-readable experiment results (Exps 0-28)
```
