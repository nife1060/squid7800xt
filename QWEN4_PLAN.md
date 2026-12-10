# QWEN4_PLAN.md — Qwen4-35B-A3B + DFlash2 on RX 7800 XT (`squid7800xt`)

Target checkpoints (downloaded into `models/`):
- **Target model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`46.86 GB`, 11 shards, 124,267 tensors; ModelOpt NVFP4 routed experts + FP8 PLE + BF16 dense)
- **Draft model:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB`, 1 file, 81 BF16 tensors; `block_size=8`, `AL=4.66` greedy / `4.35` T=1.0)
- **Reference oracles:** `refs/qwen4/modeling_qwen4_moe.py`, `refs/qwen4/dflash2.py`, `refs/qwen4/dflash2_grouped_causal.py`, `refs/qwen4/dflash2_candidate_selector.py`, `refs/qwen4/basalt_qwen4moe_spec.py`.

---

## 1. Verified Target Architecture (`Qwen4-35B-A3B`)

- **Backbone:** `40` layers (`10 × [3 × linear_attention (GDN), 1 × full_attention (QSA)]`), `hidden = 2048`, `vocab = 248,320`, `max_pos = 1,048,576`, `rms_norm_eps = 1e-6`.
  - **Norm convention:** `Qwen4MoeTextRMSNorm` uses **`(1.0 + weight)`** (Gemma zero-centered) with optional `group_size = 2048`. Only `linear_attn.norm` (`Qwen4MoeTextRMSNormGated`) uses plain **`weight`** (one-centered) + `sigmoid(gate)`.
- **4-Stream Gated Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`):**
  - Initialized by repeating `embed_tokens[tok]` 4× into `[B, 4, 2048]`.
  - Before each attention and MoE block (`attn_hyper_connection`, `mlp_hyper_connection`):
    1. `h_norm = grouped_rms_norm(hyper_in, group=2048) * (1 + hc_norm)`
    2. `mix = sigmoid(up(silu(down(h_norm) / 4.0)))` (`[B, 4, 2048]`)
    3. `sub_in = mean_over_4(mix * h_norm)` (`[B, 2048]`)
    4. `inject_w = 2.0 * sigmoid(block_inject(h_norm) / 4.0)` (`[B, 4]`)
    5. After sublayer produces `y [B, 2048]`: `hyper_out[s] = hyper_in[s] + y * inject_w[s]`.
  - Final `hyper_connection_mixer` runs steps 1–3 (no `block_inject`) before `lm_head`.
- **Layer-1 PLE / Engram (`layers.1.ple`, runs before `attn_hyper_connection`):**
  - `ngram_size = 3`, `heads_per_ngram = 8` → `16` heads (8 bigram + 8 trigram), `ple_embed_dim = 2048` (`128` dims/head).
  - Hash token history `(t, t-1, t-2)` (padded/reset at `eos_token_id = 248044`) via XOR with `layer_multipliers[0..2]`, mod `ngram_heads_vocab_sizes[h]` + `ngram_heads_offsets[h]`.
  - Reads **16 rows × 128 B = 2,048 B/tok** directly from `mmap()`'d shards `00001..00005` (128 contiguous FP8-E4M3 shards × single scalar `weight_scale`).
  - `k = norm_key(key_proj(e))` `[4, 2048]`, `v = value_proj(e)` `[2048]`, `q = norm_query(hyper_in)` `[4, 2048]`, `g = dot(k, q) / sqrt(2048)`, `g = sign(g) * sqrt(max(|g|, 1e-6))`, `gv = sigmoid(g) * v`, `out = gv + silu(dilated_conv1d(norm_conv(gv), k=4, dilation=3))` (state len `9`).
- **30 Gated DeltaNet Layers (`linear_attn`):**
  - `16` key heads, `32` value heads, `head_dim = 128`, `conv_kernel_dim = 4`, `mamba_ssm_dtype = float32` (`60 MiB` total fixed state).
  - `qkv = silu(causal_conv1d(in_proj_qkv(x), k=4))` (`8192` channels: `2048 Q + 2048 K + 4096 V`), `z = in_proj_z(x)` (`4096`), `beta = sigmoid(in_proj_b(x))` (`32`), `g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)` (`32`).
  - L2-norm `q, k` (`eps = 1e-6`), scale `q /= sqrt(128)`, repeat `q, k` 2× across `32` value heads.
  - Recurrence per step: `S *= exp(g)`; `kv = S^T k`; `S += k (v - kv)^T * beta`; `o = S^T q`.
  - Output: `out_proj(rms_norm_gated(o, sigmoid(z)))`.
- **10 Qwen Sparse Attention Layers (`self_attn`, layers `3, 7, ..., 39`):**
  - `16` Q heads, `2` KV heads (`GQA = 8`), `head_dim = 256`, **partial RoPE (`64` dims, `rope_theta = 1e7`)**, `q_proj` packs `[q_h (256), gate_h (256)]` interleaved per head (`8192` total).
  - `q_norm`, `k_norm` (`1 + w` on `256`), partial RoPE on `[0..64)`.
  - **QSA Indexer:** `index_qk_proj` (`640 = (4+1)*128`), `q_layernorm` + RoPE on `4` Q heads; mean-pool `4`-token K blocks → `k_layernorm` + RoPE at block's first token position; score `sum_h(relu(q_h · k_blk)) / sqrt(128)` → top-`512` complete blocks (`2,048` tokens) + incomplete tail (`<= 3` tokens).
  - Output: `o_proj(attn_out * sigmoid(gate))`.
- **40 MoE Layers:**
  - Router `mlp.gate` (`[256, 2048]` BF16) → `softmax` → `top_k = 8` → renormalize (`norm_topk_prob = true`).
  - Routed experts: `256 × (gate_proj [512, 2048], up_proj [512, 2048], down_proj [2048, 512])` — native NVFP4; pack `gate+up` interleaved into `w13` with `[E, 2]` expert scales.
  - Shared expert: `512 × 2048` SwiGLU (`NVFP4` or `BF16`) multiplied by `sigmoid(shared_expert_gate(x))`.
- **Tokenizer:** `tiktoken.model` (`4.83 MB`, `vocab = 248,320`), ChatML (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).

---

## 2. Verified Draft Architecture (`DFlash2DraftModel`)

- `5` causal GQA layers (`hidden = 2048`, `intermediate = 6144`, `16` Q / `2` KV, `head_dim = 128`, `sliding_window = 2048`, `rope_theta = 1e7`, `partial_rotary_factor = 1.0`, `block_size = 8`, `mask_token_id = 248077`).
- Target feature fusion: taps target layers `[19, 23, 27, 31, 35]` → concat `10,240` → `fc [2048, 10240]` → `hidden_norm`.
- Block-local dynamic grouped conv (`attention_conv`, `mlp_conv`, `k = 2`, `group_size = 16`): `base_kernel [2, 2, 2048] + kernel_projection(x) [512, 2048]` before & after each sublayer within the 8-token draft block.
- **Bilinear Candidate Path Selector:** `hidden_projection [256, 2048]`, `predecessor_codebook [248320, 256]`, `successor_codebook [248320, 256]` (`selector_top_k = 16`).
  - Both codebooks (`254.3 MB`) live in **zero-copy pinned DDR5** (only `~64 KB/step` read); remaining weights pack to **`~155 MiB` NVFP4 VRAM** + **`10 MiB` BF16 draft KV**.

---

## 3. RX 7800 XT Memory Budget (`~14.2 GiB` Desktop / `~15.8 GiB` iGPU + `32 GiB` DDR5)

| Region | Placement | Size | Notes |
| :--- | :--- | ---: | :--- |
| Dense attn (30 GDN + 10 QSA + indexer) + 80 HC + 40 shared experts + Layer-1 PLE proj | VRAM (`NVFP4` / `BF16` routers) | `~1.05 GiB` | Always resident |
| LM head (`248,320 × 2048`) | VRAM (`FP8 E4M3`) | `0.47 GiB` | Same Exp-16 quality recipe |
| GDN recurrent state (30L F32) + conv states + scratch | VRAM | `~0.18 GiB` | Constant for all context lengths |
| QSA KV cache (10L × 2 KV × 256, `Q4_1`) + indexer K cache (`FP8`) | VRAM | `~0.42 GiB` @64K / `~0.84 GiB` @128K | Scales smoothly to 256K+ |
| DFlash2 weights (`NVFP4`) + draft KV (`2048` BF16) | VRAM | `~0.17 GiB` | Optional via `--mtp` / `--dflash` |
| **Dynamic LRU Hot-Expert VRAM Cache** | **VRAM** | **`~11.8 – 13.4 GiB`** | Holds **~180–205 / 256** experts/layer → **~95–97% VRAM hit rate** |
| Full Routed Expert Backing Store (all `10,240` experts) | Pinned DDR5 (or `.squid` mmap + pinned cold pool) | `~4.5–5.5 GiB` (cold) or `16.9 GiB` (full) | Async DMA promotion of hot misses (`1.77 MB` = `~70 µs`) |
| `embed_tokens` (`BF16`) + DFlash2 codebooks (`BF16`) | Zero-copy Pinned DDR5 | `1.20 GiB` | `~68 KB/tok` read |
| Layer-1 PLE N-gram Table (`shards 00001..00005`, `FP8`) | **`mmap()` directly on NVMe SSD** | `20.48 GB` disk (`0` VRAM) | Only **`2 KB/tok`** read |

---

## 4. Multi-Model Engine Design (Zero Performance Regression)

**Shared Core + Vulkan Specialization Constants + Explicit Model-Family Backends:**
- **Shared Core (`src/`):** `vulkan.zig`, `vram_arena.zig`, `tiger.zig`, `safetensors.zig` (upgraded to multi-shard + `262,144`-tensor capacity), `server.zig` (model-agnostic HTTP/SSE/OpenAI router), `bench_ceilings.zig`.
- **Shared Shaders (`shaders/`):** Parameterize `linear_nvfp4`, `linear_bf16`, `linear_wmma_nvfp4`, `lm_head_argmax`, `moe_up`, `moe_down`, `route_topk`, `moe_prefill_b64`, `pack_bf16_nvfp4` via Vulkan `constant_id` specialization constants (`SPEC_B`, `SPEC_HIDDEN`, `SPEC_INTERMEDIATE`, `SPEC_EXPERTS`, `SPEC_TOPK`, `SPEC_FLAGS`) — LLPC generates identical machine code to hardcoded constants.
- **Explicit Backends:**
  - `inkling2` (`src/engine.zig` + `src/weights.zig` + `src/constants.zig` — preserved intact behind a clean `Backend` tagged union).
  - `qwen4` (`src/qwen4_constants.zig`, `src/qwen4_weights.zig`, `src/qwen4_engine.zig`, `src/qwen4_tokenizer.zig`, `shaders/qwen4_*.comp`) — auto-selected from `config.json`'s `"model_type": "qwen4_moe"`.

---

## 5. Execution Milestones

- **Milestone 1 (Backend Seam & Shared Infra — Zero Inkling Regression):**
  1. Upgrade `safetensors.zig` to support both single-file and multi-shard (`model.safetensors.index.json`, dynamic/high tensor cap for 125K+ tensors) without breaking Inkling's fast single-file path.
  2. Convert shared shaders (`moe_up.comp`, `moe_down.comp`, `route_topk.comp`, `moe_prefill_b64.comp`, `lm_head_argmax.comp`) to accept architecture dimensions/flags via Vulkan specialization constants (defaulting to Inkling values so zero call-site regressions occur) AND support per-expert indirect address table + dual gate/up expert scales for Qwen4's LRU cache.
  3. Add a clean `ModelArch` detection (`config.json` → `.inkling2` | `.qwen4_moe`) and `Backend` dispatch seam in `main.zig` / `server.zig`.
  4. Build & verify Inkling-2-Mini passes `attncheck` and holds `85+ / 100+ tok/s` with identical greedy output.

- **Milestone 2 (Qwen4-35B-A3B v1 Bring-Up — `B=1` Text-Only + Parity):**
  1. Pre-packed `.squid` weight packer for shards `6..10` (interleaving `gate+up` NVFP4 experts, packing dense BF16 → NVFP4 with scale search, LM head → FP8 E4M3, keeping routers BF16) + direct `mmap()` of shards `1..5` for PLE.
  2. Qwen4 `tiktoken.model` tokenizer + ChatML (`<|im_start|>`, `<think>`, `<tool_call>`).
  3. Qwen4 Vulkan kernels: `qwen4_hc.comp` (4-stream hyper-connections), `qwen4_ple.comp` (Layer-1 PLE gating + dilated conv1d), `qwen4_gdn_decode.comp` (Gated DeltaNet `B=1..8`), `qwen4_qsa_indexer.comp` + `qwen4_attn_tile.comp` (`head_dim=256`, partial RoPE, QSA sparse gather, sigmoid gate), shared expert + 256-expert LRU-cached MoE.
  4. Verify logit parity against `refs/qwen4/modeling_qwen4_moe.py` on test prompts.

- **Milestone 3 (Fast Prefill + Dynamic LRU Cache Tuning + DFlash2):**
  1. Chunked `B=64` WMMA prefill for GDN, QSA, HC, and MoE.
  2. Dynamic LRU VRAM expert cache with async promotion between decode steps (target `>= 95%` VRAM hit rate).
  3. `DFlash2` block-diffusion drafter (`~165 MiB` VRAM, DDR5 codebooks, `block_size=8` verify with `SPEC_B=8` + `PromptLookupIndex`).
  4. Full RX 7800 XT hill-climb & quality eval (`score` + needle-in-a-haystack up to 128K+).

---

## 6. Track 1 RDNA 3 Hill-Climb Results (`Exps 17–20`, RX 7800 XT + 7800X3D)

| Metric | Milestone 3 Baseline | Post-Hill-Climb (Exp 20) | Speedup |
| :--- | ---: | ---: | ---: |
| `B=1` decode (`pos=128`) | `15.40 ms` (`64.9 tok/s`) | **`13.37 ms` (`74.8 tok/s`)** | **+15.3%** |
| `B=1` decode (`pos=65,408` @64K) | `~55.8 ms` (`17.9 tok/s`) | **`14.02 ms` (`71.3 tok/s`)** | **3.98×** |
| `B=4` verify (`pos=128`) | `28.92 ms` | **`25.43 ms`** | **+13.7%** |
| `B=64` prefill (`pos=128`) | `203.23 ms` (`314.9 tok/s`) | **`157.75 ms` (`405.7 tok/s`)** | **+28.8%** |
| `B=64` prefill (`pos=65,408` @64K) | `~308 ms` (`208 tok/s`) | **`180.34 ms` (`354.9 tok/s`)** | **+70.6%** |
| 32K sustained prefill (`longctx`) | `255.5 tok/s` (@4K) | **`412.4 tok/s`** (@32K) | **+61.4%** |
| End-to-end 256-tok codegen (`mtp=7`, warm LRU) | `93.61 tok/s` | **`103.99 tok/s`** | **+11.1%** |
| Sampled `T=0.7` (`mtp=7`, Coupled Gumbel-Max) | fallback to `B=1` (`AL=1.0`) | **Enabled (`AL=2.24`, bit-exact)** | — |

Key changes kept (logged in `ledger.jsonl` Exps 17–20):
- **Exp 17 (`qwen4_qsa_attn.comp`):** O(N) 2-pass 11-bit MSB Radix Top-512 + 4-row-shared `F16Vec2Buf` indexer + GQA-8 shared Split-K Sparse FlashAttention (`64K QSA: 41.0 -> 1.35 ms`, **30.4× faster**).
- **Exp 18 (`qwen4_gdn.comp`):** 512-thread register-resident GDN state (`8 vec4` VGPRs, zero scratch writeback in verify; `B=64 GDN: 33.4 -> 9.86 ms`, **3.39× faster**).
- **Exp 19 (`qwen4_hc_up_mix.comp`, `qwen4_ops.comp`, `qwen4_route_topk.comp`, `qwen4_moe_prefill_b64.comp`):** Fused HC up+mix + fused `shared_add` into `Vec4Buf` `hc_inject` (202 fewer dispatches/barriers), eliminated `my_slot[8]`/`my_rw[8]` scratch spills (`B=8 route_topk: 7.16 -> 0.84 ms`, **8.5× faster**), parallelized 64-WG `route_b64`.
- **Exp 20 (`linear_nvfp4.comp`, `linear_bf16.comp`, `qwen4_dflash.comp`, `lm_head_argmax.comp`, `qwen4_dflash.zig`):** Narrow `B=64` `Grid.y` tiling (`hc_read B=64: 36.5 -> 9.65 ms`, **4.0× faster**), vectorized `cols==8192` BF16 path, GQA-4 2-token tiled draft attention (`5.84 ms` at full 2K window), and Coupled Gumbel-Max Speculative Decoding for `T > 0`. Verified Inkling-2-Mini `attncheck` zero regression (`7.654e-4`).
