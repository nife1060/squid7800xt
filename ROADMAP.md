# ROADMAP.md — Qwen4-35B-A3B & Swift next steps

Rule for every track: **A** faster at ≥ equal context & quality, **B** more context at ≥ equal speed & quality, or **C** better quality at ≥ equal speed & context. Lossy shortcuts (prompt-skip, route-tail-skip, W4A4, sub-4-bit trellis experts) are out of scope.

## Current Baseline (v3 all-INT8 dense + concat GDN/QSA + split-K HC + pre-seeded LRU, RX 7800 XT, 2026-12-12)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Quality (`kld_ref_ctx5120_every10`, 25,854 rows) | **KLD `0.06818`**, top-1 **`94.10%`**, PPL **`1.0502`** | Beats basalt NVFP4 (`0.072` / `93.7%`) and FP8 v2 (`0.07097` / `93.95%`); within `+0.0028` of full BF16 dense (`0.06534`) |
| Dense VRAM / LRU residency | `2.19 GiB` / **`162–166/256`** VRAM experts | Pre-seeded via `expert_order.bin`: **`94.9–97.7%`** Turn-1/Run-1 hit, `98.8–99.2%` warm; `.squid` v3 (`20.01 GiB`) loads in **`8.55–8.78 s`** (`2.28–2.34 GiB/s`) |
| Swift `bench` (`256 tok`, `xhigh`, `mtp=7`) | **`118.83 tok/s`** median / **`119.20 tok/s`** warm | `AL=3.11`, `acc=44.8%`; `T=0.7` Coupled Gumbel-Max: **`105.96 / 106.68 tok/s`** (`AL=2.74`) |
| Swift `bench` (`256 tok`, `mtp=0`) | **`77.76 tok/s`** median (`77.79 tok/s` warm) | Base `bench` (`xhigh`, `mtp=7`): **`97.21 / 98.01 tok/s`** (`25.26 ms/step` at `AL=2.48`) |
| Stage profile (`Swift`, `--ctx 8192 --mtp 7`) | `B=1: 14.15 ms` · `B=4: 22.56 ms` · `B=8: 33.26 ms` | `B=1` `hc_read 1.57 ms`, `gdn_proj 3.06 ms`, MoE `3.80 ms`; `B=8` `hc_read 2.86 ms` (was `6.57 ms`), MoE `18.07 ms` (52%) |
| Prefill (`B=64` WMMA / `1,024`-tok super-chunk) | **`502.8 tok/s`** `B=64` / **`960.1 tok/s`** super-chunk | Cold `2,786`-tok WikiText-2 prefill: `660+ tok/s`; `sccheck` bit-exact (`0/66,179,072` differing bytes) |

## Completed (Tracks 6p1, 7, 8, Pre-Seeding, Dense INT8/Split-K/Concat)

- **Track 6 phase 1 (Exp 21):** Layer-major `16×64` super-chunk prefill + expert-grouped `qwen4_moe_wmma.comp` (`385 → 678 tok/s` cold, `~1,007 tok/s` super-chunk, bit-exact `sccheck`).
- **Track 7 — KLD harness & per-row FP8 dense upgrade (Exps 22–23):** Fixed `SQUID_DENSE_BF16` bit-8 null `s_addr` fault in `qwen4_hc_up_mix.comp` + BF16 `dense_est` reserve; attributed the entire `0.143 → 0.065` gap to dense NVFP4 rounding (**QSA `-0.0271`**, **HC `-0.0235`**, **GDN `-0.0163`**, Shared `-0.0032`, PLE `-0.0013`). Built `linear_fp8.comp`, `linear_wmma_fp8.comp`, and FP8 mode in `qwen4_hc_up_mix.comp` (`default_dense_fp8_mask=31`, `squid_version=2`) → smoke KLD **`0.07097`** (`dKLD -0.07236`), top-1 **`93.95%`**.
- **Track 8 — `Swift-Qwen4-35B-A3B` integration (Exp 23):** Downloaded & SHA256-verified `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` (`43.67 GiB`, 47 shards). Added auto-detected `compressed-tensors` NVFP4 (`weight_packed` + `1/weight_global_scale`), BF16 + F32 PLE `weight_scale`, dynamic `/props` `model_path`, and automatic `swift-qwen4-35b-a3b` + `--effort xhigh` defaults. Base `DFlash2` transfers seamlessly (equal or higher `AL` than Base); vision QA & `mtp=0`/`mtp=7` parity verified.
- **Frequency-Sorted Static Expert Pre-Seeding (Exp 24):** Added `calibrate-experts` subcommand (LM-head-free super-chunk prefill sweep) writing checksummed `expert_order.bin` (`100 KiB` per model) over 410 `basalt-quality-v2` conversations (`264,336` tokens / `84.6M` activations; static top-162 coverage `61.9% → 88.4%`, `+26.5 pp`). Added rank-ordered initial LRU ticks (evicts coldest pre-seeded expert first) and cross-layer 40-expert coalesced `.squid` v2 streaming (zero seeks, load `10.5–11.7 s → 8.57–8.80 s`). Cold Turn 1 (`generate`): Swift `76.25 → 99.59 tok/s` (`+23.3 tok/s`, LRU hit `80.1% → 94.9%`), Base `71.28 → 92.20 tok/s` (`+20.9 tok/s`, hit `80.7% → 94.8%`), held-out 64-tok math turn `89.83 → 120.43 tok/s` (`+30.6 tok/s`), cold `mtp=0` `62.89 → 72.37 tok/s` (`96.5%` hit), cold 2,786-tok WikiText-2 prefill `375.8 → 660.1 tok/s` (`1.76×`), `bench` median `104.09 → 108.92 tok/s` (Swift) / `101.76 tok/s` (Base), bit-exact `sccheck` & token outputs.
- **Dense Decode Recovery & Per-Row `INT8` Upgrade (Exp 25):** Built register-direct per-row symmetric INT8 dense kernels (`linear_i8.comp`, `linear_wmma_i8.comp`, `qwen4_hc_up_mix.comp` mode 3, packer mode 3; zero LDS LUTs, `X/16` prescale with exact integer FP16 weights). Added deterministic 4-way split-K (`Grid.z=4`) + `Grid.y=2` (`B=8`) on narrow `hc.down [256, 8192]` fused directly into `qwen4_hc_up_mix`'s `s_mid` load (zero extra dispatches/atomics/barriers), cutting `hc_read` by **`2.30×`** at `B=8` (`6.57 → 2.86 ms`), **`1.80×`** at `B=4` (`4.17 → 2.32 ms`), and **`1.29×`** at `B=1` (`2.03 → 1.57 ms`). Concatenated shared-input projections at pack time (`gdn.in_proj_qkvz [12288,2048]`, `gdn.in_proj_ab [64,2048]`, `qsa.qkv_idx_proj [9856,2048]` — 90 fewer dispatches/step, full WMMA for QSA `k`/`v`/`idx` at `B=64`) and bumped `.squid` to `v3` (`default_dense_i8_mask=31`, same `2.19 GiB` VRAM). Result: smoke KLD **`0.07097 → 0.06818`** (`dKLD -0.00279`, top-1 **`94.10%`**, PPL **`1.0502`**, statistically significant improvement on both `chat` and `code`), Swift `bench` **`108.92 → 118.83 tok/s`** median / **`119.20 tok/s`** warm (`+9.9 tok/s`), `T=0.7` **`96.98 → 105.96 tok/s`**, `mtp=0` **`76.19 → 77.76 tok/s`**, `B=64` WMMA **`473.5 → 502.8 tok/s`**, bit-exact `sccheck`.

---

## Active Order of Work

### 1. Verify Bottleneck (`B=8` `moe_up`) & Cost-Model Adaptive Verify (A)
- Problem: `B=8` `moe_up` is `29.2 ms` (59% of verify time, ~3× off byte roofline), and the fixed `spec_threshold=0.35` frequently pays `46.5 ms` for `B=8` when `B=4` (`28.3 ms`) yields higher `E[accepted] / ms` at Swift's `AL ≈ 3.1` (`2.74` at `T=0.7`).
- Plan:
  - Profile and optimize `moe_up.comp` (`SPEC_B=8`): isolate uncached `x_buf` loads, persistent WG imbalance across cold PCIe experts, and `tmask` branch overhead.
  - Replace fixed `spec_threshold` with a calibrated expected-tokens-per-ms selector across `B ∈ {1, 2, 4, 8}` using measured verify timings and draft survival probabilities.
  - Explore Swift-tuned `DFlash2` (community release or lightweight 5-layer fine-tune on Swift `<think>` trajectories) to push `AL` from `~3.1 → 4.5–5.0+` (`~140–160+ tok/s`).

### 2. Track 6 Phase 2 — `B=N` Super-Chunk Dense Prefill (A)
- Problem: With FP8 dense, `hc_read + gdn_proj + qsa_proj` in `B=64` views takes `31.6 ms/64 tok` (`~505 ms` / 1,024-tok super-chunk, >55% of prefill).
- Plan: Run per-token dense projections (`hc_read`, `gdn_proj`, `qsa_proj`, `out_proj`, `router`, shared expert) across the full super-chunk (`B=1024`) reusing weight tiles across `16×64` M-tiles; keep only conv/GDN-state/QSA attention sequential. Tune WMMA MoE (`~190 ms` up, `~94 ms` down).
- Target: `≥ 1,800–2,200 tok/s` cold prefill (`32K` prompt in `~15 s`).

### 3. Agentic Polish & Full Verification (A + C)
- Expand host-RAM prefix cache from `3` slots (`219 MiB`) to an **8–16 slot LRU pool** (`~0.6–1.2 GiB` DDR5, 0 VRAM) for branching tool calls, retries, and multi-agent sessions.
- Move LRU expert promotion swaps onto RX 7800 XT's dedicated Vulkan transfer/SDMA queue to overlap cold promotions with `DFlash2` drafting instead of blocking the graphics queue.
- Run the full 417-conversation `kld` (`--every 1`) sweep to lock in the final full-suite KLD number vs Exp 22's `0.160`.

---

## Deferred / Not Pursued

- **Next-layer speculative expert prefetch (old Track 9):** Warm decode LRU hit rate is already `97.0–99.0%` (`95.6%` on 2048-tok reasoning); <1–2 ms ceiling doesn't justify speculative routing & cross-queue sync complexity. Static pre-seeding + async SDMA covers the real win cleanly.
- **Host-tier QSA KV with selected-block gather (old Track 10):** QSA Q4_1 KV + indexer is only `7.04 KiB/tok` (`0.88 GiB @ 128K`, `1.76 GiB @ 256K`), so 128K–256K already fits comfortably in VRAM. Revisit only if `>256K` contexts become a daily requirement.
- **FWHT-256 rotated Q4_1 KV:** Track 7 measured BF16 KV vs Q4_1 KV at only `dKLD = -0.004`.
- **DFlash2 draft vocab / tree verification:** `draft_block` is only `3.37 ms` (6.7% of cycle), and tree verification adds heavy 60 MiB GDN state branching to a MoE-bandwidth-bound step.
- **Re-quantizing routed experts / STQ-Trellis 3.0 bpw / GGUF dequant paths:** `RadixArk` ModelOpt NVFP4 & `4o6` NVFP4 already deliver `0.071` KLD; sub-4-bit / GGUF paths are out of scope.
