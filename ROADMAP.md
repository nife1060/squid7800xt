# ROADMAP.md — Qwen4-35B-A3B & Swift next steps

Rule for every track: **A** faster at ≥ equal context & quality, **B** more context at ≥ equal speed & quality, or **C** better quality at ≥ equal speed & context. Lossy shortcuts (prompt-skip, route-tail-skip, W4A4, sub-4-bit trellis experts) are out of scope.

## Current Baseline (v2 all-FP8 dense + Swift NVFP4A16-4o6, RX 7800 XT, 2026-12-12)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Quality (`kld_ref_ctx5120_every10`, 25,854 rows) | **KLD `0.07097`**, top-1 **`93.95%`**, PPL **`1.0532`** | Beats basalt NVFP4 (`0.072` / `93.7%`); within `+0.0056` of full BF16 dense (`0.06534`) |
| Dense VRAM / LRU residency | `2.19 GiB` / **`164–167/256`** VRAM experts | `98.3–99.0%` warm LRU hit rate; `.squid` v2 (`20.01 GiB`) loads in `10.15–11.05 s` |
| Swift `bench` (`256 tok`, `xhigh`, `mtp=7`) | **`103.09 tok/s`** median / **`109.27 tok/s`** warm | `AL=3.11`, `acc=46.5%`; `T=0.7` Coupled Gumbel-Max: **`96.98 / 100.79 tok/s`** (`AL=2.74`) |
| Swift `bench` (`256 tok`, `mtp=0`) | **`76.19 tok/s`** median (`76.24 tok/s` warm) | Base `bench` (`xhigh`, `mtp=7`): `97.61 / 101.80 tok/s` (`AL=2.83`) |
| Stage profile (`Base`, `--ctx 8192 --mtp 7`) | `B=1: 15.79 ms` · `B=4: 29.73 ms` · `B=8: 50.71 ms` | `B=1` MoE `4.98 ms`, `hc_read+gdn_proj 5.12 ms`; `B=8` MoE `29.98 ms` (59%), `hc_read+gdn_proj 10.63 ms` |
| Cold prefill (`B=64` / `1,024`-tok super-chunk) | `~330–372 tok/s` `B=64` / `~800–1,000 tok/s` super-chunk | `sccheck` bit-exact (`0/66,179,072` differing bytes) on both Base and Swift |

## Completed (Tracks 6p1, 7, 8)

- **Track 6 phase 1 (Exp 21):** Layer-major `16×64` super-chunk prefill + expert-grouped `qwen4_moe_wmma.comp` (`385 → 678 tok/s` cold, `~1,007 tok/s` super-chunk, bit-exact `sccheck`).
- **Track 7 — KLD harness & per-row FP8 dense upgrade (Exps 22–23):** Fixed `SQUID_DENSE_BF16` bit-8 null `s_addr` fault in `qwen4_hc_up_mix.comp` + BF16 `dense_est` reserve; attributed the entire `0.143 → 0.065` gap to dense NVFP4 rounding (**QSA `-0.0271`**, **HC `-0.0235`**, **GDN `-0.0163`**, Shared `-0.0032`, PLE `-0.0013`). Built `linear_fp8.comp`, `linear_wmma_fp8.comp`, and FP8 mode in `qwen4_hc_up_mix.comp` (`default_dense_fp8_mask=31`, `squid_version=2`) → smoke KLD **`0.07097`** (`dKLD -0.07236`), top-1 **`93.95%`**.
- **Track 8 — `Swift-Qwen4-35B-A3B` integration (Exp 23):** Downloaded & SHA256-verified `AdrienBrault/Swift-Qwen4-35B-A3B-NVFP4A16-4o6` (`43.67 GiB`, 47 shards). Added auto-detected `compressed-tensors` NVFP4 (`weight_packed` + `1/weight_global_scale`), BF16 + F32 PLE `weight_scale`, dynamic `/props` `model_path`, and automatic `swift-qwen4-35b-a3b` + `--effort xhigh` defaults. Base `DFlash2` transfers seamlessly (equal or higher `AL` than Base); vision QA & `mtp=0`/`mtp=7` parity verified.

---

## Active Order of Work

### 1. Frequency-Sorted Static Expert Pre-Seeding (A — quick win, zero runtime cost)
- Problem: VRAM loads experts `[0..163]` in arbitrary index order, so cold Run 1 starts at `58 tok/s` (`89.2%` LRU hit, `832` promotions) vs warm Run 3's `109 tok/s` (`98.3%`).
- Plan: Record global per-layer expert activation frequencies once (over coding + reasoning traces / `basalt-quality-v2`) and store the top-`vpl` hottest experts first in VRAM at `.squid` load time.
- Target: Turn 1 starts at `~96–97%` LRU hit rate (`+20–30 tok/s` on cold/short turns, faster cold prefill).

### 2. Dense Decode Recovery & `INT8` vs `FP8` Sweep (A + C)
- Problem: Upgrading dense weights to FP8 added `+2.5 ms` at `B=1` (`13.2 → 15.8 ms`) and `+2.0 ms` at `B=8` (`hc_read + gdn_proj = 10.6 ms`). `hc.down [256, 8192]` currently launches only 16 WGs on 60 CUs at `B=1..8`, and shared-input GDN/QSA projections execute as 4 separate dispatches.
- Plan:
  - Add 4-way split-K (`B=1`) and `Grid.y` tiling (`B=4/8`) for narrow-row `hc.down [256, 8192]`.
  - Concatenate shared-input dense projections at pack time (`gdn.in_proj_{qkv,z,a,b}` and `qsa.{q,k,v,idx_qk}_proj`) to cut ~120 dispatches/barriers per step and lift CU occupancy on `k_proj`/`v_proj`.
  - Benchmark **per-row `INT8` (`i8`)** dense weights against per-row `FP8 E4M3`: identical `1.0 B/param` (`2.19 GiB` VRAM), 7 mantissa bits vs 3 (target KLD `0.071 → ~0.066`, matching BF16), and register-direct `i8 → f16` unpack with zero 256-entry LDS LUT lookups.

### 3. Verify Bottleneck (`B=8` `moe_up`) & Cost-Model Adaptive Verify (A)
- Problem: `B=8` `moe_up` is `29.2 ms` (59% of verify time, ~3× off byte roofline), and the fixed `spec_threshold=0.35` frequently pays `46.5 ms` for `B=8` when `B=4` (`28.3 ms`) yields higher `E[accepted] / ms` at Swift's `AL ≈ 3.1` (`2.74` at `T=0.7`).
- Plan:
  - Profile and optimize `moe_up.comp` (`SPEC_B=8`): isolate uncached `x_buf` loads, persistent WG imbalance across cold PCIe experts, and `tmask` branch overhead.
  - Replace fixed `spec_threshold` with a calibrated expected-tokens-per-ms selector across `B ∈ {1, 2, 4, 8}` using measured verify timings and draft survival probabilities.
  - Explore Swift-tuned `DFlash2` (community release or lightweight 5-layer fine-tune on Swift `<think>` trajectories) to push `AL` from `~3.1 → 4.5–5.0+` (`~140–160+ tok/s`).

### 4. Track 6 Phase 2 — `B=N` Super-Chunk Dense Prefill (A)
- Problem: With FP8 dense, `hc_read + gdn_proj + qsa_proj` in `B=64` views takes `31.6 ms/64 tok` (`~505 ms` / 1,024-tok super-chunk, >55% of prefill).
- Plan: Run per-token dense projections (`hc_read`, `gdn_proj`, `qsa_proj`, `out_proj`, `router`, shared expert) across the full super-chunk (`B=1024`) reusing weight tiles across `16×64` M-tiles; keep only conv/GDN-state/QSA attention sequential. Tune WMMA MoE (`~190 ms` up, `~94 ms` down).
- Target: `≥ 1,800–2,200 tok/s` cold prefill (`32K` prompt in `~15 s`).

### 5. Agentic Polish & Full Verification (A + C)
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
