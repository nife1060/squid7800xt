# ROADMAP.md — Qwen4-35B-A3B & Swift

Rule for every track: **A** faster at ≥ equal context & quality, **B** more context at ≥ equal speed & quality, or **C** better quality at ≥ equal speed & context. Lossy shortcuts (prompt-skip, route-tail-skip, W4A4, sub-4-bit trellis experts) are out of scope. Full per-experiment details and A/B numbers live in [`ledger.jsonl`](ledger.jsonl).

---

## Current Baseline (`v3` INT8 dense + `B=N` `uvec4` WMMA prefill + `12×` LRU prefix pool + Dinkelbach verify, RX 7800 XT, 2026-12-13)

| Metric | Value | Notes |
| :--- | ---: | :--- |
| Quality (Full 417 convs / 205,459 rows, up to `32K`) | **KLD `0.07965`** · **top-1 `93.21%`** · **PPL `1.0570`** | **`2.01×` lower KLD** vs. Exp 22 (`0.16026`, `dKLD -0.08060`): `chat` `0.1096`, `code` `0.0176` (`97.39%`), `reason` `0.0215` (`97.35%`), `multi` `0.1316`, `tools` `0.0572`, `long` **`0.0606`** (`2.16×` lower) |
| Swift `bench` (`256 tok`, `xhigh`, `mtp=7`) | **`136.07 tok/s`** median / **`136.27 tok/s`** warm | Run 1 cold **`130.06 tok/s`**, cold `generate` **`142.64 tok/s`**; `T=0.7` Coupled Gumbel-Max: **`131.81 / 136.41 tok/s`**; bit-exact `mtp=0`/`mtp=7` parity (`128/128` `dflashcheck`) |
| Base `bench` (`256 tok`, `mtp=7`) | **`164.75 tok/s`** default / **`145.34 tok/s`** `xhigh` | Warm peak **`166.10 tok/s`** (default) / **`146.18 tok/s`** (`xhigh`); Swift `mtp=0`: **`81.01 tok/s`** |
| Decode stage profile (`Swift`, `--ctx 8192 --mtp 7`) | `B=1: 13.50` · `B=2: 15.53` · `B=4: 19.78` · `B=8: 29.14 ms` | `draft_block`: `3.39 ms`, `cmd_spec_commit`: `0.89 ms`, 40L `moe_micro B=8`: `13.36 ms` |
| Prefill (`B=64` / `1,024`-tok super-chunk `uvec4` WMMA) | **`592–603 tok/s`** `B=64` / **`2,218–2,334 tok/s`** super-chunk | **`2,620 tok/s`** all-VRAM bound (`46.43 TFLOPS` `bench_wmma`); cold `7,281`-tok WikiText-2: **`1,496 tok/s`**; `32K` prefill: **`19.75 s`** (`1,659 tok/s`); `+0` VRAM (`0.25 GiB`); bit-exact `sccheck` |
| Memory, residency & prefix cache | `2.19 GiB` dense · **`155–166/256`** VRAM experts · **`12×` LRU** | Pre-seeded `expert_order.bin` (`94.9–97.7%` Turn-1, `98.8–99.3%` warm); `12`-slot self-contained Host-RAM prefix LRU pool (`0` VRAM, lazy RAM, bit-exact `prefixcheck`); `.squid` v3 loads in **`8.44–8.78 s`** |

---

## Next Up

### 1. Swift-Tuned `DFlash2` Draft Model via SpecForge + Google Colab (A, Optional)
- **Why:** Base `RadixArk/Qwen4-35B-A3B-Dflash2` (5L, `~260M` trainable params, frozen embed/LM head, `3.39 ms`) already transfers well to Swift (`136.1 tok/s`, `AL ≈ 3.0`, vs. Base `xhigh` `145.3 tok/s` and Base default `164.8 tok/s`). Because `RadixArk/Qwen4-35B-A3B-Dflash2` is a **`sgl-project/SpecForge`** artifact (`DFlash2DraftModel` + `training.strategy: dflash` + `specforge export`), warm-start adaptation on Swift trajectories requires no custom PyTorch trainer and zero engine changes (drop-in via `--draft-model <dir>`).
- **Plan (within available 200 Colab compute units, `$0` extra spend):**
  1. **5-min Colab probe (~1–2 units):** Verify H100/A100 80GB entitlement, live burn rate, VM disk headroom (`~235 GB`), and SpecForge loading `Swift-Qwen4-35B-A3B` (NVFP4 + CPU PLE) + `RadixArk/Qwen4-35B-A3B-Dflash2`.
  2. **On-policy Swift trajectories (`5k–8k` samples, `~5–8M` tokens):** Generate locally overnight on RX 7800 XT (`0` Colab units, ~12–16 hr @ `136+ tok/s`) or on Colab H100 (`~25–45` units, ~1.5–2.5 hr).
  3. **Warm-start KL distillation (~45–85 units):** Fine-tune the `~260M` 5-layer drafter + rank-256 bilinear selector for ~1–2 epochs (`~1.5k–3k` steps, ~3–5 hr on H100 80GB), checkpointing to Drive/HF.
  4. **Verify:** A/B benchmark locally via `dflashcheck` (`128/128` parity) and `bench` (`xhigh` + codegen + `T=0.7`).
- **Expected return:** Realistic **`+10 to +20 tok/s`** on Swift `xhigh` (`AL 3.0 → 3.5–3.8`, **`146–155 tok/s`**) and **`+15 to +25 tok/s`** on Swift code/tool calls (`AL 3.8 → 4.5–5.0`, **`158–170+ tok/s`**).

---

## Completed Milestones (`Exps 21–28`)

| Exp | Track | Key Result |
| :--- | :--- | :--- |
| **21** | Track 6 Phase 1 — Super-chunk prefill & WMMA MoE | Layer-major `16×64` super-chunk prefill + `qwen4_moe_wmma.comp` (`385 → 678 tok/s` cold, `~1,007 tok/s` super-chunk, bit-exact `sccheck`). |
| **22–23** | Tracks 7 & 8 — KLD harness, FP8 dense & `Swift-Qwen4-35B-A3B` | Built `eval/kld.py` vs. BF16 reference (`0.16026` baseline); attributed full quality gap to dense NVFP4 rounding; added FP8 dense `v2` (smoke KLD `0.07097`) and `Swift-Qwen4-35B-A3B-NVFP4A16-4o6` (`4o6` compressed-tensors, BF16 PLE, `--effort xhigh` default). |
| **24** | Frequency-sorted static expert pre-seeding | Added `calibrate-experts` + `expert_order.bin` (top-162 coverage `61.9% → 88.4%`) + rank-ordered LRU ticks + coalesced `.squid` streaming (`11.1 → 8.6 s` load, Turn-1 cold decode `+23 tok/s`, cold prefill `1.76×`). |
| **25** | Per-row `INT8` dense (`v3`), `hc.down` split-K & concat projections | Register-direct INT8 dense kernels (zero LDS LUTs), 4-way split-K `hc.down` fused into `qwen4_hc_up_mix` (`2.30×` faster at `B=8`), concatenated GDN/QSA projections (-90 dispatches/step). Smoke KLD `0.07097 → 0.06818` (`94.10%` top-1); Swift `bench` `108.9 → 118.8 tok/s`. |
| **26** | Dedicated MoE verify, Dinkelbach selector & bit-exact parity | ReBAR `table_buf` + `vram_mask`, dedicated `qwen4_moe_up/down.comp` (`B=8` `33.0 → 29.1 ms`), online Renewal-Reward Dinkelbach `{1,2,4,8}` selector, Coupled Gumbel-Max fix, and `precise` `fma()` elimination of `B=1`/`B≥2` drift. Swift `bench` `120.1 → 135.6 tok/s` (`T=0.7`: `131.8`), Base `164.8 tok/s`, `128/128` `dflashcheck`. |
| **27** | Track 6 Phase 2 — `B=N` super-chunk dense prefill & `uvec4` WMMA | Switched WMMA LDS tiles to 128-bit `shared uvec4[]` (`bench_wmma` `17.71 → 46.43 TFLOPS`), `128×128` INT8 WMMA, fused WMMA `hc.up+mix`, zero-spill Wave64 GDN state, 256-WG ExpertTable, `+0` VRAM `32 MiB` `sc_pool`, `KS=64` `1×4` `MT=64` MoE WMMA. Super-chunk `982.5 → 2,333.9 tok/s` (`2,620` all-VRAM), `32K` prefill `19.75 s`, bit-exact `sccheck`. |
| **28** | Agentic `12×` prefix LRU pool, transfer-barrier DMA & full 417-conv KLD | Expanded `Q4PrefixCache` to 12 self-contained Host-RAM LRU slots (GDN + QSA KV + DFlash2 KV, partial-suffix restore, spill-on-switch, bit-exact `prefixcheck`); switched expert promotions to `cmd_transfer_barrier` (`136.07` median, `130.06` Run 1, `142.64` cold gen); completed full 417-conv KLD sweep (**`0.07965`**, **`2.01×` lower** vs. Exp 22, `long` **`0.06063`**). |

---

## Deferred / Not Pursued

- **Dedicated SDMA / multi-queue async expert promotions (tested in Exp 28):** On RX 7800 XT under Windows WDDM, transfer-only SDMA throttled `vkCmdCopyBuffer` to `~4 GB/s` (slowing `draft_block` `3.39 → 5.05 ms`, Run 1 `101.4 tok/s`) and a 2nd ACE compute queue added WDDM preemption overhead (Run 1 `102.6 tok/s`), whereas single-queue `cmd_transfer_barrier` runs at full `~29 GB/s` (`~75 ms` for 683 cold promos; Run 1 `130.06 tok/s`, cold gen `142.64 tok/s`).
- **Next-layer speculative expert prefetch (old Track 9):** Warm decode LRU hit rate is already `97.0–99.0%`; `<1–2 ms` ceiling does not justify speculative routing complexity.
- **Host-tier QSA KV with selected-block gather (old Track 10):** QSA `Q4_1` KV + indexer is only `7.04 KiB/tok` (`0.88 GiB @ 128K`, `1.76 GiB @ 256K`), fitting comfortably in VRAM.
- **FWHT-256 rotated Q4_1 KV:** BF16 KV vs. `Q4_1` KV measured only `dKLD = -0.004` (Track 7).
- **DFlash2 draft vocab / tree verification:** `draft_block` is only `3.39 ms` (`~10%` of cycle), and tree verification adds `60 MiB` GDN state branching to a MoE-bandwidth-bound step.
- **Sub-4-bit trellis / GGUF dequant paths:** `v3` INT8 dense + NVFP4 routed experts already deliver `0.07965` full-suite KLD (`93.21%` top-1); lossy expert re-quantization is out of scope.
