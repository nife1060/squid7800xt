# ROADMAP.md — Qwen4-35B-A3B next steps (Tracks 6–10)

Rule for every track: **A** faster at ≥ equal context & quality, **B** more context at ≥ equal speed & quality, or **C** better quality at ≥ equal speed & context. Lossy shortcuts (prompt-skip, route-tail-skip, W4A4, sub-4-bit trellis experts) are out of scope.

## Baseline (`profile`, `--ctx 8192 --mtp 7`, 2026-12-11)

| Stage | B=1 decode | B=8 verify | B=64 prefill |
| :--- | ---: | ---: | ---: |
| Total | `13.18 ms` | `41.57 ms` | `138.95 ms` (`460.6 tok/s`) |
| MoE (`moe_up` + `moe_down`) | `4.76 ms` (36%) | `24.88 ms` (60%) | `91.23 ms` (66%) |
| `hc_read` + `gdn_proj` | `3.47 ms` | `8.61 ms` | `19.65 ms` |
| `lm_head` | `1.12 ms` (~roofline) | `1.59 ms` | — |

B=1 byte roofline ≈ `5.3 ms` (experts `566 MB` + dense `~1.1 GB` + FP8 head `0.5 GB` @ `532 GB/s`, plus ~4% expert misses over PCIe) → decode runs at ~40% of roofline.

## Order of work

### Track 6 — Large-chunk expert-grouped WMMA prefill (A, lossless) — **next**
- Problem: `qwen4_moe_prefill_b64.comp` is scalar f16 FMA; at B=64 each routed expert sees ~2 tokens, so every chunk re-reads ~87% of the 17 GiB bank for almost no math.
- Plan: prefill chunks of 512–2048 tokens; route all tokens, build per-expert token lists (count → prefix-sum → scatter), run `VK_KHR_cooperative_matrix` grouped GEMM per expert (gate+up SwiGLU, then down with weighted scatter-add). Stream cold experts from DDR5 once per chunk per layer. Dense projections/GDN/QSA move to the same larger chunk where scratch allows.
- Target: `≥ 2,000 tok/s` cold prefill (from `405`), bit-close logits vs B=64 path (`dflashcheck`/`score` parity), no decode regression.

### Track 7 — Qwen4 KLD quality harness (C, prerequisite)
- `score.zig` only reports PPL/top-1 for Qwen4. Add KLD vs a BF16 reference (top-k logits stored once), paired bootstrap CIs, per-category breakdown (chat / code / reasoning / tools / long). Optionally align with basalt's public `jesdga/basalt-kld-bases` for a cross-engine number (basalt NVFP4 pack: `0.0721`).

### Track 8 — Next-layer expert prefetch (A, lossless)
- Apply layer `l+1`'s router to layer `l`'s hidden state, promote predicted VRAM misses on the transfer queue while layer `l` computes. Wrong predictions fall back to today's zero-copy path.
- Target: cut B=8 verify MoE (`24.9 ms`, ~3× roofline) and raise effective hit rate; each 1% hit rate ≈ 2 ms per verify.

### Track 9 — Host-tier QSA KV with selected-block gather (B)
- QSA attends to only top-512 blocks (2,048 tok). Keep indexer K (`0.64 KiB/tok`) + recent window + a selected-block LRU in VRAM; main Q4_1 K/V in pinned DDR5 (gather ≈ `13 MB/tok`, ≤ `0.6 ms`).
- Target: 256K–1M context with 64K-level expert residency and ≤ 5% decode cost; freed VRAM can upgrade KV to int8 (C).

### Track 10 — Smaller wins
- **Dense GEMV at B=1/B=8 (A):** split-K / Grid.y for narrow rows (`hc.down [256, 8192]`), fuse HC read + GDN proj; target −1.5–2 ms/token.
- **Dense precision (C, after Track 7):** per-group sensitivity sweep; promote only sensitive dense groups to int8/FP8 rows, or GPTQ-style error-feedback NVFP4 scales (zero runtime cost).
- **FWHT-256 rotated Q4_1 KV (C):** same bytes, lower quantization error; inverse-rotate V output.
- **DFlash2 draft vocab + context rows (A):** reuse Inkling's draft-vocab path for the drafter head.
- **Cost-model draft length (A):** pick B ∈ {1..8} per window from draft confidence and measured per-B cost.
- **Tree verification for DFlash2 (A, harder):** verify a small top-16 tree per B=8 pass; needs per-branch GDN state.

Not pursued: re-quantizing experts (RadixArk NVFP4 already beats a BF16-route conversion per basalt, `0.0196` vs `0.0230` KLD), STQ-Trellis 3.0 bpw (KLD `0.133` vs `0.072`).
