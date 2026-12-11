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

### Track 6 — Large-chunk expert-grouped WMMA prefill (A) — **phase 1 done (Exp 21)**
- Finding: real cold prefill (2,775-token prompt) ran at `385 tok/s` with a ~72% expert hit rate; each 64-token chunk touched ~87% of experts and pulled ~4.4 GB of cold experts zero-copy over PCIe (~80% of prefill time).
- Done: layer-major super-chunks (`16×64` + `4×64` tail). Attention/GDN + routing run per 64-token view in order (exact B=64 numerics); one routed-expert pass per layer covers all tokens. New `qwen4_moe_wmma.comp` expert-grouped WMMA GEMM (gate+up + fused SwiGLU, chunked down + deterministic reduce), used for B=64 too so both paths stay bit-identical (`squid7800xt sccheck`).
- Result: `385 → 678 tok/s` cold, `418 → 803 tok/s` warm on 2,775 tokens; `~1,007 tok/s` inside a 1,024-token super-chunk; B=64 `405 → 481 tok/s`; decode unchanged (`12.5 ms` B=1, `38 ms` B=8 verify).
- Next (phase 2): attention/GDN views are now 55% of super-chunk time (`~550 ms` / 1,024 tok) → run the per-token projections (`hc_read`, `gdn_proj`, `qsa_proj`, `out_proj`, router) at B=N with weight tiles reused across M-tiles; keep only conv/state/attention sequential. Tune WMMA MoE (`~190 ms` up, `~94 ms` down per 1,024 tok). Target `≥ 2,000 tok/s`.
- Open: WMMA accumulates in F32 where the scalar kernel used F16 partial sums (single-layer rel_l2 ~4e-4); confirm with Track 7 KLD.

### Track 7 — Qwen4 KLD quality harness (C, prerequisite) — **harness done**
- `squid7800xt kld` + `eval/kld.py` score against basalt's BF16 Qwen4 reference (`jesdga/basalt-quality-v2`, 417 conversations, 205,459 assistant rows) through the real prefill path (or `--kld-path verify`); KLD / top-1 / PPL ratio with conversation-cluster bootstrap CIs per category and paired dKLD between runs.
- Baseline (Exp 21 build): KLD `0.160` [0.146, 0.175], top-1 `90.1%`, PPL ratio `1.150` vs basalt's NVFP4 pack `0.072` / `93.7%`. WMMA vs scalar MoE: dKLD `-0.0003` (no effect); BF16 KV: `-0.004`; error flat over position.
- Next: attribute the gap. Suspect load-time NVFP4 rounding of the BF16 dense weights (basalt keeps them int8-row). `SQUID_DENSE_BF16=<mask>` keeps groups in BF16 for ablation; run one group at a time (all groups at once crashed the machine).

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
