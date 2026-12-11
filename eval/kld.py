"""Qwen4 KLD harness (Track 7): squid7800xt vs. the BF16 Qwen4-35B-A3B reference from basalt-quality-v2.

Reference: huggingface.co/datasets/jesdga/basalt-quality-v2, qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors
(417 conversations: chat / code / reason / multi-* / tools / long; assistant turns generated greedily by BF16
Qwen4 in vLLM; per scored row the top token log-probs until cumulative p >= 1 - 1e-6, at most 256, plus the
leftover mass). Put it in eval/data/basalt-quality-v2/ (sha256 6ad492ae...3957).

  python -I eval/kld.py prepare [--max-context 5120] [--every 1]   # -> eval/out/kld_ref*.qkld
  python -I eval/kld.py run --tag NAME [--path prefill|verify]      # -> eval/out/kld_NAME.bin
  python -I eval/kld.py report --tag NAME [--vs OTHER]              # KLD / top-1 / PPL ratio with 95% CIs

KLD is KL(ref || ours) over the reference's listed tokens plus one leftover bucket on both sides (the same
coarsening as basalt's quality suite; ours' logits are full-vocab, so no test-side bound is needed). The
coarsening can only lower KL, by at most the reference's leftover mass (median ~1e-6).
CIs come from a cluster bootstrap over conversations.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ROOT, "eval", "data", "basalt-quality-v2")
REF_FILE = os.path.join(REF_DIR, "ref_qwen4_35b_assistant.safetensors")
REF_SHA256 = "6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957"
OUT = os.path.join(ROOT, "eval", "out")
EXE = os.path.join(ROOT, "zig-out", "bin", "squid7800xt.exe")
MODEL_DIR = os.path.join(ROOT, "models", "qwen4-35b-a3b-nvfp4")


def load_ref():
    with open(REF_FILE, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        dt = {"I64": "<i8", "I32": "<i4", "F32": "<f4", "U8": "u1"}
        arr = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            arr[k] = np.frombuffer(f.read(b - a), dtype=dt[v["dtype"]])
    meta = hdr["__metadata__"]
    arr["conv_ids"] = json.loads(meta["ids"])
    return arr


def category(cid):
    c = cid.rsplit("-", 1)[0]
    return "multi" if c.startswith("multi") else c


def subset_name(a):
    return f"kld_ref_ctx{a.max_context}_every{a.every}"


def select_convs(ref, max_context, every):
    co = ref["conv_off"]
    lens = np.diff(co)
    sel = [i for i in range(len(lens)) if lens[i] <= max_context]
    if every > 1:  # stratified thinning: every k-th conversation within each category
        by_cat = {}
        for i in sel:
            by_cat.setdefault(category(ref["conv_ids"][i]), []).append(i)
        sel = sorted(i for v in by_cat.values() for i in v[::every])
    return sel


# ---------------------------------------------------------------- prepare
def cmd_prepare(a):
    import hashlib
    h = hashlib.sha256()
    with open(REF_FILE, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    if h.hexdigest() != REF_SHA256:
        sys.exit(f"reference sha256 mismatch: {h.hexdigest()}")
    ref = load_ref()
    co, ro = ref["conv_off"], ref["row_off"]
    sel = select_convs(ref, a.max_context, a.every)
    conv_off, row_off, toks, ids = [0], [0], [], []
    for ci in sel:
        t0, t1 = co[ci], co[ci + 1]
        toks.append(ref["tokens"][t0:t1])
        r = ro[t0:t1 + 1]
        ids.append(ref["topk_ids"][r[0]:r[-1]])
        row_off.extend((r[1:] - r[0] + row_off[-1]).tolist())
        conv_off.append(conv_off[-1] + (t1 - t0))
    toks = np.concatenate(toks).astype("<i4")
    ids = np.concatenate(ids).astype("<i4")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, subset_name(a) + ".qkld")
    with open(path, "wb") as f:
        f.write(b"QKLD" + struct.pack("<IQQQ", 1, len(sel), len(toks), len(ids)))
        f.write(np.asarray(conv_off, "<i8").tobytes())
        f.write(np.asarray(row_off, "<i8").tobytes())
        f.write(toks.tobytes())
        f.write(ids.tobytes())
    json.dump({"convs": [int(i) for i in sel], "max_context": a.max_context, "every": a.every},
              open(path + ".json", "w"))
    max_len = int(np.diff(conv_off).max())
    print(f"{len(sel)} conversations, {len(toks)} tokens (max {max_len}), "
          f"{int((np.diff(row_off) > 0).sum())} scored rows, {len(ids)} ref ids -> {path}")


# ---------------------------------------------------------------- run
def cmd_run(a):
    path = os.path.join(OUT, subset_name(a) + ".qkld")
    if not os.path.exists(path):
        sys.exit(f"missing {path}; run prepare first")
    with open(path, "rb") as f:
        n_conv, n_tok, _n_ids = struct.unpack("<QQQ", f.read(32)[8:32])
        conv_off = np.frombuffer(f.read(8 * (n_conv + 1)), "<i8")
    ctx = int(np.diff(conv_off).max()) + 128
    out = os.path.join(OUT, f"kld_{a.tag}.bin")
    cmd = [EXE, "kld", MODEL_DIR, "--tokens", path, "--out", out, "--ctx", str(ctx), "--kld-path", a.path] + a.extra.split()
    print(" ".join(cmd), flush=True)
    env = dict(os.environ)
    subprocess.run(cmd, check=True, env=env)
    json.dump({"subset": subset_name(a), "path": a.path, "extra": a.extra}, open(out + ".json", "w"))


# ---------------------------------------------------------------- report
def score(tag):
    out = os.path.join(OUT, f"kld_{tag}.bin")
    info = json.load(open(out + ".json"))
    sub = json.load(open(os.path.join(OUT, info["subset"] + ".qkld.json")))
    ref = load_ref()
    co, ro = ref["conv_off"], ref["row_off"]
    ours = np.fromfile(out, dtype="<f4")
    ours_i = ours.view("<i4")
    kl, top1, nll_o, nll_r, conv = [], [], [], [], []
    o = 0
    for k, ci in enumerate(sub["convs"]):
        t0, t1 = co[ci], co[ci + 1]
        for g in range(t0, t1):
            r0, r1 = ro[g], ro[g + 1]
            if r1 == r0:
                continue
            n = r1 - r0
            our_top1 = ours_i[o]
            lp_true = ours[o + 1]
            lp_o = ours[o + 2:o + 2 + n].astype(np.float64)
            o += 2 + n
            lp_r = ref["topk_lp"][r0:r1].astype(np.float64)
            p_r = np.exp(lp_r)
            left_r = float(ref["leftover"][g])
            left_o = max(1.0 - float(np.exp(lp_o).sum()), 1e-30)
            d = float((p_r * (lp_r - lp_o)).sum())
            if left_r > 0.0:
                d += left_r * (math.log(left_r) - math.log(left_o))
            kl.append(d)
            ids = ref["topk_ids"][r0:r1]
            top1.append(our_top1 == ids[0])
            nll_o.append(-lp_true)
            hit = np.nonzero(ids == ref["tokens"][g + 1])[0]
            nll_r.append(-lp_r[hit[0]] if len(hit) else -math.log(max(left_r, 1e-30)))
            conv.append(k)
    assert o == len(ours), (o, len(ours))
    cats = [category(ref["conv_ids"][ci]) for ci in sub["convs"]]
    return {
        "kl": np.asarray(kl), "top1": np.asarray(top1, np.float64), "nll_o": np.asarray(nll_o),
        "nll_r": np.asarray(nll_r), "conv": np.asarray(conv), "cats": cats, "info": info,
    }


def cluster_boot(values_by_conv, weights_by_conv, n=2000, seed=0):
    """Mean of a per-row metric with a conversation-cluster bootstrap: returns (mean, lo, hi)."""
    s = np.asarray(values_by_conv)
    w = np.asarray(weights_by_conv, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    boots = s[idx].sum(1) / np.maximum(w[idx].sum(1), 1)
    return s.sum() / w.sum(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def per_conv_sums(x, conv, n_conv):
    return np.bincount(conv, weights=x, minlength=n_conv), np.bincount(conv, minlength=n_conv)


def cmd_report(a):
    r = score(a.tag)
    other = score(a.vs) if a.vs else None
    n_conv = len(r["cats"])
    groups = [("ALL", list(range(n_conv)))]
    for c in ("chat", "code", "reason", "multi", "tools", "long"):
        g = [i for i, cc in enumerate(r["cats"]) if cc == c]
        if g:
            groups.append((c, g))
    print(f"tag={a.tag} path={r['info']['path']} subset={r['info']['subset']}  "
          f"({len(r['kl'])} rows, {n_conv} conversations)")
    hdr = f"{'group':7} {'rows':>7}  {'KLD mean [95% CI]':>28}  {'median':>8} {'p99':>7}  {'top-1 [95% CI]':>24}  {'PPL ratio':>9}"
    if other is not None:
        hdr += f"  {'dKLD vs ' + a.vs + ' [95% CI]':>32}"
    print(hdr)
    report = {}
    for name, convs in groups:
        mask = np.isin(r["conv"], convs)
        kl_s, cnt = per_conv_sums(r["kl"] * mask, r["conv"], n_conv)
        t1_s, _ = per_conv_sums(r["top1"] * mask, r["conv"], n_conv)
        cnt = cnt * np.isin(np.arange(n_conv), convs)
        sel = np.asarray(convs)
        m, lo, hi = cluster_boot(kl_s[sel], cnt[sel])
        tm, tlo, thi = cluster_boot(t1_s[sel], cnt[sel])
        ppl = math.exp(r["nll_o"][mask].mean() - r["nll_r"][mask].mean())
        kk = r["kl"][mask]
        line = (f"{name:7} {int(mask.sum()):7d}  {m:9.5f} [{lo:.5f}, {hi:.5f}]  {np.median(kk):8.5f} "
                f"{np.percentile(kk, 99):7.3f}  {100 * tm:7.2f}% [{100 * tlo:.2f}, {100 * thi:.2f}]  {ppl:9.4f}")
        entry = {"rows": int(mask.sum()), "kld_mean": m, "kld_ci": [lo, hi], "kld_median": float(np.median(kk)),
                 "kld_p99": float(np.percentile(kk, 99)), "top1": tm, "top1_ci": [tlo, thi], "ppl_ratio": ppl}
        if other is not None:
            assert len(other["kl"]) == len(r["kl"]), "runs must use the same subset"
            d_s, _ = per_conv_sums((r["kl"] - other["kl"]) * mask, r["conv"], n_conv)
            dm, dlo, dhi = cluster_boot(d_s[sel], cnt[sel])
            line += f"  {dm:+10.5f} [{dlo:+.5f}, {dhi:+.5f}]"
            entry["dkld_vs"] = {"tag": a.vs, "mean": dm, "ci": [dlo, dhi]}
        print(line)
        report[name] = entry
    json.dump(report, open(os.path.join(OUT, f"kld_report_{a.tag}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "report"])
    ap.add_argument("--max-context", type=int, default=5120, help="skip conversations longer than this")
    ap.add_argument("--every", type=int, default=1, help="keep every k-th conversation per category")
    ap.add_argument("--tag", default="current")
    ap.add_argument("--path", choices=["prefill", "verify"], default="prefill")
    ap.add_argument("--vs", default="", help="second tag for a paired dKLD comparison")
    ap.add_argument("--extra", default="", help="extra engine flags for run, e.g. \"--kv bf16\"")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
