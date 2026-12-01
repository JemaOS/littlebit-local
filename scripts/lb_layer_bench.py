#!/usr/bin/env python3
"""Layer-level benchmark: LittleBit @0,1 BPW with 1-bit packed factors vs FP16 cuBLAS.

This is the metric the paper's "11,6x" refers to (kernel/layer level, not end-to-end).

- correctness: small shape, Triton packed kernel vs exact fp32 factored reference
- performance: Llama2-70B MLP shape (out=28672, in=8192), 0.1 BPW (r=320 padded, 4 paths merged)

Usage:
  python scripts/lb_layer_bench.py --perf --shapes 1 64 512 --reps 50
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lb_triton import lb_forward_packed, pack_bits, unpack_bits  # noqa: E402


def make_factors(r, in_f, out_f, device="cuda", seed=0):
    """Synthetic LittleBit factors (main+residual already concatenated along r)."""
    g = torch.Generator(device=device).manual_seed(seed)
    V = (torch.randint(0, 2, (r, in_f), device=device, generator=g) * 2 - 1).to(torch.float16)
    U = (torch.randint(0, 2, (out_f, r), device=device, generator=g) * 2 - 1).to(torch.float16)
    v2 = torch.ones(in_f, device=device, dtype=torch.float16)
    s = torch.ones(r, device=device, dtype=torch.float16)
    u1 = torch.ones(out_f, device=device, dtype=torch.float16)
    return V, U, v2, s, u1


def reference(x, Vd, v2, s, Ud, u1):
    z = (x.float() * v2.float()) @ Vd.float().t()
    z = z * s.float()
    return (z @ Ud.float().t()) * u1.float()


def correctness(rs=(64,), in_f=2048, out_f=4096, T=8):
    print("=== correctness ===")
    for r in rs:
        V, U, v2, s, u1 = make_factors(r, in_f, out_f)
        Vb, Ub = pack_bits(V), pack_bits(U)
        Vd, Ud = unpack_bits(Vb, in_f), unpack_bits(Ub, r)
        x = torch.randn(T, in_f, device="cuda", dtype=torch.float16) * 0.1
        ref = reference(x, Vd, v2, s, Ud, u1)
        out = lb_forward_packed(x, Vb, v2, s, Ub, u1, r, in_f, out_f,
                                BT=16, BR=64, BB=256, BK=64, BA=64, num_warps=4).float()
        err = (out - ref).abs().max().item()
        rel = ((out - ref).norm() / ref.norm()).item()
        print(f"  r={r} in={in_f} out={out_f}: max|Δ|={err:.4e} rel={rel:.2e} "
              f"|ref|mean={ref.abs().mean().item():.3f}")
        assert rel < 1e-2, rel


def bench(T, reps, a=28672, b=8192, r=320):
    V, U, v2, s, u1 = make_factors(r, b, a)
    Vb, Ub = pack_bits(V), pack_bits(U)
    W = (U.float() @ V.float()).to(torch.float16)      # dense effective weight (a, b)
    x = torch.randn(T, b, device="cuda", dtype=torch.float16) * 0.1

    # interleaved fp16 / packed (robust to a noisy machine), min over passes
    for _ in range(5):
        F.linear(x, W)
        lb_forward_packed(x, Vb, v2, s, Ub, u1, r, b, a)
    torch.cuda.synchronize()
    fp_t, lb_t = [], []
    for _ in range(reps):                     # steady state, interleaved, min over reps
        torch.cuda.synchronize()
        t0 = time.perf_counter(); F.linear(x, W); torch.cuda.synchronize()
        fp_t.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        t0 = time.perf_counter(); lb_forward_packed(x, Vb, v2, s, Ub, u1, r, b, a); torch.cuda.synchronize()
        lb_t.append(time.perf_counter() - t0)
    t_fp16, t_lb = min(fp_t), min(lb_t)
    print(f"T={T:4d} | fp16 {t_fp16*1e3:7.3f} ms | packed {t_lb*1e3:7.3f} ms | x{t_fp16/t_lb:6.2f}")
    return t_fp16, t_lb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--correctness", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--shapes", nargs="+", type=int, default=[1, 64, 512])
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--r", type=int, default=320)
    ap.add_argument("--report_json", default=None)
    ns = ap.parse_args()
    if ns.correctness:
        correctness()
    if ns.perf:
        print(f"=== performance (a=28672, b=8192, r={ns.r} ~0.1 BPW, 2 GEMMs, packed) ===")
        rows = []
        for T in ns.shapes:
            tf, tl = bench(T, ns.reps, r=ns.r)
            rows.append({"T": T, "fp16_ms": round(tf * 1e3, 4), "packed_ms": round(tl * 1e3, 4),
                         "speedup": round(tf / tl, 2)})
        if ns.report_json:
            import json
            with open(ns.report_json, "w") as f:
                json.dump({"layer": {"out": 28672, "in": 8192, "r": ns.r, "bpw": 0.1},
                           "gpu": torch.cuda.get_device_name(0), "rows": rows}, f, indent=2)
            print(f"report -> {ns.report_json}")


if __name__ == "__main__":
    main()
