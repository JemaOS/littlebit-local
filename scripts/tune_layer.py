#!/usr/bin/env python3
"""Tune the packed kernels: time each GEMM separately over tile/warp configs."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import triton  # noqa: E402
from lb_triton import _lb_first, _lb_second, pack_bits  # noqa: E402
from lb_layer_bench import make_factors  # noqa: E402

A, B, RFULL = 28672, 8192, 320


def timeit(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3


def main():
    V, U, v2, s, u1 = make_factors(RFULL, B, A)
    Vb, Ub = pack_bits(V), pack_bits(U)
    x = torch.randn(1, B, device="cuda", dtype=torch.float16) * 0.1
    print(f"{'kernel':8s} {'BT':>4s} {'BR/BA':>6s} {'BB/BK':>6s} {'warps':>5s} {'ms':>8s}")

    best1 = (1e9, None)
    for BT in (16,):
        for BR in (32, 64, 128):
            for BB in (128, 256, 512, 1024):
                for nw in (1, 2, 4, 8):
                    if RB_ok := (RFULL % BR == 0 and B % BB == 0):
                        z = torch.empty((1, RFULL), dtype=torch.float16, device="cuda")
                        g = (triton.cdiv(1, BT), triton.cdiv(RFULL, BR))
                        try:
                            ms = timeit(lambda: _lb_first[g](x, v2, Vb, s, z, 1, B, RFULL, B // 32,
                                                             BT=BT, BR=BR, BB=BB, num_warps=nw))
                        except Exception as e:
                            print(f"  k1 BT={BT} BR={BR} BB={BB} nw={nw} FAIL {str(e)[:60]}")
                            continue
                        print(f"{'k1':8s} {BT:4d} {BR:6d} {BB:6d} {nw:5d} {ms:8.3f}")
                        if ms < best1[0]:
                            best1 = (ms, (BT, BR, BB, nw))

    best2 = (1e9, None)
    for BT in (16,):
        for BA in (64, 128, 256):
            for BK in (32, 64, 128):
                for nw in (2, 4, 8):
                    if RFULL % BK == 0 and A % BA == 0:
                        z = torch.empty((1, RFULL), dtype=torch.float16, device="cuda")
                        y = torch.empty((1, A), dtype=torch.float16, device="cuda")
                        g = (triton.cdiv(1, BT), triton.cdiv(A, BA))
                        try:
                            ms = timeit(lambda: _lb_second[g](z, Ub, u1, y, 1, RFULL, A, RFULL // 32,
                                                             BT=BT, BA=BA, BK=BK, num_warps=nw))
                        except Exception as e:
                            print(f"  k2 BT={BT} BA={BA} BK={BK} nw={nw} FAIL {str(e)[:60]}")
                            continue
                        print(f"{'k2':8s} {BT:4d} {BA:6d} {BK:6d} {nw:5d} {ms:8.3f}")
                        if ms < best2[0]:
                            best2 = (ms, (BT, BA, BK, nw))

    print(f"\nbest k1: {best1[0]:.3f} ms {best1[1]}")
    print(f"best k2: {best2[0]:.3f} ms {best2[1]}")
    print(f"best total: {best1[0]+best2[0]:.3f} ms -> x{1.000/(best1[0]+best2[0]):.2f} vs fp16 1.000 ms")


if __name__ == "__main__":
    main()
