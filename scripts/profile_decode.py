#!/usr/bin/env python3
"""Profile the decode path of a LittleBit checkpoint vs the dense FP16 model.

Answers: how many CUDA kernels per decoded token, and where the time goes
(launch overhead vs real compute). Used to justify/validate fused kernels.

Usage:
  python scripts/profile_decode.py --model_id models/opt-1.3b \
      --littlebit_dir out/opt1.3b-0.55-qat-itq-6k --steps 16
"""
import argparse
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "repo")
sys.path.insert(0, HERE)
from lbcommon import preimport_model_module  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, REPO)
from quantization.hub import LittleBitModel  # noqa: E402
from utils.datautils import load_tokenizer  # noqa: E402


def load_dense(model_id, dtype, device):
    from transformers import AutoModelForCausalLM
    preimport_model_module(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    m.eval().to(device)
    m.config.use_cache = True
    return m


def load_lb(model_dir, dtype, device):
    preimport_model_module(model_dir)
    m = LittleBitModel.from_pretrained(model_dir, torch_dtype=dtype, device=device).model
    m.eval()
    m = m.to(dtype)
    m.config.use_cache = True
    return m


@torch.inference_mode()
def profile_decode(model, tokenizer, steps, device, tag):
    enc = tokenizer("The capital of France is", return_tensors="pt").to(device)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    # warmup (compiles caches / cudnn plans)
    model.generate(**enc, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=pad)
    torch.cuda.synchronize()

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model.generate(**enc, max_new_tokens=steps, do_sample=False, use_cache=True, pad_token_id=pad)
        torch.cuda.synchronize()

    evts = [e for e in prof.events() if e.device_type.name == "CUDA" and e.self_device_time_total > 0]
    total_cuda = sum(e.self_device_time_total for e in evts)
    counts = collections.Counter(e.key for e in evts)
    by_time = collections.Counter()
    for e in evts:
        by_time[e.key] += e.self_device_time_total
    n_kernels = sum(counts.values())
    print(f"\n=== {tag} ===")
    print(f"decoded {steps} tokens | CUDA kernels: {n_kernels} ({n_kernels/steps:.0f}/token) "
          f"| total CUDA {total_cuda/1000:.1f} ms ({total_cuda/1000/steps:.2f} ms/token)")
    print("  top kernels by count:")
    for k, c in counts.most_common(6):
        print(f"    {c:6d}x  {k[:70]}")
    print("  top kernels by CUDA time:")
    for k, t in by_time.most_common(6):
        print(f"    {t/1000:8.2f} ms  {k[:70]}")
    return {"tag": tag, "kernels": n_kernels, "per_token": n_kernels / steps,
            "total_cuda_ms": total_cuda / 1000, "ms_per_token": total_cuda / 1000 / steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="models/opt-1.3b")
    ap.add_argument("--littlebit_dir", default=None)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fuse", action="store_true")
    ns = ap.parse_args()
    dtype = getattr(torch, ns.dtype)
    device = ns.device
    tok = load_tokenizer(ns.model_id)

    profile_decode(load_dense(ns.model_id, dtype, device), tok, ns.steps, device, "fp16_dense")
    torch.cuda.empty_cache()
    if ns.littlebit_dir:
        m = load_lb(ns.littlebit_dir, dtype, device)
        if ns.fuse:
            from fastlb import fuse_littlebit
            print(f"fused {fuse_littlebit(m, dtype)} layers")
        profile_decode(m, tok, ns.steps, device, "littlebit_fused" if ns.fuse else "littlebit")


if __name__ == "__main__":
    main()
