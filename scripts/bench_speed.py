#!/usr/bin/env python3
"""Fair speed benchmark: FP16 (dense) vs LittleBit (factorized, packed checkpoint).

Measures, with the *same* GPU / dtype family / shapes:
  * prefill throughput (compute-bound)   : forward on (batch, seqlen) -> tokens/s
  * decode throughput (memory-bound)     : greedy generation with KV cache -> tokens/s
  * GPU memory allocated after load / peak per phase

Both variants run the plain PyTorch path shipped in the official repo; the paper's CUDA kernels
are not part of that repo, so this measures what users actually get.

Example:
  python scripts/bench_speed.py --model_id models/opt-1.3b --littlebit_dir out/opt1.3b-0.55-qat-itq-6k \
      --dtype float16 --batch 1 --seqlen 2048 --decode_tokens 64
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "repo")
sys.path.insert(0, HERE)
from lbcommon import preimport_model_module  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, REPO)

from quantization.hub import LittleBitModel  # noqa: E402
from utils.datautils import load_tokenizer  # noqa: E402


def gpu_mem_gb():
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def load_dense(model_id, dtype, device):
    from transformers import AutoModelForCausalLM
    preimport_model_module(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    m.eval()
    m.to(device)
    m.config.use_cache = True
    return m


def load_littlebit(model_dir, dtype, device):
    preimport_model_module(model_dir)
    w = LittleBitModel.from_pretrained(model_dir, torch_dtype=dtype, device=device)
    m = w.model
    m.eval()
    m = m.to(dtype)
    m.config.use_cache = True
    return m


@torch.inference_mode()
def bench_prefill(model, batch, seqlen, device, warmup=2, reps=3):
    ids = torch.randint(0, 1000, (batch, seqlen), device=device)
    for _ in range(warmup):
        model(ids, use_cache=False)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(ids, use_cache=False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {"batch": batch, "seqlen": seqlen, "seconds": round(best, 4),
            "tokens_per_s": round(batch * seqlen / best, 1)}


@torch.inference_mode()
def bench_decode(model, tokenizer, n_tokens, device, warmup=8, reps=2):
    enc = tokenizer("The capital of France is", return_tensors="pt").to(device)
    kw = dict(max_new_tokens=n_tokens, do_sample=False, use_cache=True,
              pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    model.generate(**enc, max_new_tokens=warmup, do_sample=False, use_cache=True,
                   pad_token_id=kw["pad_token_id"])
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**enc, **kw)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    best = min(times)
    prompt_len = enc["input_ids"].shape[1]
    n_new = out.shape[1] - prompt_len
    return {"new_tokens": int(n_new), "seconds": round(best, 4),
            "tokens_per_s": round(n_new / best, 2), "prompt_len": int(prompt_len)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="models/opt-1.3b", help="dense reference model")
    ap.add_argument("--littlebit_dir", default=None, help="packed LittleBit checkpoint")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--decode_tokens", type=int, default=64)
    ap.add_argument("--report_json", default=None)
    ns = ap.parse_args()

    if ns.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: CUDA not available (GPU hidden or busy)")
        return 1
    dtype = getattr(torch, ns.dtype)
    tokenizer = load_tokenizer(ns.model_id)
    results = {"dtype": ns.dtype, "batch": ns.batch, "seqlen": ns.seqlen, "variants": {}}

    variants = [("fp16_dense", None)]
    if ns.littlebit_dir:
        variants.append(("littlebit", ns.littlebit_dir))

    for name, lb_dir in variants:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if lb_dir:
            model = load_littlebit(lb_dir, dtype, ns.device)
        else:
            model = load_dense(ns.model_id, dtype, ns.device)
        load_s = time.time() - t0
        mem_load = gpu_mem_gb()
        print(f"[{name}] loaded in {load_s:.1f}s, {mem_load:.2f} GB allocated", flush=True)

        pre = bench_prefill(model, ns.batch, ns.seqlen, ns.device)
        mem_pre = gpu_mem_gb()
        dec = bench_decode(model, tokenizer, ns.decode_tokens, ns.device) if ns.decode_tokens else {}
        mem_dec = gpu_mem_gb()
        print(f"[{name}] prefill {pre['tokens_per_s']} tok/s | decode {dec.get('tokens_per_s')} tok/s "
              f"| peak {max(mem_pre, mem_dec):.2f} GB", flush=True)
        results["variants"][name] = {"load_s": round(load_s, 2), "mem_after_load_gb": round(mem_load, 3),
                                     "prefill": pre, "prefill_peak_gb": round(mem_pre, 3),
                                     "decode": dec, "decode_peak_gb": round(mem_dec, 3)}
        del model
        torch.cuda.empty_cache()

    if len(results["variants"]) == 2:
        a = results["variants"]["fp16_dense"]
        b = results["variants"]["littlebit"]
        results["speedup"] = {
            "prefill": round(b["prefill"]["tokens_per_s"] / a["prefill"]["tokens_per_s"], 2),
            "decode": round(b["decode"]["tokens_per_s"] / a["decode"]["tokens_per_s"], 2) if b["decode"] else None,
            "memory": round(a["mem_after_load_gb"] / b["mem_after_load_gb"], 2),
        }
        print(f"\nSPEEDUP LittleBit vs {ns.dtype}: prefill x{results['speedup']['prefill']} "
              f"| decode x{results['speedup']['decode']} | memory x{results['speedup']['memory']}", flush=True)

    if ns.report_json:
        with open(ns.report_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"report -> {ns.report_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
