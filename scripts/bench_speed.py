#!/usr/bin/env python3
"""Fair, interference-robust speed benchmark: FP16 dense vs LittleBit (raw or fused).

Why interleaved: decode is launch/latency-bound, so any CPU noise (desktop, editors) changes
throughput. Both models are kept resident and measured **alternately**, several passes, and the
minimum per variant is reported -> the ratio is robust to drift and to a noisy machine.

Measures, with the same GPU / dtype / shapes:
  * prefill (compute-bound): forward on (batch, seqlen)
  * decode (latency/bandwidth-bound): greedy generation with KV cache

Variants: fp16_dense | littlebit (packed factors, PyTorch path) | littlebit_fused (2 GEMMs/layer)

Example:
  python scripts/bench_speed.py --model_id models/opt-1.3b \
      --littlebit_dir out/opt1.3b-0.55-qat-itq-6k --fuse --dtype float16 \
      --batch 1 --seqlen 2048 --decode_tokens 64 --reps 5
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


def load_dense(model_id, dtype, device):
    from transformers import AutoModelForCausalLM
    preimport_model_module(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    m.eval().to(device)
    m.config.use_cache = True
    return m


def load_littlebit(model_dir, dtype, device, fuse=False):
    preimport_model_module(model_dir)
    m = LittleBitModel.from_pretrained(model_dir, torch_dtype=dtype, device=device).model
    m.eval()
    m = m.to(dtype)
    m.config.use_cache = True
    if fuse:
        from fastlb import fuse_littlebit
        fuse_littlebit(m, dtype)
    return m


@torch.inference_mode()
def timed_prefill(model, ids):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model(ids, use_cache=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


@torch.inference_mode()
def timed_decode(model, enc, n_tokens, pad, extra=None):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    kw = dict(max_new_tokens=n_tokens, do_sample=False, use_cache=True, pad_token_id=pad)
    kw.update(extra or {})
    out = model.generate(**enc, **kw)
    torch.cuda.synchronize()
    return time.perf_counter() - (t0), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="models/opt-1.3b")
    ap.add_argument("--littlebit_dir", default=None)
    ap.add_argument("--fuse", action="store_true", help="fold LittleBit layers into 2 GEMMs")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--decode_tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--static_cache", action="store_true", help="use transformers StaticCache (no KV concat)")
    ap.add_argument("--report_json", default=None)
    ns = ap.parse_args()

    dtype = getattr(torch, ns.dtype)
    tok = load_tokenizer(ns.model_id)
    variants = {}
    variants["fp16_dense"] = load_dense(ns.model_id, dtype, "cuda")
    if ns.littlebit_dir:
        name = "littlebit_fused" if ns.fuse else "littlebit"
        variants[name] = load_littlebit(ns.littlebit_dir, dtype, "cuda", fuse=ns.fuse)
        print(f"loaded: {list(variants)}", flush=True)

    ids = torch.randint(0, 1000, (ns.batch, ns.seqlen), device="cuda")
    enc = tok("The capital of France is", return_tensors="pt").to("cuda")
    pad = tok.pad_token_id or tok.eos_token_id

    # warmup all variants once (cudnn plans, caches)
    for m in variants.values():
        m(ids, use_cache=False)
        if ns.decode_tokens:
            m.generate(**enc, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=pad)
    torch.cuda.synchronize()

    pre_t = {k: [] for k in variants}
    dec_t = {k: [] for k in variants}
    for _ in range(ns.reps):
        for k, m in variants.items():          # interleaved A/B
            pre_t[k].append(timed_prefill(m, ids))
            if ns.decode_tokens:
                extra = {"cache_implementation": "static"} if ns.static_cache else {}
                dt, out = timed_decode(m, enc, ns.decode_tokens, pad, extra)
                dec_t[k].append(dt)

    n_new = out.shape[1] - enc["input_ids"].shape[1] if ns.decode_tokens else 0
    results = {"dtype": ns.dtype, "batch": ns.batch, "seqlen": ns.seqlen, "reps": ns.reps,
               "variants": {}}
    for k in variants:
        pre = ns.batch * ns.seqlen / min(pre_t[k])
        r = {"prefill_tokens_per_s": round(pre, 1),
             "prefill_min_s": round(min(pre_t[k]), 4), "prefill_all_s": [round(x, 4) for x in pre_t[k]]}
        if ns.decode_tokens:
            dec = n_new / min(dec_t[k])
            r["decode_tokens_per_s"] = round(dec, 2)
            r["decode_min_s"] = round(min(dec_t[k]), 4)
            r["decode_all_s"] = [round(x, 3) for x in dec_t[k]]
        results["variants"][k] = r
        print(f"[{k}] prefill {r['prefill_tokens_per_s']:.0f} tok/s"
              + (f" | decode {r['decode_tokens_per_s']:.1f} tok/s" if ns.decode_tokens else ""),
              flush=True)

    base = results["variants"]["fp16_dense"]
    results["speedup"] = {}
    for k in variants:
        if k == "fp16_dense":
            continue
        su = {"prefill": round(results["variants"][k]["prefill_tokens_per_s"] / base["prefill_tokens_per_s"], 2)}
        if ns.decode_tokens:
            su["decode"] = round(results["variants"][k]["decode_tokens_per_s"] / base["decode_tokens_per_s"], 2)
        results["speedup"][k] = su
        print(f"SPEEDUP {k} vs {ns.dtype}: prefill x{su['prefill']}"
              + (f" | decode x{su['decode']}" if ns.decode_tokens else ""), flush=True)

    if ns.report_json:
        with open(ns.report_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"report -> {ns.report_json}", flush=True)


if __name__ == "__main__":
    main()
