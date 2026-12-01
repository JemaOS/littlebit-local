#!/usr/bin/env python3
"""CUDA-graph greedy decoding for OPT (static KV cache, static shapes).

The HF decode loop issues ~700 CUDA kernels per token; most of the wall time is launch gaps,
not compute. With a preallocated StaticCache and fixed-size input/mask/position buffers, one
decode step has static shapes and can be captured once, then replayed in ~one launch.

Includes:
  * `--check`  : verifies the graph path reproduces the non-graph path token-for-token
  * `--bench`  : tokens/s, vs HF generate (static cache) as reference
  * `--fuse`   : also fold LittleBit layers into 2 GEMMs (scripts/fastlb.py)

Usage:
  python scripts/graph_decode.py --model_id models/opt-1.3b \
      --littlebit_dir out/opt1.3b-0.55-qat-itq-6k --fuse --check --bench --max_new 64 --reps 3
"""
import argparse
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
from utils.datautils import load_tokenizer  # noqa: E402


class GraphGreedy:
    """Greedy decoder: dynamic prefill, then a captured single-token step."""

    def __init__(self, model, dtype, max_new, prompt_len, batch=1):
        from transformers import StaticCache
        self.model = model.eval()
        self.bs = batch
        self.max_len = prompt_len + max_new + 8
        self.cache = StaticCache(config=model.config, max_batch_size=batch,
                                 max_cache_len=self.max_len, device="cuda", dtype=dtype)
        dev = "cuda"
        self.ids = torch.zeros((batch, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros((1,), dtype=torch.long, device=dev)
        self.mask = torch.zeros((batch, self.max_len), dtype=torch.long, device=dev)
        self.n = 0

        def step():
            return self.model(input_ids=self.ids, attention_mask=self.mask,
                              position_ids=self.pos.view(1, 1), past_key_values=self.cache,
                              cache_position=self.pos, use_cache=True).logits

        self._step = step
        # warmup on a side stream (required before capture)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = step()

    @torch.inference_mode()
    def prefill(self, input_ids):
        n = input_ids.shape[1]
        if input_ids.shape[0] != self.bs:
            input_ids = input_ids.repeat(self.bs, 1)
        self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                   position_ids=torch.arange(n, device="cuda").view(1, n),
                   past_key_values=self.cache,
                   cache_position=torch.arange(n, device="cuda"), use_cache=True)
        self.n = n
        self.mask.zero_()
        self.mask[:, :n] = 1
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                             position_ids=torch.arange(n, device="cuda").view(1, n),
                             past_key_values=None,
                             cache_position=torch.arange(n, device="cuda"), use_cache=False).logits
        return out[:, -1].argmax(-1, keepdim=True)

    def step(self, token):
        self.ids.copy_(token.view(self.bs, 1))
        self.pos.fill_(self.n)
        self.mask[:, self.n] = 1
        self.graph.replay()
        self.n += 1
        return self.out[:, -1].argmax(-1, keepdim=True)


@torch.inference_mode()
def hf_generate(model, enc, n_new, pad, static_cache=True):
    kw = dict(max_new_tokens=n_new, do_sample=False, use_cache=True, pad_token_id=pad)
    if static_cache:
        kw["cache_implementation"] = "static"
    t0 = time.perf_counter()
    out = model.generate(**enc, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="models/opt-1.3b")
    ap.add_argument("--littlebit_dir", default=None)
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--packed", action="store_true", help="use the 1-bit packed Triton kernels")
    ap.add_argument("--batch", type=int, default=1, help="sequences decoded in parallel (static shapes)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--prompt", default="The capital of France is")
    ns = ap.parse_args()
    dtype = getattr(torch, ns.dtype)
    tok = load_tokenizer(ns.model_id)
    enc = tok(ns.prompt, return_tensors="pt").to("cuda")
    pad = tok.pad_token_id or tok.eos_token_id

    if ns.littlebit_dir:
        preimport_model_module(ns.littlebit_dir)
        from quantization.hub import LittleBitModel
        model = LittleBitModel.from_pretrained(ns.littlebit_dir, torch_dtype=dtype, device="cuda").model
        model = model.eval().to(dtype)
        if ns.packed:
            from lb_packed_model import pack_model
            print(f"packed {pack_model(model, dtype)} layers")
        elif ns.fuse:
            from fastlb import fuse_littlebit
            print(f"fused {fuse_littlebit(model, dtype)} layers")
    else:
        from transformers import AutoModelForCausalLM
        preimport_model_module(ns.model_id)
        model = AutoModelForCausalLM.from_pretrained(ns.model_id, torch_dtype=dtype,
                                                     low_cpu_mem_usage=True).eval().to("cuda")
    model.config.use_cache = True

    gd = GraphGreedy(model, dtype, ns.max_new, enc["input_ids"].shape[1], batch=ns.batch)

    # ---- equivalence: graph vs non-graph manual loop ----
    if ns.check:
        ref = GraphGreedy(model, dtype, ns.max_new, enc["input_ids"].shape[1], batch=ns.batch)
        nxt = ref.prefill(enc["input_ids"])
        toks_ref = []
        for _ in range(ns.max_new):
            toks_ref.append(int(nxt.reshape(-1)[0]))
            # non-graph step: recompute with a fresh dynamic cache is expensive; instead reuse the
            # same static cache but call the *eager* step (shapes are already static)
            ref.ids.copy_(nxt.view(ref.bs, 1)); ref.pos.fill_(ref.n); ref.mask[:, ref.n] = 1
            with torch.inference_mode():
                lg = ref._step()
            ref.n += 1
            nxt = lg[:, -1].argmax(-1, keepdim=True)
        nxt = gd.prefill(enc["input_ids"])
        toks_g = []
        for _ in range(ns.max_new):
            toks_g.append(int(nxt.reshape(-1)[0]))
            nxt = gd.step(nxt)
        same = sum(a == b for a, b in zip(toks_ref, toks_g))
        print(f"equivalence: {same}/{ns.max_new} tokens identiques (eager vs CUDA graph)")
        print(f"  graph : {tok.decode(toks_g, skip_special_tokens=True)[:110]!r}")

    # ---- benchmark ----
    if ns.bench:
        # warm
        for _ in range(2):
            nxt = gd.prefill(enc["input_ids"])
            for _ in range(ns.max_new):
                nxt = gd.step(nxt)
        torch.cuda.synchronize()
        gt = []
        for _ in range(ns.reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            nxt = gd.prefill(enc["input_ids"])
            for _ in range(ns.max_new):
                nxt = gd.step(nxt)
            torch.cuda.synchronize()
            gt.append(time.perf_counter() - t0)
        graph_tps = ns.max_new * ns.batch / min(gt)

        if ns.packed:
            print(f"decode: CUDA graph {graph_tps:.1f} tok/s (bs={ns.batch}, packed kernels)")
        else:
            _, hf_s = hf_generate(model, enc, ns.max_new, pad)
            hf_tps = ns.max_new / hf_s
            print(f"decode: CUDA graph {graph_tps:.1f} tok/s | HF generate(static) {hf_tps:.1f} tok/s "
                  f"| x{graph_tps/hf_tps:.2f}")


if __name__ == "__main__":
    main()
