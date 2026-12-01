#!/usr/bin/env python3
"""Fold LittleBit layers into two dense GEMMs (no elementwise kernels, no Python overhead).

At inference the scales are constant, so for each path p (primary, residual):

    y_p = (((x * v2_p) @ V_p^T) * (v1_p * u2_p)) @ U_p^T * u1_p
        = x @ A_p @ B_p
    with  A_p = (V_p * v2_p)^T                      (in,  r)
          B_p = (U_p * s_p * u1_p^T)^T              (r,  out),   s_p = v1_p * u2_p

and the two paths merge by concatenation along the latent axis:

    A = [A_pri | A_res]  (in, 2r)      B = [B_pri ; B_res]  (2r, out)
    y = x @ A @ B + bias

This turns 4 matmuls + 4 elementwise ops *per layer* into 2 cuBLAS calls with no elementwise
kernels at all (the measured bottleneck: ~2 300 CUDA kernels/token -> ~170).

Usage:
  python scripts/fastlb.py --model_dir out/opt1.3b-0.55-qat-itq-6k --check --bench
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "repo")
sys.path.insert(0, HERE)
from lbcommon import preimport_model_module  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, REPO)
# import order matters upstream: quantization.utils must be imported before quantization.modules
from quantization.utils import apply_littlebit_patch  # noqa: E402,F401
from quantization.modules import LittleBitLinear  # noqa: E402


class FusedLittleBitLinear(nn.Module):
    """Drop-in replacement: y = x @ A @ B (+ bias), A (in, 2r), B (2r, out)."""

    def __init__(self, A, B, bias, in_features, out_features):
        super().__init__()
        self.register_buffer("A", A)
        self.register_buffer("B", B)
        self.bias = bias
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        *lead, hid = x.shape
        y = (x.reshape(-1, hid) @ self.A) @ self.B
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_features)

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, "
                f"rank_total={self.A.shape[1]}, fused=True")


@torch.no_grad()
def _fold_path(V, U, v2, v1, u2, u1, dtype):
    r = V.shape[0]
    A = (V.to(dtype) * v2.to(dtype)).t().contiguous()               # (in, r)
    s = (v1.to(dtype) * u2.to(dtype)).reshape(1, r)                 # (1, r)
    B = ((U.to(dtype) * s) * u1.to(dtype).t()).t().contiguous()      # (r, out)
    return A, B


@torch.no_grad()
def fuse_littlebit(model, dtype=None):
    """Replace every LittleBitLinear by its fused 2-GEMM equivalent (in place)."""
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, LittleBitLinear):
            continue
        dt = dtype or next(mod.u1.parameters()).dtype
        A, B = _fold_path(mod.V, mod.U, mod.v2, mod.v1, mod.u2, mod.u1, dt)
        if mod.residual:
            A_R, B_R = _fold_path(mod.V_R, mod.U_R, mod.v2_R, mod.v1_R, mod.u2_R, mod.u1_R, dt)
            A = torch.cat([A, A_R], dim=1)
            B = torch.cat([B, B_R], dim=0)
        bias = None if mod.bias is None else mod.bias.detach().to(dt)
        fused = FusedLittleBitLinear(A, B, bias, mod.in_features, mod.out_features).to(dt)
        # swap in place
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], fused)
        n += 1
    return n


@torch.no_grad()
def check_model_equivalence(old_model, new_model, seqlen=512, device="cuda", dtype=torch.float16):
    ids = torch.randint(0, 1000, (1, seqlen), device=device)
    old_model.eval()
    new_model.eval()
    a = old_model(ids, use_cache=False).logits.float()
    b = new_model(ids, use_cache=False).logits.float()
    diff = (a - b).abs()
    rel = diff.norm() / a.norm()
    print(f"equivalence: max|Δ|={diff.max().item():.4e} | rel Frobenius={rel.item():.2e} "
          f"| logit scale={a.abs().mean().item():.3f}")
    return diff.max().item(), rel.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--ppl_task", default="")
    ap.add_argument("--max_chunks", type=int, default=140)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--decode_tokens", type=int, default=64)
    ap.add_argument("--report_json", default=None)
    ns = ap.parse_args()
    dtype = getattr(torch, ns.dtype)

    preimport_model_module(ns.model_dir)
    from quantization.hub import LittleBitModel
    from utils.datautils import load_tokenizer
    import copy

    wrapper = LittleBitModel.from_pretrained(ns.model_dir, torch_dtype=dtype, device="cuda")
    model = wrapper.model.eval().to(dtype)
    model.config.use_cache = True

    import json
    res = {"model_dir": ns.model_dir, "dtype": ns.dtype}
    if ns.check:
        ref = copy.deepcopy(model)
        n = fuse_littlebit(model, dtype)
        print(f"fused {n} layers")
        mx, rel = check_model_equivalence(ref, model, seqlen=min(512, ns.seqlen))
        res["fused_layers"] = n
        res["equiv_max_abs"] = mx
        res["equiv_rel_frob"] = rel
        del ref
        torch.cuda.empty_cache()

    if ns.bench:
        import time
        from transformers import AutoTokenizer  # noqa: F401
        tok = load_tokenizer(ns.model_dir)
        ids = torch.randint(0, 1000, (ns.batch, ns.seqlen), device="cuda")
        with torch.inference_mode():
            for _ in range(2):
                model(ids, use_cache=False)
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(ids, use_cache=False)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            pre = ns.batch * ns.seqlen / min(ts)
            torch.cuda.reset_peak_memory_stats()
            if ns.decode_tokens <= 0:
                mem = torch.cuda.max_memory_allocated() / 1024 ** 3
                print(f"fused: prefill {pre:.0f} tok/s ({ns.batch}x{ns.seqlen}) | peak {mem:.2f} GB")
                res.update({"prefill_tokens_per_s": round(pre, 1), "peak_gb": round(mem, 3)})
            else:
                enc = tok("The capital of France is", return_tensors="pt").to("cuda")
                pad = tok.pad_token_id or tok.eos_token_id
                model.generate(**enc, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=pad)
                torch.cuda.synchronize()
                gts = []
                for _ in range(2):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.generate(**enc, max_new_tokens=ns.decode_tokens, do_sample=False,
                                         use_cache=True, pad_token_id=pad)
                    torch.cuda.synchronize()
                    gts.append(time.perf_counter() - t0)
                n_new = out.shape[1] - enc["input_ids"].shape[1]
                dec = n_new / min(gts)
                mem = torch.cuda.max_memory_allocated() / 1024 ** 3
                print(f"fused: prefill {pre:.0f} tok/s ({ns.batch}x{ns.seqlen}) | decode {dec:.1f} tok/s "
                      f"| peak {mem:.2f} GB")
                res.update({"prefill_tokens_per_s": round(pre, 1), "decode_tokens_per_s": round(dec, 2),
                            "peak_gb": round(mem, 3)})

    if ns.ppl_task:
        import torch.nn as nn_mod
        from utils.datautils import get_eval_loaders
        tok2 = load_tokenizer(ns.model_dir)
        testenc = get_eval_loaders(ns.ppl_task, tok2).input_ids
        n_ch = min(ns.max_chunks, testenc.numel() // ns.seqlen)
        nlls = []
        with torch.inference_mode():
            for i in range(n_ch):
                b = testenc[:, i * ns.seqlen:(i + 1) * ns.seqlen].to("cuda")
                lg = model(b, use_cache=False).logits
                loss = nn_mod.CrossEntropyLoss()(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(),
                                                 b[:, 1:].reshape(-1))
                nlls.append(loss.float() * (ns.seqlen - 1))
        ppl = torch.exp(torch.stack(nlls).sum() / (n_ch * (ns.seqlen - 1))).item()
        print(f"fused PPL[{ns.ppl_task}] = {ppl:.3f} ({n_ch} chunks)")
        res[f"ppl_{ns.ppl_task}"] = ppl

    if ns.report_json:
        with open(ns.report_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"report -> {ns.report_json}")


if __name__ == "__main__":
    main()
