#!/usr/bin/env python3
"""Full-model integration of the 1-bit packed Triton kernels.

Replaces every LittleBitLinear by a module that runs the packed kernels (2 per path: primary +
residual), then benches prefill/decode against the dense-factor fused path and checks PPL.

Why 4 kernels per layer: `u1` (output scale) differs between the primary and residual paths, so
the two paths cannot be merged into a single pair of GEMMs the way fastlb.py does for the dense
factors (which can fold u1 into the factor rows).

Usage:
  python scripts/lb_packed_model.py --model_dir out/opt1.3b-0.55-qat-itq-6k \
      --check-ppl --bench --decode 64
"""
import argparse
import copy
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.join(ROOT, "repo")
sys.path.insert(0, HERE)
from lbcommon import preimport_model_module  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, REPO)
from quantization.utils import apply_littlebit_patch  # noqa: E402,F401
from quantization.modules import LittleBitLinear  # noqa: E402

from lb_triton import lb_forward_packed, lb_forward_packed2, pack_bits  # noqa: E402
try:
    from lb_cuda import lb_forward_cuda  # noqa: E402
except Exception:  # pragma: no cover
    lb_forward_cuda = None


def pack_V(V, r_pad):
    """V is (r, in) -> pad the rank axis to r_pad, pack along `in` -> (r_pad, in/32)."""
    if V.shape[0] < r_pad:
        V = torch.cat([V, torch.zeros(r_pad - V.shape[0], V.shape[1],
                                      device=V.device, dtype=V.dtype)], dim=0)
    assert V.shape[0] == r_pad
    return pack_bits(V)


def pack_U(U, r_pad):
    """U is (out, r) -> pad the rank axis to r_pad, pack along `r` -> (out, r_pad/32)."""
    if U.shape[1] < r_pad:
        U = torch.cat([U, torch.zeros(U.shape[0], r_pad - U.shape[1],
                                      device=U.device, dtype=U.dtype)], dim=1)
    assert U.shape[1] == r_pad
    return pack_bits(U)


class PackedPath(nn.Module):
    """One LittleBit path: z = (x*v2) V^T s ; y = z U^T u1, reading packed bits."""

    def __init__(self, V, U, v2, s, u1, r_pad, in_f, out_f):
        super().__init__()
        self.register_buffer("Vb", pack_V(V, r_pad))                 # (r_pad, in/32)
        self.register_buffer("Ub", pack_U(U, r_pad))                 # (out, r_pad/32)
        s_pad = torch.zeros(r_pad, device=V.device, dtype=torch.float16)
        s_pad[: s.numel()] = s.reshape(-1)
        self.register_buffer("v2", v2.reshape(-1).to(torch.float16))
        self.register_buffer("s", s_pad)
        self.register_buffer("u1", u1.reshape(-1).to(torch.float16))
        self.r_pad = r_pad
        self.in_f, self.out_f = in_f, out_f

    def forward(self, x):
        return lb_forward_packed(x, self.Vb, self.v2, self.s, self.Ub, self.u1,
                                 self.r_pad, self.in_f, self.out_f)


class PackedLittleBitLinear(nn.Module):
    def __init__(self, mod, dtype):
        super().__init__()
        self.in_f, self.out_f = mod.in_features, mod.out_features
        r = mod.V.shape[0]
        self.r_pad = ((r + 63) // 64) * 64   # must be a multiple of BK (64)
        self.pri = PackedPath(mod.V, mod.U, mod.v2, mod.v1 * mod.u2, mod.u1, self.r_pad,
                              self.in_f, self.out_f).to(dtype)
        self.res = None
        if mod.residual:
            self.res = PackedPath(mod.V_R, mod.U_R, mod.v2_R, mod.v1_R * mod.u2_R, mod.u1_R,
                                  self.r_pad, self.in_f, self.out_f).to(dtype)
        self.bias = None if mod.bias is None else mod.bias.detach().to(dtype)

    def forward(self, x):
        *lead, hid = x.shape
        x2 = x.reshape(-1, hid).contiguous().to(torch.float16)
        y = self.pri(x2)
        if self.res is not None:
            y = y + self.res(x2)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_f)


class PackedLittleBitLinear2(nn.Module):
    """Merged-path version: 2 kernel launches per layer (primary + residual in one kernel)."""

    def __init__(self, mod, dtype):
        super().__init__()
        self.in_f, self.out_f = mod.in_features, mod.out_features
        r = mod.V.shape[0]
        self.r_pad = ((r + 63) // 64) * 64
        for tag, V, U, v2, v1, u2, u1 in (
            ("p", mod.V, mod.U, mod.v2, mod.v1, mod.u2, mod.u1),
            ("r", mod.V_R, mod.U_R, mod.v2_R, mod.v1_R, mod.u2_R, mod.u1_R),
        ):
            self.register_buffer(f"Vb{tag}", pack_V(V, self.r_pad))
            ub = pack_U(U, self.r_pad)
            self.register_buffer(f"Ub{tag}", ub)                    # Triton (prefill)
            # transposed copy for the CUDA GEMV (coalesced reads), done once at pack time
            self.register_buffer(f"UbT{tag}", ub.t().contiguous())
            s_pad = torch.zeros(self.r_pad, device=V.device, dtype=torch.float16)
            s_pad[: (v1 * u2).numel()] = (v1 * u2).reshape(-1)
            self.register_buffer(f"s{tag}", s_pad)
            self.register_buffer(f"v2{tag}", v2.reshape(-1).to(torch.float16))
            self.register_buffer(f"u1{tag}", u1.reshape(-1).to(torch.float16))
        self.bias = None if mod.bias is None else mod.bias.detach().to(dtype)

    def forward(self, x):
        *lead, hid = x.shape
        x2 = x.reshape(-1, hid).contiguous().to(torch.float16)
        if x2.shape[0] == 1 and lb_forward_cuda is not None and hasattr(self, "UbTp"):
            y = lb_forward_cuda(x2, self.Vbp, self.v2p, self.sp, self.UbTp, self.u1p,
                                self.Vbr, self.v2r, self.sr, self.UbTr, self.u1r)
        else:
            y = lb_forward_packed2(x2, self.Vbp, self.v2p, self.sp, self.Ubp, self.u1p,
                                   self.Vbr, self.v2r, self.sr, self.Ubr, self.u1r,
                                   self.r_pad, self.in_f, self.out_f)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*lead, self.out_f)


@torch.no_grad()
def pack_model(model, dtype=torch.float16, merged=True):
    if lb_forward_cuda is not None:
        from lb_cuda import build as _build_cuda   # compile BEFORE any graph/compile context
        _build_cuda()
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, LittleBitLinear):
            continue
        if merged and mod.residual:
            new = PackedLittleBitLinear2(mod, dtype)
        else:
            new = PackedLittleBitLinear(mod, dtype)
        parent, parts = model, name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new)
        n += 1
    return n


@torch.inference_mode()
def bench_model(m, tok, bs, seqlen, decode_tokens, reps=3):
    ids = torch.randint(0, 1000, (bs, seqlen), device="cuda")
    m(ids, use_cache=False)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        m(ids, use_cache=False)
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    pre = bs * seqlen / min(ts)
    enc = tok("The capital of France is", return_tensors="pt").to("cuda")
    pad = tok.pad_token_id or tok.eos_token_id
    m.generate(**enc, max_new_tokens=8, do_sample=False, use_cache=True, pad_token_id=pad)
    torch.cuda.synchronize()
    gs = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = m.generate(**enc, max_new_tokens=decode_tokens, do_sample=False, use_cache=True,
                         pad_token_id=pad)
        torch.cuda.synchronize(); gs.append(time.perf_counter() - t0)
    n_new = out.shape[1] - enc["input_ids"].shape[1]
    return pre, n_new / min(gs), tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.inference_mode()
def ppl(m, tok, chunks=140, seqlen=2048):
    from utils.datautils import get_eval_loaders
    te = get_eval_loaders("wikitext2", tok).input_ids
    n = min(chunks, te.numel() // seqlen)
    nlls = []
    for i in range(n):
        b = te[:, i * seqlen:(i + 1) * seqlen].to("cuda")
        lg = m(b, use_cache=False).logits
        loss = nn.CrossEntropyLoss()(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(), b[:, 1:].reshape(-1))
        nlls.append(loss.float() * (seqlen - 1))
    return torch.exp(torch.stack(nlls).sum() / (n * (seqlen - 1))).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out/opt1.3b-0.55-qat-itq-6k")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--check-ppl", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--load-device", default="cuda", choices=["cuda", "cpu"],
                    help="load+pack on CPU then move to GPU (needed for 8B on 12 GB)")
    ap.add_argument("--graph", action="store_true", help="also measure decode under a CUDA graph")
    ap.add_argument("--no-ref", action="store_true", help="skip the dense-factor reference (memory)")
    ns = ap.parse_args()
    dtype = getattr(torch, ns.dtype)

    preimport_model_module(ns.model_dir)
    from quantization.hub import LittleBitModel
    from utils.datautils import load_tokenizer

    model = LittleBitModel.from_pretrained(ns.model_dir, torch_dtype=dtype, device=ns.load_device).model
    model = model.eval().to(dtype)
    model.config.use_cache = True
    tok = load_tokenizer(ns.model_dir)

    if ns.check_ppl and not ns.no_ref:
        p_ref = ppl(model, tok) if ns.load_device == "cuda" else None
        if p_ref is not None:
            print(f"dense-factor (reference) PPL = {p_ref:.3f}", flush=True)

    ref = None
    if not ns.no_ref:
        ref = copy.deepcopy(model)
        from fastlb import fuse_littlebit
        fuse_littlebit(ref, dtype)                  # dense-factor fused baseline
        if ns.load_device == "cpu":
            del ref; ref = None                     # cannot hold both on a 12 GB card
    n = pack_model(model, dtype)
    print(f"packed {n} layers (4 kernels each)", flush=True)
    if ns.load_device == "cpu":
        model = model.to("cuda")
        torch.cuda.empty_cache()
        print(f"moved packed model to GPU: peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    if ns.check_ppl:
        p_pk = ppl(model, tok)
        print(f"packed-kernel PPL = {p_pk:.3f}", flush=True)

    if ns.bench:
        pre_p, dec_p, txt = bench_model(model, tok, 1, ns.seqlen, ns.decode, ns.reps)
        if ref is not None:
            pre_r, dec_r, _ = bench_model(ref, tok, 1, ns.seqlen, ns.decode, ns.reps)
            print(f"packed: prefill {pre_p:.0f} tok/s (fused {pre_r:.0f}, x{pre_p/pre_r:.2f}) | "
                  f"decode {dec_p:.1f} tok/s (fused {dec_r:.1f}, x{dec_p/dec_r:.2f})")
        else:
            print(f"packed: prefill {pre_p:.0f} tok/s | decode {dec_p:.1f} tok/s")
        print(f"text: {txt[:110]!r}", flush=True)

    if ns.graph:
        from graph_decode import GraphGreedy
        import time as _t
        gd = GraphGreedy(model, dtype, ns.decode, 8)
        enc = tok("The capital of France is", return_tensors="pt").to("cuda")
        for _ in range(2):
            nxt = gd.prefill(enc["input_ids"])
            for _ in range(ns.decode):
                nxt = gd.step(nxt)
        torch.cuda.synchronize()
        ts = []
        for _ in range(ns.reps):
            torch.cuda.synchronize(); t0 = _t.perf_counter()
            nxt = gd.prefill(enc["input_ids"])
            for _ in range(ns.decode):
                nxt = gd.step(nxt)
            torch.cuda.synchronize(); ts.append(_t.perf_counter() - t0)
        print(f"decode CUDA graph: {ns.decode/min(ts):.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
