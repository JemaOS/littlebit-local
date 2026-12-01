"""LittleBit layer forward with 1-bit packed factors, in Triton.

Math (scales folded like scripts/fastlb.py):
    z = (x * v2) @ V^T                     V in {+-1}^{r x in}, packed 32 signs/int32
    y = (z * s) @ U^T * u1                 U in {+-1}^{out x r},  s = v1 * u2

Kernels never materialise the dense factors: they load int32 words, expand the bits to a
fp16 (+-1) tile inside the kernel, and use tl.dot (tensor cores).
"""
import torch
import triton
import triton.language as tl


def pack_bits(M: torch.Tensor) -> torch.Tensor:
    """Pack a (rows, cols) matrix of +-1 into int32 words along `cols` (cols % 32 == 0)."""
    assert M.shape[1] % 32 == 0, M.shape
    bits = (M > 0).to(torch.int32).reshape(M.shape[0], M.shape[1] // 32, 32)
    shifts = torch.arange(32, device=M.device, dtype=torch.int32).view(1, 1, 32)
    return (bits << shifts).sum(-1, dtype=torch.int32).contiguous()


def unpack_bits(packed: torch.Tensor, cols: int) -> torch.Tensor:
    """Inverse of pack_bits (test/debug only, slow)."""
    shifts = torch.arange(32, device=packed.device, dtype=torch.int32).view(1, 1, 32)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return (bits.reshape(packed.shape[0], cols).to(torch.float32) * 2 - 1)


@triton.jit
def _lb_first(x_ptr, v2_ptr, vb_ptr, s_ptr, z_ptr,
              T, IN: tl.constexpr, R: tl.constexpr, W_IN: tl.constexpr,
              BT: tl.constexpr, BR: tl.constexpr, BB: tl.constexpr,
              SPLIT_K: tl.constexpr, ATOMIC: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_k = tl.program_id(2)
    t_off = pid_t * BT + tl.arange(0, BT)
    r_off = pid_r * BR + tl.arange(0, BR)
    t_mask = t_off < T
    r_mask = r_off < R

    CHUNK: tl.constexpr = IN // SPLIT_K
    N_ITER: tl.constexpr = CHUNK // BB
    acc = tl.zeros((BT, BR), dtype=tl.float32)
    for i in tl.static_range(N_ITER):
        b0 = pid_k * CHUNK + i * BB
        b_off = b0 + tl.arange(0, BB)
        x = tl.load(x_ptr + t_off[:, None] * IN + b_off[None, :],
                    mask=t_mask[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(v2_ptr + b_off).to(tl.float32)
        x = x * v2[None, :]
        # packed V tile: (BR, BB/32) int32 -> bits -> (BR, BB) +-1
        w_off = b0 // 32 + tl.arange(0, BB // 32)
        words = tl.load(vb_ptr + r_off[:, None] * W_IN + w_off[None, :],
                        mask=r_mask[:, None], other=0)
        shifts = tl.arange(0, 32)
        bits = (words[:, :, None] >> shifts[None, None, :]) & 1          # (BR, BB/32, 32)
        bits = tl.reshape(bits, (BR, BB))                               # col = w*32 + j
        vals = bits.to(tl.float32) * 2.0 - 1.0                          # (BR, BB)
        acc += tl.dot(x, tl.trans(vals), out_dtype=tl.float32)

    s = tl.load(s_ptr + r_off, mask=r_mask, other=0.0).to(tl.float32)
    acc = acc * s[None, :]
    if ATOMIC:
        tl.atomic_add(z_ptr + t_off[:, None] * R + r_off[None, :], acc,
                      mask=t_mask[:, None] & r_mask[None, :])
    else:
        tl.store(z_ptr + t_off[:, None] * R + r_off[None, :], acc,
                 mask=t_mask[:, None] & r_mask[None, :])


@triton.jit
def _lb_second(z_ptr, ub_ptr, u1_ptr, y_ptr,
               T, R: tl.constexpr, OUT: tl.constexpr, W_R: tl.constexpr,
               BT: tl.constexpr, BA: tl.constexpr, BK: tl.constexpr,
               Z_FP32: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_a = tl.program_id(1)
    t_off = pid_t * BT + tl.arange(0, BT)
    a_off = pid_a * BA + tl.arange(0, BA)
    t_mask = t_off < T
    a_mask = a_off < OUT

    acc = tl.zeros((BT, BA), dtype=tl.float32)
    for k0 in tl.static_range(0, R, BK):
        k_off = k0 + tl.arange(0, BK)
        z = tl.load(z_ptr + t_off[:, None] * R + k_off[None, :],
                    mask=t_mask[:, None], other=0.0)
        z = z.to(tl.float32) if Z_FP32 else z.to(tl.float16).to(tl.float32)
        w_off = k0 // 32 + tl.arange(0, BK // 32)
        words = tl.load(ub_ptr + a_off[:, None] * W_R + w_off[None, :],
                        mask=a_mask[:, None], other=0)
        shifts = tl.arange(0, 32)
        bits = (words[:, :, None] >> shifts[None, None, :]) & 1         # (BA, BK/32, 32)
        bits = tl.reshape(bits, (BA, BK))
        vals = bits.to(tl.float32) * 2.0 - 1.0
        acc += tl.dot(z, tl.trans(vals), out_dtype=tl.float32)

    u1 = tl.load(u1_ptr + a_off, mask=a_mask, other=0.0).to(tl.float32)
    acc = acc * u1[None, :]
    tl.store(y_ptr + t_off[:, None] * OUT + a_off[None, :], acc.to(tl.float16),
             mask=t_mask[:, None] & a_mask[None, :])


def lb_forward_packed(x, Vbits, v2, s, Ubits, u1, r, in_features, out_features,
                      BT=16, BR=32, BB=256, BK=64, BA=128, num_warps=4, split_k=0):
    """x (T, in) fp16 -> y (T, out) fp16, reading only packed 1-bit factors.

    Tuned defaults (RTX 4070 SUPER): T<=16 -> split_k=32 (kernel 1 is starved otherwise),
    larger T -> split_k=8. See scripts/tune_layer.py / lb_layer_bench.py.
    """
    T = x.shape[0]
    assert r % BK == 0 and r % BR == 0, f"r={r} must be a multiple of BK={BK} and BR={BR}"
    if split_k <= 0:
        split_k = 32 if T <= 16 else 8
    # a split must contain at least one BB chunk, and CHUNK must be a multiple of BB
    split_k = max(1, min(split_k, in_features // BB))
    while split_k > 1 and (in_features // split_k) % BB != 0:
        split_k //= 2
    atomic = split_k > 1
    z = torch.zeros((T, r), dtype=torch.float32 if atomic else torch.float16, device=x.device)
    y = torch.empty((T, out_features), dtype=torch.float16, device=x.device)
    grid1 = (triton.cdiv(T, BT), triton.cdiv(r, BR), split_k)
    _lb_first[grid1](x, v2, Vbits, s, z, T, in_features, r, in_features // 32,
                     BT=BT, BR=BR, BB=BB, SPLIT_K=split_k, ATOMIC=atomic, num_warps=num_warps)
    grid2 = (triton.cdiv(T, BT), triton.cdiv(out_features, BA))
    _lb_second[grid2](z, Ubits, u1, y, T, r, out_features, r // 32,
                      BT=BT, BA=BA, BK=BK, Z_FP32=atomic, num_warps=num_warps)
    return y
