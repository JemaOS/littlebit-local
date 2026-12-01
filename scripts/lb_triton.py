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


# ---------------------------------------------------------------------------
# Merged-path kernels: primary + residual in ONE launch each (2 per layer
# instead of 4). The two paths cannot be concatenated along r because u1
# differs per path, so each kernel keeps two accumulators and combines at the end.
# z is written as (T, 2R): [:, :R] = primary, [:, R:] = residual.
# ---------------------------------------------------------------------------

@triton.jit
def _lb_first2(x_ptr, v2p_ptr, vbp_ptr, sp_ptr, v2r_ptr, vbr_ptr, sr_ptr, z_ptr,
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
    acc_p = tl.zeros((BT, BR), dtype=tl.float32)
    acc_r = tl.zeros((BT, BR), dtype=tl.float32)

    for i in tl.static_range(N_ITER):
        b0 = pid_k * CHUNK + i * BB
        b_off = b0 + tl.arange(0, BB)
        x = tl.load(x_ptr + t_off[:, None] * IN + b_off[None, :],
                    mask=t_mask[:, None], other=0.0).to(tl.float32)
        w_off = b0 // 32 + tl.arange(0, BB // 32)
        shifts = tl.arange(0, 32)
        # primary
        xp = x * tl.load(v2p_ptr + b_off).to(tl.float32)[None, :]
        wp = tl.load(vbp_ptr + r_off[:, None] * W_IN + w_off[None, :], mask=r_mask[:, None], other=0)
        bp = ((wp[:, :, None] >> shifts[None, None, :]) & 1).to(tl.float32) * 2.0 - 1.0
        acc_p += tl.dot(xp.to(tl.float16), tl.trans(bp.reshape(BR, BB).to(tl.float16)), out_dtype=tl.float32)
        # residual
        xr = x * tl.load(v2r_ptr + b_off).to(tl.float32)[None, :]
        wr = tl.load(vbr_ptr + r_off[:, None] * W_IN + w_off[None, :], mask=r_mask[:, None], other=0)
        br = ((wr[:, :, None] >> shifts[None, None, :]) & 1).to(tl.float32) * 2.0 - 1.0
        acc_r += tl.dot(xr.to(tl.float16), tl.trans(br.reshape(BR, BB).to(tl.float16)), out_dtype=tl.float32)

    acc_p = acc_p * tl.load(sp_ptr + r_off, mask=r_mask, other=0.0).to(tl.float32)[None, :]
    acc_r = acc_r * tl.load(sr_ptr + r_off, mask=r_mask, other=0.0).to(tl.float32)[None, :]
    if ATOMIC:
        tl.atomic_add(z_ptr + t_off[:, None] * (2 * R) + r_off[None, :], acc_p,
                      mask=t_mask[:, None] & r_mask[None, :])
        tl.atomic_add(z_ptr + t_off[:, None] * (2 * R) + R + r_off[None, :], acc_r,
                      mask=t_mask[:, None] & r_mask[None, :])
    else:
        tl.store(z_ptr + t_off[:, None] * (2 * R) + r_off[None, :], acc_p,
                 mask=t_mask[:, None] & r_mask[None, :])
        tl.store(z_ptr + t_off[:, None] * (2 * R) + R + r_off[None, :], acc_r,
                 mask=t_mask[:, None] & r_mask[None, :])


@triton.jit
def _lb_second2(z_ptr, ubp_ptr, u1p_ptr, ubr_ptr, u1r_ptr, y_ptr,
                T, R: tl.constexpr, OUT: tl.constexpr, W_R: tl.constexpr,
                BT: tl.constexpr, BA: tl.constexpr, BK: tl.constexpr,
                Z_FP32: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_a = tl.program_id(1)
    t_off = pid_t * BT + tl.arange(0, BT)
    a_off = pid_a * BA + tl.arange(0, BA)
    t_mask = t_off < T
    a_mask = a_off < OUT
    shifts = tl.arange(0, 32)
    acc_p = tl.zeros((BT, BA), dtype=tl.float32)
    acc_r = tl.zeros((BT, BA), dtype=tl.float32)

    for k0 in tl.static_range(0, R, BK):
        k_off = k0 + tl.arange(0, BK)
        w_off = k0 // 32 + tl.arange(0, BK // 32)
        z = tl.load(z_ptr + t_off[:, None] * (2 * R) + k_off[None, :], mask=t_mask[:, None], other=0.0)
        z = z.to(tl.float32) if Z_FP32 else z.to(tl.float16).to(tl.float32)
        wp = tl.load(ubp_ptr + a_off[:, None] * W_R + w_off[None, :], mask=a_mask[:, None], other=0)
        bp = ((wp[:, :, None] >> shifts[None, None, :]) & 1).to(tl.float32) * 2.0 - 1.0
        acc_p += tl.dot(z.to(tl.float16), tl.trans(bp.reshape(BA, BK).to(tl.float16)), out_dtype=tl.float32)
        zr = tl.load(z_ptr + t_off[:, None] * (2 * R) + R + k_off[None, :], mask=t_mask[:, None], other=0.0)
        zr = zr.to(tl.float32) if Z_FP32 else zr.to(tl.float16).to(tl.float32)
        wr = tl.load(ubr_ptr + a_off[:, None] * W_R + w_off[None, :], mask=a_mask[:, None], other=0)
        br = ((wr[:, :, None] >> shifts[None, None, :]) & 1).to(tl.float32) * 2.0 - 1.0
        acc_r += tl.dot(zr.to(tl.float16), tl.trans(br.reshape(BA, BK).to(tl.float16)), out_dtype=tl.float32)

    u1p = tl.load(u1p_ptr + a_off, mask=a_mask, other=0.0).to(tl.float32)
    u1r = tl.load(u1r_ptr + a_off, mask=a_mask, other=0.0).to(tl.float32)
    acc = acc_p * u1p[None, :] + acc_r * u1r[None, :]
    tl.store(y_ptr + t_off[:, None] * OUT + a_off[None, :], acc.to(tl.float16),
             mask=t_mask[:, None] & a_mask[None, :])


def lb_forward_packed2(x, Vbp, v2p, sp, Ubp, u1p, Vbr, v2r, sr, Ubr, u1r,
                       r, in_features, out_features,
                       BT=16, BR=32, BB=256, BK=64, BA=32, num_warps=4, num_warps2=2,
                       split_k=0):
    """Merged-path forward: 2 kernel launches per layer (primary + residual)."""
    T = x.shape[0]
    assert r % BK == 0 and r % BR == 0
    if split_k <= 0:
        split_k = 32 if T <= 16 else 8
    split_k = max(1, min(split_k, in_features // BB))
    while split_k > 1 and (in_features // split_k) % BB != 0:
        split_k //= 2
    atomic = split_k > 1
    z = torch.zeros((T, 2 * r), dtype=torch.float32 if atomic else torch.float16, device=x.device)
    y = torch.empty((T, out_features), dtype=torch.float16, device=x.device)
    grid1 = (triton.cdiv(T, BT), triton.cdiv(r, BR), split_k)
    _lb_first2[grid1](x, v2p, Vbp, sp, v2r, Vbr, sr, z, T, in_features, r, in_features // 32,
                      BT=BT, BR=BR, BB=BB, SPLIT_K=split_k, ATOMIC=atomic, num_warps=num_warps)
    grid2 = (triton.cdiv(T, BT), triton.cdiv(out_features, BA))
    _lb_second2[grid2](z, Ubp, u1p, Ubr, u1r, y, T, r, out_features, r // 32,
                       BT=BT, BA=BA, BK=BK, Z_FP32=atomic, num_warps=num_warps2)
    return y


# ---------------------------------------------------------------------------
# T==1 (decode) specialisation: GEMV without tl.dot (no 16-row padding waste).
# Each program handles BLOCK_* outputs and reduces over the packed bits in
# 32-bit words. Primary+residual merged (2 launches per layer, as above).
# ---------------------------------------------------------------------------

@triton.jit
def _lb_first_gemv(x_ptr, v2p_ptr, vbp_ptr, sp_ptr, v2r_ptr, vbr_ptr, sr_ptr, z_ptr,
                   IN: tl.constexpr, R: tl.constexpr, W_IN: tl.constexpr,
                   BR: tl.constexpr, BS: tl.constexpr, SPLIT_K: tl.constexpr):
    """z (2R,) = [ (x*v2p) Vp^T * sp , (x*v2r) Vr^T * sr ] ; split over IN with atomics."""
    pid_r = tl.program_id(0)
    pid_s = tl.program_id(1)
    r_off = pid_r * BR + tl.arange(0, BR)
    r_mask = r_off < R
    CHUNK: tl.constexpr = IN // SPLIT_K
    N_ITER: tl.constexpr = CHUNK // BS
    acc_p = tl.zeros((BR,), dtype=tl.float32)
    acc_r = tl.zeros((BR,), dtype=tl.float32)
    for it in tl.static_range(N_ITER):
        i0 = pid_s * CHUNK + it * BS
        i_off = i0 + tl.arange(0, BS)
        x = tl.load(x_ptr + i_off).to(tl.float32)                    # (BS,)
        wp = tl.load(vbp_ptr + r_off[:, None] * W_IN + (i0 // 32 + tl.arange(0, BS // 32))[None, :],
                     mask=r_mask[:, None], other=0)                   # (BR, BS/32)
        bits = ((wp[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1).to(tl.float32)
        bits = bits.reshape(BR, BS) * 2.0 - 1.0                       # (BR, BS)
        acc_p += tl.sum(bits * (x * tl.load(v2p_ptr + i_off).to(tl.float32))[None, :], axis=1)
        wr = tl.load(vbr_ptr + r_off[:, None] * W_IN + (i0 // 32 + tl.arange(0, BS // 32))[None, :],
                     mask=r_mask[:, None], other=0)
        bitsr = (((wr[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1).to(tl.float32)
                 .reshape(BR, BS) * 2.0 - 1.0)
        acc_r += tl.sum(bitsr * (x * tl.load(v2r_ptr + i_off).to(tl.float32))[None, :], axis=1)
    acc_p *= tl.load(sp_ptr + r_off, mask=r_mask, other=0.0).to(tl.float32)
    acc_r *= tl.load(sr_ptr + r_off, mask=r_mask, other=0.0).to(tl.float32)
    tl.atomic_add(z_ptr + r_off, acc_p, mask=r_mask)
    tl.atomic_add(z_ptr + R + r_off, acc_r, mask=r_mask)


@triton.jit
def _lb_second_gemv(z_ptr, ubp_ptr, u1p_ptr, ubr_ptr, u1r_ptr, y_ptr,
                    R: tl.constexpr, OUT: tl.constexpr, W_R: tl.constexpr,
                    BO: tl.constexpr):
    """y (OUT,) = u1p * (z_pri U_p^T) + u1r * (z_res U_r^T)."""
    pid_o = tl.program_id(0)
    o_off = pid_o * BO + tl.arange(0, BO)
    o_mask = o_off < OUT
    acc_p = tl.zeros((BO,), dtype=tl.float32)
    acc_r = tl.zeros((BO,), dtype=tl.float32)
    for kb in tl.static_range(0, R, 32):
        zw = tl.load(z_ptr + kb + tl.arange(0, 32)).to(tl.float32)     # (32,)
        w_off = kb // 32 + tl.arange(0, 1)
        wp = tl.load(ubp_ptr + o_off[:, None] * W_R + w_off[None, :], mask=o_mask[:, None], other=0)
        bp = (((wp[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1).to(tl.float32)
              .reshape(BO, 32) * 2.0 - 1.0)
        acc_p += tl.sum(bp * zw[None, :], axis=1)
        zr = tl.load(z_ptr + R + kb + tl.arange(0, 32)).to(tl.float32)
        wr = tl.load(ubr_ptr + o_off[:, None] * W_R + w_off[None, :], mask=o_mask[:, None], other=0)
        br = (((wr[:, :, None] >> tl.arange(0, 32)[None, None, :]) & 1).to(tl.float32)
              .reshape(BO, 32) * 2.0 - 1.0)
        acc_r += tl.sum(br * zr[None, :], axis=1)
    u1p = tl.load(u1p_ptr + o_off, mask=o_mask, other=0.0).to(tl.float32)
    u1r = tl.load(u1r_ptr + o_off, mask=o_mask, other=0.0).to(tl.float32)
    y = acc_p * u1p + acc_r * u1r
    tl.store(y_ptr + o_off, y.to(tl.float16), mask=o_mask)


def lb_forward_packed_gemv(x, Vbp, v2p, sp, Ubp, u1p, Vbr, v2r, sr, Ubr, u1r,
                           r, in_features, out_features,
                           BR=64, BS=256, BO=64, split_k=0, num_warps=4, num_warps2=4):
    """T==1 decode path (GEMV, no tensor cores)."""
    assert x.shape[0] == 1
    if split_k <= 0:
        split_k = 16
    split_k = max(1, min(split_k, in_features // BS))
    while split_k > 1 and (in_features // split_k) % BS != 0:
        split_k //= 2
    z = torch.zeros(2 * r, dtype=torch.float32, device=x.device)
    y = torch.empty(out_features, dtype=torch.float16, device=x.device)
    _lb_first_gemv[(triton.cdiv(r, BR), split_k)](
        x, v2p, Vbp, sp, v2r, Vbr, sr, z, in_features, r, in_features // 32,
        BR=BR, BS=BS, SPLIT_K=split_k, num_warps=num_warps)
    _lb_second_gemv[(triton.cdiv(out_features, BO),)](
        z, Ubp, u1p, Ubr, u1r, y, r, out_features, r // 32,
        BO=BO, num_warps=num_warps2)
    return y.reshape(1, out_features)
