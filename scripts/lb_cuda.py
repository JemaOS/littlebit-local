"""Hand-written CUDA GEMV kernels for LittleBit (T==1 decode), 1-bit packed factors.

Two launches per layer (primary + residual merged, like the Triton *_2 kernels):

  stage 1 : z[0:R]   = (x*v2p) Vp^T * sp      (one warp per rank; V packed (R, IN/32))
            z[R:2R]  = (x*v2r) Vr^T * sr
  stage 2 : y[o]     = u1p*( (2*bits_p - 1) . z_p ) + u1r*( (2*bits_r - 1) . z_r )
            (one lane per output; U stored ***transposed*** (R/32, OUT) for coalesced reads)

Identity used: sum_k (2*bit-1)*z_k = 2*sum_{bit set} z_k - sum_k z_k, so each lane only needs
`fma(bit, z, acc)` plus one subtraction of the (block-reduced) total.

Compiled lazily with torch.utils.cpp_extension.load_inline (needs nvcc).
"""
import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>

// ---------------------------------------------------------------- stage 1
// grid: ceil(R/2 * warps_per_block ...) -> we launch one warp per (rank, path)
// block: 128 threads (4 warps); shared: sx_p[IN], sx_r[IN] (float)
__global__ void lb_first_kernel(const __half* __restrict__ x,
                                const __half* __restrict__ v2p,
                                const int* __restrict__ Vbp,
                                const __half* __restrict__ sp,
                                const __half* __restrict__ v2r,
                                const int* __restrict__ Vbr,
                                const __half* __restrict__ sr,
                                float* __restrict__ z,
                                int IN, int R, int W_IN) {
    extern __shared__ float smem[];          // [IN] primary, [IN] residual
    float* sx_p = smem;
    float* sx_r = smem + IN;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = blockDim.x >> 5;

    // bit-plane layout: element i = w*32 + j is stored at j*W_IN + w  -> lanes (fixed j,
    // varying w) hit consecutive banks (no 32-way shared bank conflict)
    for (int i = tid; i < IN; i += blockDim.x) {
        float v = __half2float(x[i]);
        int w = i >> 5, j = i & 31;
        int idx = j * W_IN + w;
        sx_p[idx] = v * __half2float(v2p[i]);
        sx_r[idx] = v * __half2float(v2r[i]);
    }
    __syncthreads();

    const int stride = gridDim.x * nwarp;
    for (int k = blockIdx.x * nwarp + warp; k < R; k += stride) {
        float acc_p = 0.f, acc_r = 0.f;
        const int* vp = Vbp + (long)k * W_IN;
        const int* vr = Vbr + (long)k * W_IN;
        float ap0 = 0.f, ap1 = 0.f, ap2 = 0.f, ap3 = 0.f;
        float ar0 = 0.f, ar1 = 0.f, ar2 = 0.f, ar3 = 0.f;
        for (int w = lane; w < W_IN; w += 32) {
            int wp = vp[w];
            int wr = vr[w];
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                // 8 independent accumulator chains -> hides the 4-cycle FMA latency
                ap0 = fmaf((float)((wp >> (j + 0)) & 1) * 2.f - 1.f, sx_p[(j + 0) * W_IN + w], ap0);
                ap1 = fmaf((float)((wp >> (j + 1)) & 1) * 2.f - 1.f, sx_p[(j + 1) * W_IN + w], ap1);
                ap2 = fmaf((float)((wp >> (j + 2)) & 1) * 2.f - 1.f, sx_p[(j + 2) * W_IN + w], ap2);
                ap3 = fmaf((float)((wp >> (j + 3)) & 1) * 2.f - 1.f, sx_p[(j + 3) * W_IN + w], ap3);
                ar0 = fmaf((float)((wr >> (j + 0)) & 1) * 2.f - 1.f, sx_r[(j + 0) * W_IN + w], ar0);
                ar1 = fmaf((float)((wr >> (j + 1)) & 1) * 2.f - 1.f, sx_r[(j + 1) * W_IN + w], ar1);
                ar2 = fmaf((float)((wr >> (j + 2)) & 1) * 2.f - 1.f, sx_r[(j + 2) * W_IN + w], ar2);
                ar3 = fmaf((float)((wr >> (j + 3)) & 1) * 2.f - 1.f, sx_r[(j + 3) * W_IN + w], ar3);
            }
        }
        acc_p += (ap0 + ap1) + (ap2 + ap3);
        acc_r += (ar0 + ar1) + (ar2 + ar3);
        for (int off = 16; off > 0; off >>= 1) {
            acc_p += __shfl_down_sync(0xffffffff, acc_p, off);
            acc_r += __shfl_down_sync(0xffffffff, acc_r, off);
        }
        if (lane == 0) {
            z[k] = acc_p * __half2float(sp[k]);
            z[R + k] = acc_r * __half2float(sr[k]);
        }
    }
}


// variant: no shared staging (x read straight from global; it is tiny and L2-resident)
__global__ void lb_first_nosh_kernel(const __half* __restrict__ x,
                                     const __half* __restrict__ v2p,
                                     const int* __restrict__ Vbp,
                                     const __half* __restrict__ sp,
                                     const __half* __restrict__ v2r,
                                     const int* __restrict__ Vbr,
                                     const __half* __restrict__ sr,
                                     float* __restrict__ z,
                                     int IN, int R, int W_IN) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int stride = gridDim.x * nwarp;
    for (int k = blockIdx.x * nwarp + warp; k < R; k += stride) {
        float acc_p = 0.f, acc_r = 0.f;
        const int* vp = Vbp + (long)k * W_IN;
        const int* vr = Vbr + (long)k * W_IN;
        for (int w = lane; w < W_IN; w += 32) {
            int wp = vp[w], wr = vr[w];
            int base = w * 32;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float xv = __half2float(x[base + j]);
                acc_p = fmaf((float)((wp >> j) & 1) * 2.f - 1.f, xv * __half2float(v2p[base + j]), acc_p);
                acc_r = fmaf((float)((wr >> j) & 1) * 2.f - 1.f, xv * __half2float(v2r[base + j]), acc_r);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc_p += __shfl_down_sync(0xffffffff, acc_p, off);
            acc_r += __shfl_down_sync(0xffffffff, acc_r, off);
        }
        if (lane == 0) {
            z[k] = acc_p * __half2float(sp[k]);
            z[R + k] = acc_r * __half2float(sr[k]);
        }
    }
}

// ---------------------------------------------------------------- stage 2
// 32 outputs per block, NWARP warps splitting the k (rank) range -> block reduction.
__global__ void lb_second_kernel(const float* __restrict__ z,
                                 const int* __restrict__ Ubp,
                                 const __half* __restrict__ u1p,
                                 const int* __restrict__ Ubr,
                                 const __half* __restrict__ u1r,
                                 __half* __restrict__ y,
                                 int R, int OUT, int W_R, int NWARP) {
    extern __shared__ float sz[];            // [2R]
    __shared__ float part_p[8][32];
    __shared__ float part_r[8][32];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2 * R; i += blockDim.x) sz[i] = z[i];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int o = blockIdx.x * 32 + lane;
    const int wstart = warp * W_R / NWARP;
    const int wend = (warp + 1) * W_R / NWARP;

    float ap0 = 0.f, ap1 = 0.f, ar0 = 0.f, ar1 = 0.f;
    if (o < OUT) {
        for (int w = wstart; w < wend; ++w) {
            int wp = Ubp[(long)w * OUT + o];
            int wr = Ubr[(long)w * OUT + o];
            int base = w * 32;
#pragma unroll
            for (int j = 0; j < 32; j += 2) {
                float bp0 = (float)((wp >> j) & 1) * 2.f - 1.f;
                float bp1 = (float)((wp >> (j + 1)) & 1) * 2.f - 1.f;
                float br0 = (float)((wr >> j) & 1) * 2.f - 1.f;
                float br1 = (float)((wr >> (j + 1)) & 1) * 2.f - 1.f;
                ap0 = fmaf(bp0, sz[base + j], ap0);
                ap1 = fmaf(bp1, sz[base + j + 1], ap1);
                ar0 = fmaf(br0, sz[R + base + j], ar0);
                ar1 = fmaf(br1, sz[R + base + j + 1], ar1);
            }
        }
    }
    part_p[warp][lane] = ap0 + ap1;
    part_r[warp][lane] = ar0 + ar1;
    __syncthreads();

    if (warp == 0 && o < OUT) {
        float sp = 0.f, sr = 0.f;
        for (int w = 0; w < NWARP; ++w) { sp += part_p[w][lane]; sr += part_r[w][lane]; }
        float v = sp * __half2float(u1p[o]) + sr * __half2float(u1r[o]);
        y[o] = __float2half(v);
    }
}

// ---------------------------------------------------------------- launcher
torch::Tensor lb_forward_cuda(torch::Tensor x,      // (1, IN) fp16
                              torch::Tensor Vbp,    // (R, IN/32) int32
                              torch::Tensor v2p, torch::Tensor sp,
                              torch::Tensor Ubp_t,  // (R/32, OUT) int32
                              torch::Tensor u1p,
                              torch::Tensor Vbr, torch::Tensor v2r, torch::Tensor sr,
                              torch::Tensor Ubr_t, torch::Tensor u1r, int64_t mode) {
    const int IN = x.size(1);
    const int R  = Vbp.size(0);
    const int OUT = Ubp_t.size(1);
    const int W_IN = IN / 32;
    const int W_R = R / 32;

    static int dev_max_shmem = -1;
    if (dev_max_shmem < 0) {
        cudaDeviceGetAttribute(&dev_max_shmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        cudaFuncSetAttribute(lb_first_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dev_max_shmem);
        // stage 2 also uses 2 KB of static shared (partials): leave headroom
        cudaFuncSetAttribute(lb_second_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             dev_max_shmem > 65536 ? 65536 : dev_max_shmem - 4096);
    }
    auto z = torch::empty({2 * R}, x.options().dtype(torch::kFloat32));
    auto y = torch::empty({1, OUT}, x.options());

    if (mode == 2) {  // stage 2 only: z left uninitialised (timing only)
        const int NWARP0 = 6, TPB0 = NWARP0 * 32;
        lb_second_kernel<<<(OUT + 31) / 32, TPB0, (2 * R) * sizeof(float)>>>(
            z.data_ptr<float>(), Ubp_t.data_ptr<int>(), (const __half*)u1p.data_ptr(),
            Ubr_t.data_ptr<int>(), (const __half*)u1r.data_ptr(), (__half*)y.data_ptr(),
            R, OUT, W_R, NWARP0);
        return y;
    }
    const char* k1_env = getenv("LB_K1");
    const bool k1_nosh = (k1_env && std::string(k1_env) == "nosh");
    const char* tpb_env = getenv("LB_TPB1");
    const int TPB = tpb_env ? atoi(tpb_env) : 128;
    const char* bpsm_env = getenv("LB_BPSM1");
    const int bpsm = bpsm_env ? atoi(bpsm_env) : 1;
    const int warps_per_block = TPB / 32;
    int nblocks1 = (R + warps_per_block - 1) / warps_per_block;
    int nsm = 56;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
    if (nblocks1 > nsm * bpsm) nblocks1 = nsm * bpsm;
    const char* nblk_env = getenv("LB_NBLK1");
    if (nblk_env) { int nb = atoi(nblk_env); if (nb > 0 && nb < nblocks1) nblocks1 = nb; }
    size_t shmem1 = 2 * IN * sizeof(float);
    TORCH_CHECK((long)shmem1 <= (long)dev_max_shmem,
                "layer needs ", shmem1, " B of shared memory but device max is ", dev_max_shmem);
    if (k1_nosh) {
        int nb = (R + (TPB / 32) - 1) / (TPB / 32);
        lb_first_nosh_kernel<<<nb, TPB>>>(
            (const __half*)x.data_ptr(), (const __half*)v2p.data_ptr(), Vbp.data_ptr<int>(),
            (const __half*)sp.data_ptr(), (const __half*)v2r.data_ptr(), Vbr.data_ptr<int>(),
            (const __half*)sr.data_ptr(), z.data_ptr<float>(), IN, R, W_IN);
    } else {
        lb_first_kernel<<<nblocks1, TPB, shmem1>>>(
            (const __half*)x.data_ptr(), (const __half*)v2p.data_ptr(), Vbp.data_ptr<int>(),
            (const __half*)sp.data_ptr(), (const __half*)v2r.data_ptr(), Vbr.data_ptr<int>(),
            (const __half*)sr.data_ptr(), z.data_ptr<float>(), IN, R, W_IN);
    }

    if (mode == 1) return z;                 // stage 1 only
    const char* nw2_env = getenv("LB_NWARP2");
    const int NWARP = nw2_env ? atoi(nw2_env) : 9;
    const int TPB2 = NWARP * 32;             // 32 outputs per block
    const int nblocks2 = (OUT + 31) / 32;
    size_t shmem2 = (2 * R) * sizeof(float);
    lb_second_kernel<<<nblocks2, TPB2, shmem2>>>(
        z.data_ptr<float>(), Ubp_t.data_ptr<int>(), (const __half*)u1p.data_ptr(),
        Ubr_t.data_ptr<int>(), (const __half*)u1r.data_ptr(), (__half*)y.data_ptr(),
        R, OUT, W_R, NWARP);
    cudaError_t e2 = cudaGetLastError();
    TORCH_CHECK(e2 == cudaSuccess, "lb_second launch failed: ", cudaGetErrorString(e2));
    return y;
}
"""

_CPP_SRC = """
torch::Tensor lb_forward_cuda(torch::Tensor x, torch::Tensor Vbp, torch::Tensor v2p,
                              torch::Tensor sp, torch::Tensor Ubp_t, torch::Tensor u1p,
                              torch::Tensor Vbr, torch::Tensor v2r, torch::Tensor sr,
                              torch::Tensor Ubr_t, torch::Tensor u1r, int64_t mode);
"""

_mod = None


def build(verbose=False):
    global _mod
    if _mod is None:
        _mod = load_inline(
            name="lb_gemv_cuda",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["lb_forward_cuda"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-ccbin", "clang-14"],
            verbose=verbose,
        )
    return _mod


def lb_forward_cuda(x, Vbp, v2p, sp, Ubp_t, u1p, Vbr, v2r, sr, Ubr_t, u1r, mode=0):
    """T==1 forward. Ubp_t/Ubr_t must ALREADY be transposed (W_R, out) -- do it at pack time."""
    mod = build()
    return mod.lb_forward_cuda(x.contiguous(), Vbp, v2p, sp, Ubp_t, u1p,
                               Vbr, v2r, sr, Ubr_t, u1r, mode)
