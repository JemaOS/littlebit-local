# LittleBit local — sub-1-bit quantization of local LLMs (reproduction & working setup)

## About

A reproducible, measured reproduction of LittleBit (NeurIPS 2025) that actually **runs on a single
12 GB consumer GPU**: Dual-SVID initialisation, sub-1-bit QAT distillation, packed-checkpoint export,
local generation, plus the inference optimisations the official repo does not ship (scale folding
into 2 GEMMs, Triton and hand-written CUDA kernels on 1-bit packed factors, CUDA-graph decoding).
Every claim below is backed by a `logs/*.json` artefact.

Local reproduction of *LittleBit: Ultra Low-Bit Quantization via Latent Factorization*
(Banseok Lee, Dongkyu Kim, Youngcheon You, Youngmin Kim — NeurIPS 2025, arXiv:2506.13771),
built on the official code ([SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit)),
with a concrete goal: **make a compressed model actually run here**, then measure honestly what
it costs in quality and gains in memory/speed.

Paper source used: `arXiv-2506.13771v5/main.tex`.

---

## 1. Hardware & constraints

| Resource | Value |
|---|---|
| GPU | NVIDIA RTX 4070 SUPER, 12 GB (sm_89, 56 SMs, ~330 GB/s), shared with the desktop |
| CPU | 32 threads |
| RAM | 188 GB |
| Disk | 1.8 TB free |
| Python | 3.12 (local venv, no conda) |

Everything below runs on this single consumer GPU. When the GPU was occupied (LM Studio), the
pipeline fell back to CPU automatically; results are labelled CPU/GPU accordingly.

## 2. Setup (reproducible)

```bash
python3 -m venv venv
venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
venv/bin/pip install -r requirements-local.txt      # transformers==4.51.3, datasets, accelerate, bitsandbytes
git clone https://github.com/SamsungLabs/LittleBit repo
python3 fetch_model.py facebook/opt-1.3b models/opt-1.3b tf_model.h5 flax_model.msgpack
```

`fetch_model.py` is a dependency-free HF downloader (urllib); the `OPT` repos ship an fp16
`pytorch_model.bin` plus useless `tf_model.h5` / `flax_model.msgpack` (skipped).

## 3. Paper ↔ code fidelity

| Paper | Official code | Verified |
|---|---|---|
| `W ≈ UVᵀ`, binarised factors | `LittleBitLinear._decompose_matrix` (`svd_lowrank(q=split_dim)`, `U = U_t√S`, `V = √S Vᵀ`) | ✅ |
| Scales `h`,`g`,`ℓ` (Eq. 3) | `u1`=h, `v2`=g, `u2`=ℓ_u, `v1`=ℓ_v, `ℓ = ℓ_u ⊙ ℓ_v` | ✅ |
| `Ŵ_pri = diag(h)U_sign diag(ℓ)V_signᵀ diag(g)` (Eq. 5) | forward `(((x*v2) @ Vqᵀ) * (v1*u2)) @ Uqᵀ * u1` | ✅ (max diff 5e-7, `scripts/test_module_math.py`) |
| Dual-SVID init: truncated SVD + rank-1 SVD on `|U|`,`|V|` | `_rank_one_decompose` on `abs(U)`,`abs(V)` | ✅ |
| Residual compensation (Eq. 8–10) | second identical path initialised on `W − Ŵ_pri,0` | ✅ |
| SmoothSign (gradient `tanh(100x)`) | `quantization/functions/binary.py` (`alpha=100`) | ✅ |
| `L = KL + 10·MSE_hidden` | `utils/kd_utils.py` (`l2l_loss_scale=10`) | ✅ |
| Effective BPW `s(a+b+16)+16(a+b)` / `ab` (×2 with residual) | `_compute_eff_bits` | ✅ (exact, unit-tested) |

**Upstream bugs found (worked around without patching the repo)** — details in
[`UPSTREAM_NOTES.md`](UPSTREAM_NOTES.md):

1. Circular import: `quantization.modules` must be imported **after** `quantization.utils`.
2. `LittleBitLinear.split_dim_used` reads `self._split_dim` (the buffer is `_split_dim_final`).
3. `quantization/hub.py` builds the skeleton under `torch.device("meta")`; importing some
   `transformers.models.<x>.modeling_<x>` modules inside that context raises
   `Tensor.item() cannot be called on meta tensors`.
4. `main.py` imports `deepspeed`/`GPUtil`/`wandb` unconditionally (no single-GPU path).
5. `_decompose_matrix` moves the SVD to CUDA whenever it is visible → OOM when the GPU is busy.
6. `min_split_dim: 8` floors the rank of small matrices at very low BPW (real BPW > target).

## 4. Scripts

| Script | Purpose |
|---|---|
| `scripts/test_module_math.py` | unit tests: forward == explicit effective weight, split_dim/BPW formulas |
| `scripts/init_ppl.py` | load FP → **Dual-SVID init** → WikiText-2 PPL + reconstruction diagnostics + real-size report |
| `scripts/run_bpw_sweep.py` | FP + 1.0/0.55/0.3/0.1 BPW sweep (resumable, writes `logs/*.json`) |
| `scripts/train_local.py` | local QAT (KD, SmoothSign, no DeepSpeed), saves packed checkpoints |
| `scripts/eval_saved.py` | PPL + generation of a packed checkpoint through the official loader |
| `scripts/generate.py` | local inference + memory/tok-s report |
| `scripts/lbcommon.py` | helpers (model module pre-import, VRAM guard) |
| `scripts/run_full_pipeline.py` | resumable end-to-end pipeline: FP → init → QAT → eval |
| `scripts/prepare_c4.py` | bounded C4 dataset with the **upstream** preprocessing (~40 M tokens) |
| `scripts/report.py` | aggregates `logs/*.json` into `RESULTS.md` |
| `scripts/bench_speed.py` | FP16 vs LittleBit speed, interleaved A/B, min-of-N (prefill/decode/memory) |
| `scripts/profile_decode.py` | CUDA profiling (kernels/token, time per kernel) |
| `scripts/fastlb.py` | **folds LittleBit layers into 2 GEMMs** (scales folded, residual concatenated) |
| `scripts/graph_decode.py` | greedy decoding under **CUDA Graph** (StaticCache, static shapes) + equivalence check |
| `scripts/lb_triton.py` | **Triton kernels on 1-bit packed factors** (in-register unpack, split-K) |
| `scripts/lb_layer_bench.py` | layer benchmark (MLP 28672×8192, 0.1 BPW) vs FP16 cuBLAS + correctness |
| `scripts/tune_layer.py` | tile/warp sweep for the packed kernels |
| `scripts/lb_cuda.py` | **hand-written CUDA GEMV kernels** (2 launches/layer, bit-plane shared layout) |
| `scripts/lb_packed_model.py` | full-model integration of the packed kernels + PPL + bench + memory |

## 5. Results

All PPL on WikiText-2 (validation), `seqlen=2048`, unless stated otherwise. Every number comes from
a `logs/*.json` report.

### 5.1 OPT-125M — pipeline validation

| Config | PPL | Notes |
|---|---|---|
| FP32 (reference) | **27.66** | |
| Dual-SVID init, 1.0 BPW | 11 237 | initialisation alone destroys the model (expected) |
| Dual-SVID init, 0.3 BPW | 206 152 | |
| **QAT 30 steps @0.3 BPW** | **2 289** | 90× better than init → training works |
| init error (Frobenius, global) | 0.75 / 0.89 / 0.96 | 1.0 / 0.3 / 0.1 BPW (rank-only SVD: 0.53 / 0.82 / 0.94) |

### 5.2 Joint-ITQ (LittleBit-2) helps, and more so at low bit rates

| OPT-125M | init error | init PPL |
|---|---|---|
| 1.0 BPW, no ITQ | 0.7500 | 11 237 |
| 1.0 BPW, **with ITQ (50 iters)** | **0.6335** | **8 768** |
| 0.55 BPW, no ITQ | 0.8257 | 39 106 |
| 0.55 BPW, **with ITQ (50 iters)** | **0.7602** | **6 683** |

ITQ is an **orthogonal** rotation of the factor pair: it does not change the truncated-SVD error
but aligns the factors with the binary hypercube, cutting the binarisation error. The gain grows as
the bit rate drops. It is the mechanism enabled (`use_itq: true`) in the community recipe.

### 5.3 OPT-1.3B — the paper's model

Paper reference (after full QAT: 5 epochs, ~1 B tokens, 4×H100):
FP 14.62 → 1.0 BPW 20.33 → 0.55 23.35 → 0.3 28.30 → 0.1 53.76.

| Config | WikiText-2 PPL | Details |
|---|---|---|
| FP32 | **14.6237** | ✅ matches the paper (14.62) → evaluation protocol validated |
| init 1.0 BPW | 18 211 | real BPW 1.044 — **15.3×** compression (linears) |
| init 0.55 BPW | 18 975 | real BPW 0.601 — **26.6×** |
| init 0.3 BPW | 13 093 | real BPW 0.340 — **47.1×** |
| init 0.1 BPW | 14 502 | real BPW 0.132 — **121.1×** |
| **QAT 6000 steps @0.55 + ITQ** | **68.1** | 18 975 → 68.1 (**×279**) ; 292 MB on disk of which **81 MB** binary ; 69.9 tok/s ; coherent text |
| QAT 3000 steps @0.55 + ITQ | 77.9 | −29 % vs no-ITQ at equal budget |
| QAT 3000 steps @0.55 | 109.5 | 81 MB binary ; 43 tok/s ; coherent |
| **QAT 3000 steps @0.3** | **146.5** | 13 093 → 146.5 (**×89**) ; 254 MB of which 42 MB binary ; grammatical but factually wrong |
| QAT 600 steps @0.1 | 536.5 | 14 502 → 536.5 (**×27**) ; 224 MB of which 11 MB binary |
| QAT 200 steps @0.1 (CPU) | 775.4 | 8.6 tok/s |

Best model — OPT-1.3B @0.55 BPW + Joint-ITQ, 6000 steps (10 M tokens seen, 5 epochs):
`"The capital of France is"` → **`" the French capital of the Republic of France. The French capital
is located in the city of Paris, in the north-west of the city."`**

### 5.4 C4 vs WikiText-2: the ranking flips depending on the measured domain

Two identical models (OPT-1.3B @0.55 + ITQ, same init, same protocol); only the **training data**
changes. Cross-domain evaluation (140 chunks of 2048 tokens):

| Training data | tokens seen | WikiText-2 PPL | C4 PPL |
|---|---|---|---|
| FP32 (reference) | — | **14.62** | **14.73** |
| WikiText-2 train (5.06 epochs) | 10 M (2 M unique) | **68.1** | 187.2 |
| C4 + WikiText-2 (1 epoch) | 40.4 M unique | 71.8 | **70.3** |

- The WikiText-2 model wins on the domain it saw 5 times, but collapses out of domain (187.2).
- The C4 model is **stable on both** (70.3 / 71.8) and is **2.7× better on C4**.
- Conclusion: WikiText-2 PPL alone **rewards domain overfitting**. Averaged over both domains,
  C4 (≈71.0) beats WikiText-2 (≈127.7) by 1.8×.
- Remaining gap to the paper (23.35): 40.4 M tokens vs ~1 B (25× less data).

### 5.5 Independent validation on a released checkpoint

`LittleBitLLM/littlebit-qwen3-8b-0.55bpw` (Qwen3-8B @0.55 BPW, 0.5 epoch on 1×H200) was downloaded
(2.85 GB) and run **here** through the official loader: 252 `LittleBitLinear`, **466 MB of binary
factors + 24 MB of scales**.

| Metric | Published | **Measured here** |
|---|---|---|
| WikiText-2 PPL (146 chunks) | 24.48 | **24.4770** ✅ |
| Generation | — | `" Paris, and the city is the capital of the French Republic. The capital is located in the French Riviera, which"` |
| Throughput | — | 1.26 tok/s on CPU (fp32), 163.7 tok/s on GPU (see §6.12) |

Two proofs in one: the loader/eval harness is **exact** (PPL identical to 4 significant digits), and
a **trained** LittleBit model generates coherent text locally.

## 6. Speed: what the released code gives, and what we had to add

The paper claims **11.6×** at 0.1 BPW. The official repo ships **no CUDA kernels** (no `.cu`, no
Triton, no `csrc/`), so that number is *not reproducible as shipped*. We measured the PyTorch path,
then implemented the missing optimisations (§6.7–6.12).

### 6.1 Measurement protocol

`scripts/bench_speed.py`: same GPU, same dtype, both models **resident and measured alternately**
(interleaved A/B), **min over N passes**. This matters: the machine is noisy (Chromium/VS Code/
ffmpeg), and decode is launch-bound — naive measurements varied by 2×. Prefill = forward on
`(batch, seqlen)`; decode = greedy generation with KV cache.

### 6.2 The shipped path is slow, and why

Profiling (`scripts/profile_decode.py`): **2 311 CUDA kernels per token** (vs ~600 dense), including
**17 568 elementwise kernels** for 16 tokens. Each linear does `(((x*v2) @ Vᵀ) * (v1*u2)) @ Uᵀ * u1`
**plus** a residual path → 4 matmuls + 4 elementwise ops + Python overhead per layer per token.
Result: slower than FP16 (**0.79× prefill, 0.54× decode** at 0.55 BPW).

### 6.3 Fusion: the scales are constant, so fold them into the factors

At inference the scales are constant, so for each path `p` (primary, residual):

```
y_p = (((x * v2_p) @ V_p^T) * (v1_p*u2_p)) @ U_p^T * u1_p
    = x @ A_p @ B_p        with  A_p = (V_p * v2_p)^T          (in, r)
                                B_p = (U_p * s_p * u1_p^T)^T    (r, out),  s_p = v1_p*u2_p
```

and the two paths merge by **concatenation along the latent axis**:
`A = [A_pri | A_res] (in, 2r)`, `B = [B_pri ; B_res] (2r, out)`, so `y = x @ A @ B + bias`.
**Each layer becomes 2 cuBLAS GEMMs, zero elementwise kernels, zero Python broadcast.**
(`scripts/fastlb.py::fuse_littlebit`.)

- Kernels per token: **2 311 → 694** (−70 %); CUDA time/token: 6.39 ms → **4.77 ms**.
- **Numerically neutral**: WikiText-2 PPL identical (68.006 vs 68.108 ; 146.246 vs 146.455 ;
  536.510 vs 536.534), max logit diff ≈ 5e-2 on a scale of 2.4 (fp16 rounding over 24 layers).

### 6.4 Fusion results (OPT-1.3B, float16, ×FP16 dense = 1.00)

| Bit rate | prefill bs1×2048 | prefill bs8×512 | decode bs1 | VRAM | Disk |
|---|---|---|---|---|---|
| FP16 dense | 23 685 tok/s (1.00×) | 24 138 | 132.4 tok/s (1.00×) | 2.45 GB | 2.6 GB |
| @0.55 **raw** | 18 671 (**0.79×**) | 20 500 (0.85×) | 71.1 (**0.54×**) | 1.40 GB (1.75×) | 292 MB (8.9×) |
| **@0.55 fused** | **31 492** (**1.33×**) | **33 500** (1.39×) | **168.5** (**1.27×**) | 1.40 GB | 292 MB |
| **@0.3 fused** | **42 233** (**1.79×**) | **45 400** (1.88×) | **178.6** (**1.33×**) | 0.83 GB (2.95×) | 254 MB |
| **@0.1 fused** | **58 574** (**2.47×**) | **65 400** (2.71×) | **178.1** (**1.32×**) | **0.39 GB** (**6.38×**) | ~110 MB |

Fusion turns LittleBit from *slower* into **faster than FP16** (×1.27–2.47), at identical quality,
with 1.75–6.4× less memory: ~**2.4× better** than the raw path in decode, ~1.7× in prefill.

### 6.5 CUDA Graphs: correct but low payoff (until the kernels are fast enough)

`scripts/graph_decode.py`: dynamic prefill, then **one captured decode step** (preallocated
StaticCache, fixed buffers, `graph.replay()`).

- **Equivalence: 32/32 tokens identical** to eager, same text.
- With the fused PyTorch path: 199 vs 186 tok/s (+7 %) — the bottleneck was the GEMV themselves
  (1×2048 · 2048×528: very low GPU utilisation), not the launch gaps.

### 6.6 Why 11.6× cannot come from the dense-factor path

1. **At 0.55 BPW the rank cancels the compute saving**: `2 × 2r(a+b) ≈ a·b` MACs (1.03× dense) —
   the gain is purely memory. The compute gain only appears lower (×1.8 at 0.3, ×2.7 at 0.1).
2. **The paper's 11.6× comes from kernels absent from the repo** (A100, popcount binary GEMM, full
   fusion). Here the factors stay **dense fp16 in VRAM**: 215 MB/token read instead of ~14 MB if the
   bits were kept packed and consumed by the kernel. That ~15× is what explains their order of
   magnitude.

### 6.7 The 11.6× **is reached at layer level** (Triton kernels on packed 1-bit factors)

`scripts/lb_triton.py` reads **1-bit packed factors** (int32, 32 signs per word), expands them
**in registers** into fp16 tiles and runs the two GEMMs with `tl.dot` — never materialising dense
matrices. Kernel 1 is parallelised by **split-K with atomics** (otherwise only 5 blocks for 56 SMs).

Paper's layer: Llama2-70B MLP (`out=28672`, `in=8192`), 0.1 BPW (`r=320` with residual), vs FP16
`F.linear` (cuBLAS), RTX 4070 SUPER, min over 30 interleaved calls:

| T (tokens) | FP16 cuBLAS | packed kernel | **speedup** |
|---|---|---|---|
| **1** | 0.990 ms | **0.059 ms** | **×16.7** (14.5–17.8 over 6 runs) |
| 16 | 1.011 ms | 0.062 ms | ×16.4 |
| 64 | 1.202 ms | 0.115 ms | ×10.5 |
| 512 | 3.075 ms | 0.674 ms | ×4.6 |
| 2048 | 13.214 ms | 2.621 ms | ×5.0 |

- **Correctness**: relative error 4.6e-4 vs the fp32 reference (max |Δ| = 0.09 on a scale of 29).
- **Why it decreases with T**: at T=1 FP16 is bound by reading 470 MB of weights (0.99 ms ≈ 470 MB /
  470 GB/s) while the packed kernel reads only **2.7 MB** (×172 less). At T≥512 FP16 becomes
  compute-efficient and the MAC ratio (**5.4×** at 0.1 BPW) binds — hence ×4.6–5.0.
- Reproduce: `python scripts/lb_layer_bench.py --correctness --perf --shapes 1 64 512`
  (artefact: `logs/lb_layer_0.1.json`).

### 6.8 Full-model integration of the packed kernels

`scripts/lb_packed_model.py` replaces every `LittleBitLinear` (144 in OPT-1.3B, 252 in Qwen3-8B) by a
module calling the packed kernels: 4 launches per layer (2 per path, because `u1` differs between
primary and residual, which forbids the 2-GEMM merge used for dense factors).

- **Correctness**: WikiText-2 PPL **68.077** vs 68.007 dense (Δ +0.07 = noise), per-layer error
  ~1e-3, **32/32 identical tokens** under CUDA Graph.
- **Memory is the real win**: **90 MB of weights in VRAM vs 1 265 MB** for dense factors (**14×**),
  total peak **1.62 vs 2.76 GB** (−41 %), at the same speed and quality.

### 6.9 Hand-written CUDA kernels: 64 → **163.7 tok/s** on the 8B

`scripts/lb_cuda.py` replaces Triton for decoding (T=1) with **two CUDA kernels per layer**:

- **stage 1** (`z = (x·v2)Vᵀ·s`, primary + residual in the same launch): one **warp per rank**,
  pre-scaled activations in shared memory, warp reduction.
- **stage 2** (`y = u1p·(z_p U_pᵀ) + u1r·(z_r U_rᵀ)`): one **lane per output**, factors
  **transposed at pack time** (`(W_R, out)`) for coalesced reads, **intra-block split-K over 9 warps**
  plus a shared-memory reduction (no atomics), 4 accumulators per path.
- Bits are never materialised: `(w >> j) & 1` → `±1` directly in the FMA.

| Qwen3-8B @0.55 BPW (12 GB) | decode bs1 | prefill | peak VRAM |
|---|---|---|---|
| Triton + CUDA Graph (§6.8) | 64.4 tok/s | 2 332 tok/s | 2.98 GB |
| **hand-written CUDA, eager** | 57.7 tok/s | — | 3.24 GB |
| **hand-written CUDA + CUDA Graph** | **163.7 tok/s** | 2 317 tok/s | 3.24 GB |

Quality unchanged (same coherent text, PPL 24.48). Artefact: `logs/qwen3_8b_cuda_bench.json`.
From **10 % to 25 % of the memory ceiling** (~645 tok/s at 330 GB/s).

### 6.10 Optimisation journal: what paid, what did not

| Step | tok/s (8B, bs1) |
|---|---|
| Triton packed, 4 launches/layer, eager | 21.1 |
| Merged paths (2 launches/layer) | 31.4 |
| + CUDA Graph | 57.3 |
| + tuned tiles | 64.4 |
| **+ hand-written CUDA kernels** | **149.5** |
| + 32-way shared bank conflict fixed (bit-plane layout: 43 → 18 µs/layer) | 156.0 |
| + stage-2 split raised to 9 warps | 161.7 |
| + 8 accumulator chains in stage 1 | **163.7** |

Rejected, with numbers (so nobody redoes them):

- `Σ(2b−1)x = 2Σbx − Σx` to save 3 of 6 ops → **23.4 vs 17.9 µs**: it re-reads all of shared; the
  kernel is shared-bandwidth bound, not ALU bound.
- dropping the shared staging of `x` (direct global/L2 reads) → **44.3 vs 28.6 µs**.
- persistent cooperative kernel: **only ~4 %** on sm_89 (no distributed shared memory, so the `z`
  round-trip through global memory cannot be removed; it only saves one launch per layer).

Per layer (4096×4096, r=576): stage 1 **17.9 µs**, stage 2 **12.2 µs**, ≈24.5 µs total against a
~6 µs memory floor, over **252 strictly sequential modules** — that sequential chain is the
remaining factor.

### 6.11 Batch decoding: the throughput lever (serving)

Static-shape CUDA-Graph decoding at bs>1 with the packed kernels (`scripts/graph_decode.py
--batch N`), OPT-1.3B @0.55:

| batch | aggregate tok/s | per sequence |
|---|---|---|
| 1 | **501.9** | 501.9 |
| 4 | 814.0 | 203.5 |
| 8 | **1 549.7** | 193.7 |

Per-sequence latency is flat (~200–500 tok/s) while **aggregate throughput scales ×3.1 at bs=8** —
the weight reads are amortised. For a single user the mono-stream number is what matters; for serving,
the batch row is.

## 7. Community reference (H200) — a realistic benchmark

The community project [LittleBitLLM/littlebit](https://huggingface.co/LittleBitLLM/littlebit) publishes
the exact recipe and hardware measurements that confirm our analysis:

| Model / BPW | GPU | s/step | peak VRAM | trainable params |
|---|---|---|---|---|
| Qwen3-0.6B @0.55 | 1×H100 80 GB | 1.03 | — | — |
| Qwen3-8B @0.55 | 1×H200 141 GB | 2.84 | ~107 GB | **3.7 B** |

Published result (early checkpoint, **0.5 epoch ≈ 10 350 steps ≈ 8.5 h on H200**):
Qwen3-8B @0.55 BPW → **WikiText-2 PPL 24.48** (BF16 9.73), C4 32.10 (13.30), ARC-C 19.5 (chance).

Takeaways: trainable-parameter counts are huge (3.7 B for an 8B at 0.55 BPW) → full QAT is out of
reach on CPU; even a full-GPU operator stops at 0.5 epoch. `use_itq=True` (Joint-ITQ, LittleBit-2) is
**enabled** in their recipe. Their `eval.py` hits the same DeepSpeed↔transformers circular import
(their `eval-import-fix.patch` does what `scripts/lbcommon.py` does here). Confirmed: **BPW applies to
linear layers**, embeddings and `lm_head` stay BF16.

## 8. Limitations

- The paper uses **4×H100 and ~1 B tokens** of QAT per configuration; we run on CPU/a single
  consumer GPU with a few million tokens. Final PPLs are therefore far from the paper's; the point is
  a **correct, reproducible pipeline** plus measured trade-offs.
- Embeddings and `lm_head` are **not** quantised (upstream excludes `lm_head`), so the advertised BPW
  concerns the internal linear layers; on small models embeddings dominate the file size.
- The 11.6× is a **layer-level** figure (as in the paper). End-to-end at bs=1, decoding is a chain of
  sequential layers (latency-bound), so the memory-ceiling fraction is 25 %, not 100 %.

## 9. Licenses

- **Upstream code** (`SamsungLabs/LittleBit`): Apache-2.0 — cloned into `repo/`, **not vendored**
  here (see `UPSTREAM_NOTES.md` for the exact commit and required fixes).
- **This repository** (scripts, reports, docs): original work; license at your discretion.
- **Third-party checkpoint evaluated** `LittleBitLLM/littlebit-qwen3-8b-0.55bpw`: CC BY-NC 4.0
  (non-commercial) plus `Qwen/Qwen3-8B`'s own license. No weights are redistributed here.
- **Base models** `facebook/opt-125m` / `facebook/opt-1.3b`: Meta OPT license (not redistributed).

## 10. Journal

- 2026-10-22: environment + repo + models; unit tests pass; OPT-1.3B sweep launched; first compressed
  OPT-125M checkpoint (0.3 BPW) saved, reloaded and run locally (PPL 2289).
- 2026-10-22: resumable pipeline (`run_full_pipeline.py`), VRAM guard (GPU hidden when busy), GPU
  watchdog cron; discovered the trained community Qwen3-8B @0.55 checkpoint.
- 2026-10-22: exact reproduction of the paper's FP baseline (OPT-1.3B **14.6237** vs 14.62); ITQ gain
  quantified; `RESULTS.md` generated; QAT OPT-1.3B @0.1 launched; repo published on GitHub JemaOS.
- 2026-11-27: §6 "speed": FP16 vs LittleBit on OPT-1.3B @0.55/0.3/0.1. Prefill ×0.88/×1.00/×1.28;
  decode ×0.66/×0.57/×0.60; memory ×1.75/×2.95/×6.38. No CUDA kernels in the official repo → the
  paper's 11.6× is not reproducible as shipped.
- 2026-12-01: **inference fusion** (`fastlb.py`): 2 GEMMs/layer, 2 311 → 694 kernels/token, identical
  PPL. LittleBit goes from ×0.79/×0.54 to **×1.33/×1.27** at 0.55 BPW, **×1.79/×1.33** at 0.3 and
  **×2.47/×1.32** at 0.1 (prefill bs8: ×1.39/×1.88/×2.71).
- 2026-12-01: CUDA Graphs (`graph_decode.py`): 32/32 identical tokens, only +7 % → the bottleneck was
  GPU utilisation of small GEMMs, not launches. Batch measurement: 161 → 1 227 tok/s (bs1 → bs8),
  35 → 263 GB/s = memory ceiling.
- 2026-12-01: **11.6× reached at layer level**: Triton kernels on packed 1-bit factors (register
  unpack + split-K) → MLP 28672×8192 @0.1 BPW in **0.059 ms vs 0.990 ms FP16 = ×16.7**
  (14.5–17.8), error 4.6e-4.
- 2026-12-01: full-model packed integration: PPL 68.077 vs 68.007, 32/32 identical tokens under
  graph; eager 52 tok/s → **155.6 tok/s under graph**, and **90 MB of weights in VRAM vs 1 265 MB**.
- 2026-12-01: hand-written CUDA kernels: 8B from 64.4 to **163.7 tok/s** (25 % of the memory ceiling),
  3.24 GB, unchanged quality; bank-conflict fix (43 → 18 µs/layer), split-K tuning, ILP, and three
  documented negative results.
- 2026-12-01: batch decoding under a static-shape graph: OPT-1.3B @0.55 → **501.9 tok/s** at bs=1 and
  **1 549.7 tok/s** aggregate at bs=8.
