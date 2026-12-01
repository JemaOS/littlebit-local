# Notes on the official code (bugs found and workarounds)

Upstream repo: [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit),
commit used: `42d658b0c79f76450b34b6a3547462c7cdc3e1a0` (2026-10-09, *Fix bit extraction in
binary_unpacker #22*) — the same commit the community "LittleBitLLM" recipe pins.

These problems were found by running the code **as-is**; the workarounds live in our scripts
(`scripts/lbcommon.py`, import order, VRAM guard) — the upstream tree is untouched.

## 1. Circular import `quantization.modules` ↔ `quantization.utils`

```
ImportError: cannot import name 'LittleBitLinear' from partially initialized module
'quantization.modules' (most likely due to a circular import)
```

`quantization/modules/littlebit.py` does `from quantization.utils.binary_packer import binary_packer`,
which triggers `quantization/utils/__init__.py` → `quant_util` → `from quantization.modules import
LittleBitLinear` while that package is still initialising.

*Workaround*: import `quantization.utils` **before** `quantization.modules` (which is what `main.py`
does). Proper upstream fix: make `utils/__init__.py` lazy (`__getattr__`).

## 2. `LittleBitLinear.split_dim_used` raises `AttributeError`

```python
@property
def split_dim_used(self):          # reads self._split_dim
    ...
```
but the registered buffer is `self._split_dim_final`:
```
AttributeError: 'LittleBitLinear' object has no attribute 'split_dim_used'
```
Any model inspection (`print(model)`, `extra_repr`, analysis scripts) breaks.
*Workaround*: use `int(m._split_dim_final)`. Fix: correct the property (one line).

## 3. Building under `torch.device("meta")` breaks modelling-module imports

`quantization/hub.py::load_quantized_model` builds the skeleton inside `with torch.device("meta")`.
Importing `transformers.models.opt.modeling_opt` (and others) inside that context fails:

```
RuntimeError: Failed to import transformers.models.opt.modeling_opt because of the following error:
Tensor.item() cannot be called on meta tensors
```

*Workaround*: pre-import `transformers.models.<model_type>.modeling_<model_type>` before entering the
context (`scripts/lbcommon.py::preimport_model_module`).

## 4. `deepspeed` must be imported before `lm_eval`/`transformers` (eval.py)

Otherwise `transformers.modeling_utils` loads `deepspeed` mid-initialisation and hits circular import
#1. The community recipe ships the same fix as `recipe/patches/eval-import-fix.patch`.

## 5. `_decompose_matrix` forces CUDA whenever it is visible

```python
calc_device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else original_device
```
On a machine where the GPU is **already occupied by another workload** (here LM Studio, ~8.5 of
12 GB), the SVD initialisation goes to the GPU and fails with `CUDA error: out of memory` — even when
CPU was requested.

*Workaround*: `scripts/lbcommon.py::decide_device_env()` (called **before** `import torch`) sets
`CUDA_VISIBLE_DEVICES=""` when free VRAM is below a threshold, which makes
`torch.cuda.is_available()` false inside the upstream code.

## 6. Other observations (not blocking bugs)

- `main.py` imports `deepspeed`, `GPUtil` and `wandb` **unconditionally** → our local training
  (`scripts/train_local.py`) reuses `KDTrainer` + `apply_littlebit_patch` without those dependencies.
- `min_split_dim: 8` (default): on small matrices at very low BPW the rank is clamped to the floor,
  so the real BPW is higher than the target (e.g. OPT-125M at 0.1 BPW → 0.12–0.24 depending on the
  layer). Keep this in mind when comparing size/quality.
- The KD loss (`utils/kd_utils.py`) uses `batchmean` over the **batch** dimension (not
  "tokens × vocab"): its magnitude is ≈ `seq_len × KL` nats, which is not the usual convention
  (worth knowing before comparing loss curves).
- `get_eval_loaders` forces `tokenizer.bos_token_id = 1` and `eos_token_id = 2` (Llama/OPT
  convention); harmless for GPT-2/OPT/Qwen (no special token added) but do not reuse it elsewhere.
- The official repo ships **no CUDA kernels**, so the paper's "11.6×" is not reproducible with the
  released code (see README §6).
