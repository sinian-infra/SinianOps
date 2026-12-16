# SinianOps (`sinian_ops`)

Standalone, framework-agnostic high-performance operator library for **PPU SM89+ (Sail)**, designed to run alongside `acblas`, `deep_gemm`, and `pla` with zero dependency on any serving framework.

The initial operator family (`bf16_12bit`) implements **lossless-precision 12-bit PRMT-LUT8 BF16 weight compression with on-chip register decompression** for both **Dense GEMM** (MLP, GDN projections, QKV, LMHead) and **Generalized Gated-SiLU MoE**, cutting decode weight HBM bandwidth and MoE weight VRAM footprint by **~25%** while preserving BF16 accuracy (`cos >= 0.99998`, strict per-tensor accuracy gate `rel_L2 <= 1e-4` & `max_drop <= 1e-3`).

The package is architected to grow across future precision formats (e.g., 10/11-bit, W4A8/W4A16) and kernel families (GEMM, MoE, Attention, GDN, fused epilogues/norms) under the unified `sinian_ops` namespace.

```text
sinian_ops/
├── version.py                  # Package version
├── jit/                        # Shared JIT compiler, flock cache & PPU header discovery
├── csrc/                       # Bundled CUDA sources grouped by operator family
│   ├── gemm/bf16_12bit_dense.cu
│   └── moe/bf16_12bit_moe.cu
├── gemm/                       # Dense GEMM operators (sinian_ops.gemm)
└── moe/                        # MoE operators (sinian_ops.moe)
```

---

## Installation

### Prerequisites
- Linux x86_64 with PPU SM89+ (e.g., ZW-M890P) and Sail/PPU PyTorch
- `deep_gemm` (for PPU `tc02` MMA / `actlize` AIU-DMA compile-time headers used during JIT compilation)

### Install from source / build wheel

```bash
# Editable / direct install (no build isolation in PPU containers)
pip install --no-build-isolation --no-deps .

# Build a reusable wheel
pip wheel --no-build-isolation --no-deps --wheel-dir dist .
```

JIT-compiled extensions are cached under `${SINIAN_OPS_CACHE_DIR:-~/.cache/sinian_ops_jit}` with cross-process file locking (`fcntl.flock`) and content-SHA256 keys.

---

## Quick Start

### 1. Dense BF16 12-bit GEMM

```python
import torch
from sinian_ops.gemm import pack_dense, unpack_dense, gemm_bf16_w12bit

w = torch.randn((12288, 4096), dtype=torch.bfloat16, device="cuda") * 0.02
bias = torch.randn((12288,), dtype=torch.bfloat16, device="cuda") * 0.1
x = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda")

# Accuracy-gated 12-bit packing (returns None if shape/accuracy gate rejects)
packed = pack_dense(w)

# On-chip PRMT-LUT8 decompression + tc02 MMA GEMM (returns None outside decode regime)
y = gemm_bf16_w12bit(x, packed, bias=bias)

# Lossless-precision unpack back to BF16 if needed
w_bf16 = unpack_dense(packed)
```

### 2. Generalized BF16 12-bit Gated-SiLU MoE

```python
import torch
from sinian_ops.moe import pack_moe, unpack_moe, moe_bf16_w12bit

# Arbitrary aligned (E, I, H) where 1 <= E <= 4096, H % 256 == 0, I % 128 == 0
w13 = torch.randn((256, 1024, 2048), dtype=torch.bfloat16, device="cuda") * 0.02
w2 = torch.randn((256, 2048, 512), dtype=torch.bfloat16, device="cuda") * 0.02
packed_moe = pack_moe(w13, w2)  # ~25% smaller than raw BF16

x = torch.randn((16, 2048), dtype=torch.bfloat16, device="cuda")
scores = torch.randn((16, 256), dtype=torch.float32, device="cuda")
topk_weights, topk_ids = torch.topk(torch.softmax(scores, dim=-1), k=8, dim=-1)

y = moe_bf16_w12bit(
    x,
    packed_moe,
    topk_weights,
    topk_ids.to(torch.int32),
    routed_scaling_factor=1.0,
)
```

---

## How 12-bit PRMT-LUT8 Compression Works

1. **Per-16-row exponent LUT**: Standard BF16 stores `[sign:1 | exp:8 | mantissa:7]`. Trained LLM BF16 weights cluster tightly within a narrow 7–8 exponent range per 16-row tile (plus exact zeros).
2. **12-bit layout (`1.5 bytes/weight`)**: Each weight is split into an 8-bit low byte (`sign + mantissa7`) and a 4-bit high nibble (`sign_bit_zero_flag + 3-bit LUT index`), paired with an 8-entry exponent LUT per 16 rows.
3. **Strict per-tensor accuracy gate**: `verify_12bit_accuracy()` checks every 16-row tile on GPU before packing and rejects any tensor with `rel_L2 > 1e-4` or `max_abs_drop > 1e-3` (30–100× tighter than BF16 machine epsilon `~4e-3`). Exact zeros are preserved bit-for-bit.
4. **On-chip register decompression**: Kernels load 12-bit tiles from HBM and reconstruct BF16 directly in registers via `__byte_perm` immediately before `tc02` TensorCore MMA — zero extra HBM round-trips.

---

## Verified Benchmarks on ZW-M890P (PPU SM89, Paired CUDA Graph Replay)

### Dense GEMM vs Native BF16 (`acblas` / `F.linear`)

| Workload | Shape `(N × K)` | `M=1` | `M=4` | `M=16` | `M=32` | `M=64` | Cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense MLP Up | `12288 × 4096` | **1.19×** | **1.22×** | **1.24×** | **1.07×** | fallback | `1.000000` |
| Dense QKV + Bias | `12288 × 4096 + b` | **1.13×** | **1.09×** | **1.08×** | fallback | fallback | `0.999996` |
| Dense MLP Down (Split-K=4) | `4096 × 12288` | **1.24×** | **1.49×** | **1.44×** | **1.15×** | fallback | `1.000000` |
| Dense MLP Up (Large) | `18944 × 5120` | **1.33×** | **1.36×** | **1.33×** | **1.29×** | fallback | `1.000000` |
| Fused GDN `qkvzba` (TP1) | `12352 × 2048` | **1.29×** | **1.29×** | **1.30×** | **1.10×** | fallback | `1.000000` |
| Fused GDN `qkvzba` (TP2, 64-row pad) | `6176 × 2048` | **1.01×** | **1.22×** | **1.22×** | fallback | fallback | `1.000000` |
| Fused GDN Large | `24704 × 4096` | **1.32×** | **1.33×** | **1.32×** | **1.28×** | fallback | `1.000000` |
| LMHead (`151936 × 2048`) | `151936 × 2048` | **1.38×** | **1.32×** | **1.34×** | **1.31×** | **1.17×** | `1.000000` |
| LMHead (`152064 × 4096`) | `152064 × 4096` | **1.29×** | **1.25×** | **1.27×** | **1.26×** | **1.17×** | `1.000000` |

### Generalized Gated-SiLU MoE vs Triton BF16 Fused MoE

| Model Family | `(E, H, I, topk)` | `M=1` | `M=4` | `M=16` | `M=64` | `M=128` | `M=256` | Cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-35B-A3B | `(256, 2048, 512, 8)` | `0.97×` *(warm-L2)* | **1.39×** | **1.26×** | **1.31×** | **1.31×** | **1.24×** | `0.999989` |
| Mixtral-like | `(8, 4096, 1024, 2)` | `0.96×` *(warm-L2)* | **1.37×** | **1.56×** | **1.05×** | fallback | fallback | `0.999988` |
| DeepSeek-like | `(64, 2048, 1024, 6)` | **1.09×** | **1.27×** | **1.30×** | **1.28×** | **1.37×** | fallback | `0.999989` |

---

## SGLang Integration

In `sglang-for-sail`, the Sail hardware backend adapter (`sglang/srt/hardware_backend/sail/bf16_12bit_{weights,moe}.py`) automatically prefers an installed external `sinian_ops` wheel when present and falls back transparently to the in-tree `sglang.kernels.plugin_kernels.sinian_ops` copy:

```python
try:
    from sinian_ops.gemm import pack_dense, gemm_bf16_w12bit, ...
except ImportError:
    from sglang.kernels.plugin_kernels.sinian_ops.gemm import pack_dense, gemm_bf16_w12bit, ...
```

This keeps `sglang-for-sail` self-contained today while allowing zero-churn migration to wheel-based delivery (matching `deep_gemm` / `pla`).

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```
