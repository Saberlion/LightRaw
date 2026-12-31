# SAM ViT-b encoder: block-wise global attention (CPU path)

`sam_vit_b_01ec64_encoder.onnx` (int8 QKV projections, fp32 attention) is the subject-mask encoder on
devices without the X90/XE90 NPU chain. Its four global-attention blocks (2, 5, 8, 11) each materialise
four `[12, 4096, 4096]` tensors in a row - scores, two relative-position additions, softmax output - at
805 MB each. One cold run of the model peaks at 3.5 GB of RSS; inside the app on a Mate 80 the subject
mask raised the process from 1.25 GB (editor) to 4.68 GB and lowered MemAvailable from 4.95 GB to
2.48 GB (2026-12-31, TC-AI-63; the low-memory killer acts at about 1 GB).

| Script | Purpose |
|---|---|
| `lean_attention_rewrite.py` | Rewrites the global-attention blocks to run over blocks of query positions (`--rows`, default 512): per block the scores, the two bias additions, the softmax and the product with the values are computed on a `[12, rows, 4096]` tensor, then the block outputs are concatenated. Softmax is over the keys, so the result is unchanged - it is bit-identical on the host and on the device. Window blocks, the int8 projections and the relative-position einsums are untouched. |
| `lean_verify.py` | Runs the original and the rewritten model on one fixed input and compares the outputs (NaN/Inf, min/max/mean, max absolute and relative difference, cosine). |

Measured with `scripts/npu/device/ort_timeline.c` on an XE90 (ONNX Runtime 1.22.0 aarch64, 8 threads,
cold run, same uint8 input):

| Model | Session load | Run | Peak RSS | Output min / max / mean |
|---|---|---|---|---|
| original | 0.22 GB | 4.29 s | 3.51 GB | -0.804771 / 0.809310 / 0.013659 |
| `--rows 512` | 0.22 GB | 4.28 s | 1.39 GB | identical |
| `--rows 256` | 0.22 GB | 4.1 s | 1.23 GB | identical |
| `--rows 128` | 0.22 GB | 4.0 s | 1.14 GB | identical |

The remaining ~0.9 GB is the live set of the first transformer blocks (quantised matmul intermediates,
BiasGelu buffers, one attention block) that the allocator keeps after its first use; it does not depend
on the thread count. Host check (`onnxruntime` 1.23, random uint8 input): max difference 0, cosine 1.

Status: verified as a prototype; the rewritten file is not bundled by `build-ohos.ps1` yet.

```
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/c/workspace/LightRaw && \
  /home/w/cann92/venv310/bin/python scripts/npu/sam_encoder/lean_attention_rewrite.py \
    <sam_vit_b_01ec64_encoder.onnx> <out.onnx> --rows 512 && \
  /home/w/cann92/venv310/bin/python scripts/npu/sam_encoder/lean_verify.py \
    <sam_vit_b_01ec64_encoder.onnx> <out.onnx> <input.u8> u8 1,3,1024,1024"
```
