# cann-probe — device-side CANN `.om` runner for golden evals

Replaces the lost `%TEMP%\opencode\cannkit\hiai_mr_test7.c` harness
(`docs/npu/MINDSPORE_LITE_NPU_EVAL.md` §8.4). **Source is tracked on purpose** —
the TEMP copy vanished and blocked the kirin 9000s golden run (TC-AI-27 §5).

## What it is

A ~250-line C probe that mirrors the app's production `.om` loader
(`src-tauri/src/ohos_integration.rs` `om` module) lifecycle:

1. `dlopen` `libai_fmk_tensor.so` → `libai_fmk_model_runtime_core.so` →
   `libai_fmk_hcl_model_runtime.so` (dependency order registers sonames for
   DT_NEEDED; bare soname first, `/data/local/tmp/<soname>` fallback)
2. `HIAI_MR_BuiltModel_RestoreFromFile` → IO desc query (dims via
   `HIAI_NDTensorDesc_GetDim` 0..7 take-while ≥0, bytes via `GetByteSize`)
3. `ModelInitOptions_Create` + `HIAI_HCL_ModelInitOptions_SetPerfMode` (4 for
   small-op-dense CNNs) → `ModelManager_Init(mgr, opts, model, NULL)`
4. **ION-backed facade buffers** via
   `HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc` (plain tensor.so buffers
   SIGSEGV inside Run; fd<0 is refused, harness-proven gate)
5. feed inputs (`--infile idx:path` raw f32, else `--fill F`), `ModelManager_Run`,
   dump outputs as `<prefix>_out<idx>.bin`
6. teardown in app-proven order: buffers → `Deinit` → `Destroy`

Links only libc; every vendor symbol is `dlsym`'d, so no CANN import libs are
needed at build time.

## Build / run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\cann-probe\build-cann-probe.ps1
hdc -t <key> file send scripts\cann-probe\cann_probe_aarch64 /data/local/tmp/cann_probe
hdc -t <key> shell "chmod 755 /data/local/tmp/cann_probe"
hdc -t <key> shell "cd /data/local/tmp && ./cann_probe nind_v2.om --infile 0:nind_input.bin --dump x90s_nind --perfmode 4 --iters 1"
hdc -t <key> file recv /data/local/tmp/x90s_nind_out0.bin npu-models\eval\
```

Compare against the ORT CPU reference with `npu-models/eval/compare_outputs.py`
(device prefixes `x90` / `xe90` / `x90s`; NIND gets PSNR, selfie argmax
agreement, face pixel/score/presence max_abs). Golden bar from X90/XE90
(2026-10-30): face ≤0.93 px, selfie ≥99.88% argmax, NIND PSNR ≥69.4 dB,
**NaN/Inf count 0** (lama_fp16 all-NaN precedent, BUG-2026-11-23-01).

## Gotchas (campaign-proven)

- Run inputs/outputs MUST be ION/DMA-backed (step 4) — host-memory buffers
  crash inside `ModelManager_Run` (`GetFd_V2 → IONTensorBuffer::GetFd`).
- `SetPerfMode` return value is garbage; verify with Get (three-point check).
  Valid domain 0-4; 5 is refused.
- From a `/data/local/tmp` shell process some vendor libs are namespace-
  unreachable on certain ROMs; if `dlopen` fails, push the three facades (and
  their DT_NEEDED closure from `src-tauri/libs/ohos/<abi>/`) beside the probe —
  the soname fallback path picks them up.
- `hdc shell` strips quotes around grep patterns with pipes — filter on the
  PowerShell side instead.
- **Run takes arrays of buffer HANDLES — never cast your slot struct array to
  `void**`.** The first probe version did and only multi-output models died:
  the impl reads `out[i]` by pointer stride, so `out[1]`/`out[2]` picked up
  `Slot0.data`/`Slot0.bytes`; face's third "handle" was its out0 byte size
  (5736=0x1668) dereferenced in `GetData_Impl` (SIGSEGV@0x1668, faultlog x0
  match). Single-output models only read `out[0]` and survived, which made it
  look like a scalar-output vendor bug (2026-12-03, fixed; XE90 re-run
  reproduces the 2026-10-30 face baseline bit-exactly).
