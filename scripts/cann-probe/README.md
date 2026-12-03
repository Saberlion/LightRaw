# cann-probe — device-side CANN `.om` runner for golden evals

Replaces the lost `%TEMP%\opencode\cannkit\hiai_mr_test7.c` harness
(`docs/MINDSPORE_LITE_NPU_EVAL.md` §8.4). **Source is tracked on purpose** —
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
- **Multi-output models with scalar outputs SIGSEGV in Run** (face_landmarks:
  3 outputs, two of them 4-byte scalars): `RunV3 → CheckSameAndSaveTensors →
  NDTensorBuffer_GetData_Impl` MAPERR, reproducible on kirin9020 AND XE90 with
  this probe (2026-12-03, TEST_REPORT_2026-12-03-cann-m80.md) while the older
  lost harness handled them — buffer construction for scalar descs is the
  suspect. Not a product risk: the app's `.om` registry ships only
  nind_v2/lama_fp32w/2xBHI (single tensor-ish IO); face runs ORT. Until fixed,
  face_landmarks golden stays covered by the 2026-10-30 X90/XE90 harness run
  only.
