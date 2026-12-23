# AGENTS.md

## What this repo is

Fork of [CyberTimon/RapidRAW](https://github.com/CyberTimon/RapidRAW) — a GPU-accelerated, non-destructive RAW editor — being ported to HarmonyOS/OpenHarmony. Tauri v2 app: React 19 + TypeScript frontend in `src/`, Rust backend in `src-tauri/`.

- `main` mirrors upstream RapidRAW (Windows/macOS/Linux + Android); `feature/harmonyos-port` is the port work.
- **`docs/porting/HARMONYOS_PORTING.md` (Chinese, this branch's `docs/`) is the authoritative porting doc**: phase progress, verified command sequences, risk register. Read it before touching port code; do not reconstruct its recipes from memory.
- Port strategy: Tauri community `feat/open-harmony` branch wired in via `[patch.crates-io]` in `src-tauri/Cargo.toml`. While patches are in place, **all platforms build against the fork** (tauri 2.11.5, not upstream 2.12).

## Commands

Frontend (repo root):

- `npm start` — full app (`tauri dev`); `npm run dev` — frontend only (Vite, port 1420, strictPort)
- `npm run typecheck` / `lint` / `lint:fix` / `format` / `format:check`
- `npm run tauri build` — release build; `npm run start:tethering` — dev with the `tethering` feature (macOS/Linux only, needs `libgphoto2`)
- i18n (15 locales): `npm run i18n:extract` — extract new keys; `npm run i18n:check` — sync + runtime check

Rust — always in `src-tauri/` (no workspace; `rust-toolchain.toml` pinning Rust 1.98 lives there, not at repo root):

- CI hard gates, exact commands: `cargo fmt -p RapidRAW -- --check` and `cargo clippy --all-targets --all-features -- -D warnings`

## No test suite

No frontend tests, no Rust unit tests. Verification = lint + typecheck + clippy + fmt check + `i18n:check`, then manually exercising the affected surface in the running app. UI smoothness changes: scripted replay in `bench/` (see `bench/README.md`; only same-machine scripted-vs-scripted runs are comparable). **One mandatory exception: AI model golden tests (next section).**

## AI model golden tests (mandatory)

Every model the app runs at inference time must have a golden test — ORT/ONNX set: SAM, EfficientSAM3 (encoder/decoders), U-2Net/skyseg, BiRefNet, DepthAnything V2, CLIP, LaMa, NIND, MediaPipe face-landmarks/selfie, superres (`2xBHI`); CANN `.om` set: `nind_v2`, `u2net`. No new model ships, and no runtime change lands, without one.

- **Definition**: fixed, seeded input (synthetic tensor or fixture image) run through the **production inference path** → output checked against a recorded golden reference: **NaN/Inf count must be 0**, plus min/max/mean (float outputs) or a byte digest (mask/patch outputs) within tolerance. Baseline values are recorded in the test report under `docs/testing/reports/` the first time they are captured.
- **Run on host x86** whenever a model file, its URL/SHA pin (`ai/models.rs`), or inference-path Rust code changes.
- **Run on a real OHOS device** whenever `scripts/build-ort-ohos.ps1` changes (flags, patches, ORT pin) or a model is first enabled on OHOS. Cross-compiled MLAS kernels can silently emit all-NaN output that only surfaces as garbage pixels: BUG-2026-11-23-01 (`lama_fp16.onnx`, fp32 I/O, 1837056/1837056 NaN on the OHOS build while x86 official builds were healthy; found only via on-device pixel diff, fixed by disabling fp16 dispatch in `scripts/build-ort-ohos.ps1`). Precedent harnesses: the `[lama] output stats` log + NaN guard in `ai/lama.rs` (in-app), and the x86 Python ORT probe with fixed input + stats comparison (isolation).
- **fp16-weight models (`*_fp16.onnx`) get the golden test on every runtime/platform change without exception** — the fp16 kernel path is the historically broken one.
- New models or runtime changes must add/update the matching TC-AI cases in `docs/testing/TEST_CASES.md` §3.12 (lightraw-qa skill maintenance rule).

## Conventions & gotchas

- **All user-visible strings go through i18next** (`t()`); no literal JSX text — locale JSONs in `src/i18n/locales/` must stay in sync or `i18n:check` fails.
- **First Rust build downloads ONNX Runtime**: `src-tauri/build.rs` fetches it from HuggingFace, sha256-verifies it into `src-tauri/resources/` (gitignored, cached). Builds need network the first time; on CN networks seed `onnxruntime.dll` there from `hf-mirror.com` (same URL path) — build.rs verifies whatever is on disk and skips the download.
- **Runtime AI models** (SAM/U-2Net/DepthAnything/CLIP/LaMa) download from `hf-mirror.com` into `app_data_dir()/models/` — no seeding needed. On OHOS the app_data_dir is a FUSE mount that denies `rename()` (EACCES): `persist_downloaded_asset` in `ai_processing.rs` must keep its plain byte-copy fallback.
- `src-tauri/src/lib.rs` is the monolith hub registering ~127 Tauri IPC commands; per-feature modules sit beside it (`gpu_processing.rs`, `raw_processing.rs`, `file_management.rs`, `android_integration.rs`, `ohos_integration.rs`, …) with heavy `cfg` platform gating (Rust edition 2024).
- Frontend renders via Canvas 2D / Konva — **no WebGL/WebGPU**. GPU work is Rust-side wgpu: direct surface rendering (desktop) or compute + readback + IPC bitmap (Android/Linux/OHOS).
- State lives in zustand stores (`src/store/use*Store.ts`); `src/App.tsx` wires everything — views in `src/components/views/`, panels in `src/components/panel/`, custom titlebar in `src/window/`.
- Main window is frameless/transparent, created at runtime (`"create": false` in `tauri.conf.json`). Tauri v2 capabilities in `src-tauri/capabilities/`.
- `src-tauri/gen/` (except `gen/android/`) and `src-tauri/libs/` are generated/local artifacts — gitignored, never edit. **The OHOS ArkTS bridge layer is the tracked exception**: `src-tauri/ohos/` holds `EntryAbility.template.ets`, `Index-page.template.ets`, `module.template.json5` (permissions + want-filters) and `icons/` (branded launcher/start icons). `tauri ohos init` writes the tauri fork's vanilla templates into `gen/ohos` exactly once (it never derives OHOS icons from `src-tauri/icons/`), so `scripts/build-ohos.ps1` §2.91/§2.92 syncs the tracked sources into `gen/` before every build. **Never edit the gen copies directly — the build overwrites them**; edit the tracked templates.

## HarmonyOS port rules (`feature/harmonyos-port`)

Violating any of these breaks builds — details in `docs/porting/HARMONYOS_PORTING.md` §6. New OHOS integration code belongs in `src-tauri/src/ohos_integration.rs`.

- **The OHOS target satisfies `target_os = "linux"`** (with `target_env = "ohos"`), so bare `target_os = "linux"` / `any(windows, linux)` gates pull GTK/webkit2gtk into OHOS builds. Established cfg vocabulary: OHOS `target_env = "ohos"`; mobile `any(target_os = "android", target_env = "ohos")`; desktop Linux `all(target_os = "linux", not(target_env = "ohos"))`; desktop trio `any(windows, macos, all(linux, not(ohos)))`.
- **Never run bare `cargo update`.** Cargo.lock is load-bearing: the archmage trio (archmage 0.9.28 + archmage-macros 0.9.28 + magetypes 0.9.26) breaks all aarch64 builds if macros drifts, and `windows` is hand-pinned to 0.62.2 (gpu-allocator vs wgpu-hal conflict). Update with explicit package lists, then re-verify host and `aarch64-unknown-linux-ohos` checks.
- **Cross-compile env vars are shell-only** (`ORT_SKIP_DOWNLOAD`, `CMAKE_TOOLCHAIN_FILE`, `CMAKE_GENERATOR`, `OHOS_NDK_HOME`, plus `CC`/`CXX`/`AR` suffixed with the full target triple — cc-rs needs them; PATH wrappers alone are not enough). Never commit them to `.cargo/config.toml` — cargo `[env]` is global and poisons host builds. Only per-target linker/CC wrappers go in `src-tauri/.cargo/config.toml` (gitignored, machine-local; fresh clones have none — setup: doc §6.1/§8).
- Focused port verification: with the §6.1 shell env set, both `cargo check` (host) and `cargo check --target aarch64-unknown-linux-ohos` in `src-tauri/` must pass.
- `OHOS_HOME`/`OHOS_NDK_HOME` must be the SDK root (`.../sdk/default/openharmony`), not the `native` dir. On Windows hosts, SDK paths must be space-free (junction alias) or cc-rs splits HMS includes and aws-lc-sys/ring fail to compile.
- OHOS builds compile ONNX Runtime v1.22.0 from the pinned `src-tauri/vendor/onnxruntime` submodule (`scripts/build-ort-ohos.ps1`, auto-run by `scripts/build-ohos.ps1`; output in `src-tauri/libs/ohos/<abi>/`, gitignored). **`ohrs build` wipes `gen/ohos/entry/libs/<abi>/`**, so ORT + the NDK `libc++_shared.so` (ORT's DT_NEEDED; cmake only ships arm64) must be injected into the unsigned HAP after packaging — `scripts/build-ohos.ps1` (in-repo) automates this. `ort` is load-dynamic; AI features degrade gracefully when missing.
- `src-tauri/vendor/openharmony-ability/` is a vendored pin (upstream master dropped the `webview` feature the wry fork needs) — don't update casually; unwind notes sit above the patch table in `Cargo.toml`.
- `@tauri-apps/api` is pinned to 2.11 in `package.json` to match the Rust fork — keep both in the same major.minor. OHOS commands go through the cargo-installed tauri-cli fork (`cargo install tauri-cli --git https://github.com/tauri-apps/tauri --branch feat/open-harmony`, provides the `ohos` subcommand); desktop dev uses npm `@tauri-apps/cli`. `npm run tauri ohos ...` does not exist.
- `tauri-plugin-dialog` must stay OHOS-excluded in three synchronized places — Cargo.toml dependency section, plugin registration in `lib.rs`, and capabilities (`src-tauri/capabilities/dialog.json`, platform-scoped) — its `rfd` backend pulls GTK into OHOS builds.

- `tauri-plugin-http` and `tauri-plugin-clerk` are desktop-only too: plugin-http's setup resolves `app_cache_dir()` via the desktop XDG path (FUSE user storage, EPERM) and aborts the whole app at startup, so both are registered under `cfg(not(target_env = "ohos"))`; the frontend treats OHOS as `unsupported` for cloud auth.
- **Never call `app.path().app_data_dir()` / `app_cache_dir()` / `app_config_dir()` directly in port code** — use `crate::app_paths::*`. The tauri fork resolves them with desktop XDG semantics on OHOS (FUSE, EPERM); the app_paths helpers redirect to `/data/storage/el2/base`. AI model downloads (`ai_processing::get_models_dir`) and the AI-jobs journal depend on this.
- **⚠️ 军规：OHOS 上不得并发创建多个 wgpu 设备，也不得在启动阶段预创建解码 GPU** — Maleoon 驱动家族（v200/B322/v300）均存在 `vkCreateDescriptorSetLayout` 相关的 SEGV 缺陷。2026-11-28 一天因此崩溃 40+ 次（BUG-25/26/33），四轮排查链：
  1. B322（平板）两线程并发 vkCreate* 撕裂驱动容器指针 → 加 `GPU_OBJECT_CREATION` 全局锁修复（`8b9bf411`）
  2. v200（手机）首帧门控在 device-lost 重建路径不生效 → 重置 `OHOS_GPU_WINDOW_OPEN`（`081a58b0`）
  3. v200 warmup"成功"后仍崩、flag 被移除 → 无限崩循环 → 成功后保留 flag（`686e4e96`）
  4. **根因**：后台 decode 预热线程在同一适配器上创建第二个 wgpu 设备 → v200 必崩 → OHOS 上不再启动该线程（`5cf8986a`），decode GPU 按需惰性初始化

  5. **第 5 轮（2026-12-03/04，BUG-2026-12-03-02）**：deferred 主线程首帧窗在 v200 仍概率性 SIGSEGV（9/60 冷启 = 15.0%，Wilson CI 8.1–26.1%；锁屏/解锁无关；Mate 60/910 对照 0/38 异族）。符号化栈 = 设备创建期**第一个** `vkCreateDescriptorSetLayout`（wgpu-hal `Device::new` 内部 BGL）；反汇编 + 跨进程同值故障地址 + 寄存器标签字节野值（`"et_physi"`/`"vlocalCo"`/`"ord_S0"`）⇒ **驱动全局描述符池容器 packed 字段被当指针的确定性缺陷**（`docs/porting/MALEOON_V200_DEFECT_REPORT.md`），概率仅来自路径/槽命中。OHOS 已单 device（decode 共享主 device，`context.rs` BUG-2026-11-28-33/36 修复），**无第二创建事件可消除**；时机/线程/锁类缓解全部证伪。**规则**：不得再为此缺陷尝试时机类修复；厂商报告 + OTA 后按本条配方复测（18 冷启/轮）；GLES 后端降级（v200 族）仅作厂商不修且发布候选仍崩时的预案

  **规则**：
  - `get_or_init_gpu_context` 内不得 `thread::spawn` 任何会调用 `request_device` 或 `vkCreate*` 的闭包（OHOS cfg 排除）
  - 新增 GPU 预热/预热线程前必须验证 v200（Mate 80）**和** B322（GEM-W40）零崩溃 ≥6 次冷启动
  - 所有 GPU 对象创建爆发点（管线编译、设备创建）必须持 `GPU_OBJECT_CREATION` 锁
  - `.gpu_warmup_crash_flag` 写入后**不移除**（永久 sticky，除非显式重新启用 warmup）；删除 app-config 文件可重新启用
  - 遇到 `SIGSEGV in libmaleoon_*.so / hvgr_v200.so` 时，先拉 faultlog 符号化（`llvm-symbolizer -e target/aarch64-unknown-linux-ohos/debug/liblightraw.so <pc>`），再分析是否为多设备/多线程创建路径
  - **冷启崩溃轮的判据纪律（2026-12-04 增补）**：① `The vulkan backend crashed while starting the GPU last time` WARN **不是崩溃证据**——`fallback.rs begin_attempt()` 的 attempt json 在 force-stop 循环里必然残留（没走到 `gpu_started()` 就杀进程），仅作 suspected 记账；② 每轮必须校验 app.log 的 `Using GPU adapter:` 行含 `(Vulkan`，否则该轮作废（attempt 累积 confirmed 后非显式 backend 会被**静默切 GL**，"零崩溃"成假阴性）；③ 非 root 机 faultlog 不可读时，崩溃判定用 pidof 存活 + hilog `CppCrash/onProcessDied` + app.log 止于 `DownlevelCapabilities`（request_device 段截断）三证
- `cargo tauri ohos build` must run from the repo root (beforeBuildCommand resolves `package.json` from CLI cwd); on Windows use `npm.cmd`. **HAP packaging and signing work end-to-end** (recipe: doc §6.3 + §8; signing material in untracked `.csr/SIGNING.md` — private keys: `.csr/`, `*.p12`, `*.p7b`, `*.jks` must never be committed; AppGallery listing pending a clean aarch64 release rebuild + on-device install). **Never run standalone `hvigorw assembleHap`** — hvigor calls back into the parent CLI's WebSocket, which only exists while `cargo tauri ohos build` is running.
- **A release artifact must not contain debug build output.** AppGallery rejects packages carrying debug info (audit issue "软件包中包含调试信息" — doc §6.17). `scripts/build-ohos.ps1` builds **debug by default** (passes `-d` to the tauri CLI), so anything that leaves the machine — AGC submission, hand-off, release smoke — needs `-Release`; the CLI's own cargo step resolves the release profile from the absence of `-d`, and the script additionally exports `LIGHTRAW_BUILD_MODE=release` so the synced `hvigorfile.template.ts` (§2.92 sync) forwards `--release` to the hvigor-side `dev-eco-studio-script` pass — without it that pass validates `target/<triple>/debug/` and a release-only checkout dies with `00308018 failed to read library` (2026-11-30; the old `-- --release` passthrough is gone: keeping both would duplicate the flag). `-Release` also defaults the release profile to thin LTO (`CARGO_PROFILE_RELEASE_LTO=thin` + CGU 16) for link speed — pass `-Lto fat` to restore the manifest's fat `lto = true` for AGC submissions. Three leak sources, each to re-check on the built package: ① the HAP embedding a dev-profile `liblightraw.so` (release is visibly smaller — recalibrated 2026-11-26 on v1.7.1+tethering: release 171.4 MB vs debug 188.6 MB, a weak 1.1× ratio; the old 40.5/56.4 MB pair predates the §6.28 rename and the strip/LTO config drift flagged in doc §8.1, so size alone is now a weak signal — the zero-DWARF/symtab scan in ② is the hard gate); ② the machine-provided `src-tauri/libs/ohos/<abi>/*.so` (ORT + the CANN set) keeping `.debug_*` sections/symtab — `llvm-strip --strip-unneeded` them and keep the `.unstripped` original beside it; ③ hvigor packing `ets/sourceMaps.map`. Verify on the produced HAP: no `ets/sourceMaps.map` entry, zero DWARF/symtab in every packed `.so`, `.so` size in the release range.

- **Phone UI lives in `src/components/phone/**`; `scripts/check-phone-isolation.mjs` is a hard CI gate** (own job in `lint.yml`). Shared files reach the phone space only through the 4 mount points (`App.tsx`, `views/EditorView.tsx`, `panel/Editor.tsx`, `views/LibraryView.tsx`). The gate checks **two** things: ① every module-reference form pointing into `components/phone` — static, side-effect `import '...'`, dynamic `import()`, `import.meta.glob`, re-export (an import-only `... from` regex missed four of these); ② the phone UI state tokens (`phoneInspector`, `phoneSheet`, `phoneFilmstripOpen`, `phonePanelContentHeight`) appearing in a shared file outside the mount points and the state owners (`store/useUIStore.ts`, `types/ui.ts`, `hooks/useAndroidBackHandler.ts`, `hooks/useAppNavigation.ts`). Adding a mount point or owner is a design decision — justify it in the PR.
- **Phone layout maths stays in phone space, not in the mount host.** The floating inspector's height is *measured*, not guessed: `PhoneInspector` observes its natural content height (ResizeObserver → `phonePanelContentHeight`) and `EditorView` clamps it. `groups.ts` carries `panelHeightRatio` (first-paint seed only) and `panelMaxRatio` (ceiling for scrollable-list content — masks 0.62, inline sections 0.58-0.62 — so the preview stays visible while editing). Tools that render a shared `h-full` panel (`kind: 'panel'`: crop/AI/presets/export/LUT) are **excluded from measurement**: feeding their height back ratchets the panel to the maximum. Ratios alone cannot work — content scales with viewport **width** (the curve canvas is `aspect-square`) while a ratio scales with viewport **height**, which is why every hand-tuned ratio needed re-tuning per device (2026-12-01).
- **Never constrain the shared `Editor`'s internal containers from phone CSS.** A `.phone-canvas-top .flex-1.relative.overflow-hidden { max-height: … !important }` rule matched **three** nested Editor containers at once (root → viewport → image container), each subtracting the offset, driving the Konva Stage to zero height → every photo rendered blank white (2026-12-01). Preview top-alignment is done by sizing a wrapper the mount host owns (`EditorView`, chrome 64px + width-fitted image height).

## CI

- `lint.yml` (PRs + main): frontend format/lint/i18n checks are advisory; **`cargo fmt`, `cargo clippy -D warnings`, and `scripts/check-phone-isolation.mjs` are hard gates** (the isolation gate runs as its own job with no `continue-on-error`).
- `ci.yml` (main) / `pr-ci.yml` (PRs): full build matrix via reusable `build.yml` — Windows/macOS/Linux (x64 + ARM), tethering variants, Android aarch64. `release.yml` builds on GitHub release creation.
