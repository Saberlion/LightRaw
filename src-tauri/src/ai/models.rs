#[cfg(target_env = "ohos")]
use crate::ai::model_registry::BIREFNET_LEAN_FILENAME;
use crate::ai::model_registry::{
    BIREFNET_FP16_FILENAME, BIREFNET_FP32_FILENAME, CLIP_MODEL_ASSET, CLIP_MODEL_FILENAME,
    CLIP_TOKENIZER_ASSET, CLIP_TOKENIZER_FILENAME, DECODER_FILENAME, DENOISE_ASSET,
    DENOISE_FILENAME, DEPTH_FILENAME, ENCODER_FILENAME, ESAM3_DECODER_FILENAME,
    ESAM3_FACE_PROMPT_FILENAME, ESAM3_IMAGE_ENCODER_FILENAME, ESAM3_SKY_PROMPT_FILENAME,
    ESAM3_TEXT_ENCODER_FILENAME, FACE_LANDMARKS_FILENAME, FACE_SEGMENTER_FILENAME, LAMA_ASSET,
    LAMA_FP32_ASSET, ModelAsset, NORMAL_ASSET, NORMAL_FILENAME, SHAKE_REDUCTION_FP16_ASSET,
    SHAKE_REDUCTION_FP16_FILENAME, SHAKE_REDUCTION_FP32_ASSET, UPSCALE_ASSET, UPSCALE_FILENAME,
    mask_model_assets,
};
// Pinned download assets (URLs + SHA256) and the feature→asset registry live
// in ai/model_registry.rs since 2026-11-27; this module keeps the runtime
// session paths. The OHOS-only `.om`/`.ms` pins import separately so host
// builds do not see unused-import warnings.
#[cfg(target_env = "ohos")]
use crate::ai::model_registry::{
    CLIP_TEXT_OM_FILENAME, CLIP_TEXT_PROJ_FILENAME, CLIP_VISION_OM_FILENAME, DENOISE_MS_ASSET,
    DENOISE_MS_FILENAME, DENOISE_MS_SHA256, DENOISE_OM_FILENAME, DEPTH_OM_FILENAME,
    ESAM3_DECODER_GEO_FILENAME, ESAM3_DECODER_TF_OM_FILENAME, ESAM3_DECODER_TF_OMC_FILENAME,
    ESAM3_IMAGE_OM_FILENAME, ESAM3_POS2_FILENAME, ESAM3_TEXT_OM_FILENAME,
    FACE_LANDMARKS_OM_FILENAME, FACE_LANDMARKS_OMC_FILENAME, LAMA_OM_FILENAME,
    LAMA_X90_OM_FILENAME, LAMA_XE90_OM_FILENAME, NORMAL_OM_FILENAME, SAM_ENCODER_OMC_FILENAME,
    SELFIE_OM_FILENAME, SELFIE_OMC_FILENAME, SHAKE_REDUCTION_OM_FILENAME, UPSCALE_OM_FILENAME,
};
use crate::ai::processing::{CachedDepthMap, Esam3Features, ImageEmbeddings};
use crate::app::state::AppState;
use crate::effects::maps::EffectMapKind;
use crate::masks::face::FaceAnalysis;
use crate::render::gpu::context::get_or_init_gpu_context;
use anyhow::Result;
use ndarray::{Array, IxDyn};
use once_cell::sync::OnceCell;
use ort::editor::{Graph, Model, Node, ONNX_DOMAIN, Opset};
use ort::environment::Environment;
use ort::ep::CPU;
use ort::memory::Allocator;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use ort::value::{Outlet, Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager};
use tokenizers::Tokenizer;
use tokio::sync::Mutex as TokioMutex;

const UPSCALE_SPATIAL_DIMS: [&str; 2] = ["h", "w"];

/// HIAI_HCL perf-mode optimum for small-op-dense CNN graphs (§8.4: NIND
/// 1.8× over the default 2; transformer/FFC graphs keep 2).
#[cfg(target_env = "ohos")]
const OM_PERF_MODE_CNN: i32 = 4;
/// Static input side of the LaMa `.om` graph; the ORT path keeps variable
/// 32-aligned sizes (docs/npu/LAMA_CANN_NPU_ANALYSIS.md §3).
#[cfg(target_env = "ohos")]
pub(crate) const LAMA_OM_SIDE: usize = 768;

type Shared<T> = Arc<Mutex<T>>;

static GPU_FAILED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

const EFFECT_MAP_IDLE: Duration = Duration::from_secs(30);

const INTERACTIVE_IDLE: Duration = Duration::from_secs(120);

/// Object removal (the XE90 13-segment `.om` chain especially) is expensive to
/// reload (~47 s) while its parked sessions are only ~4.5 GB, so keep them
/// parked much longer than the interactive models. Still reaped eventually.
const REMOVAL_IDLE: Duration = Duration::from_secs(1800);

const REAP_INTERVAL: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParkedModel {
    EffectMap(EffectMapKind),
    RemovalEncoder,
    RemovalUnet,
    RemovalDecoder,
    Lama,
}

static PARKED_SESSIONS: Mutex<Vec<(ParkedModel, ModelSession, Instant)>> = Mutex::new(Vec::new());

static REAPING_SESSIONS: Mutex<bool> = Mutex::new(false);

static SESSION_GENERATION: AtomicU64 = AtomicU64::new(0);

static LAMA_RUNNING: TokioMutex<()> = TokioMutex::const_new(());

const VERIFIED_LEDGER: &str = "verified.json";

const HASH_CHUNK: usize = 1 << 20;

#[cfg(target_os = "macos")]
const COREML_CACHE_DIR: &str = "coreml-cache";

#[cfg(target_os = "macos")]
const COREML_READY: &str = "ready";

#[cfg(target_os = "macos")]
static COREML_COMPILE: Mutex<()> = Mutex::new(());

static VERIFIED_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// Dual-path model loading (OpenHarmony packaging)
//
// Release HAPs carry a curated high-frequency model set inside the package
// (resources/rawfile/models/, injected by scripts/build-ohos.ps1 -Release);
// debug builds ship none. Bundled models load straight from the HAP via
// commit_from_memory - nothing is extracted or copied to app data. Anything
// not bundled follows the classic path: download into the app-data models
// dir (sha256-verified, then commit_from_file). A file already present in
// the models dir always wins over the bundle, keeping the download dir an
// override / hot-update channel.
// ---------------------------------------------------------------------------

/// Where a model's bytes come from when a session is built.
#[derive(Clone)]
enum ModelSource {
    /// Bytes read from the HAP rawfile bundle (OHOS release builds only).
    Bundled { filename: String, bytes: Vec<u8> },
    /// File under the app-data models dir (download/sideload channel).
    File(PathBuf),
}

impl ModelSource {
    fn path(&self) -> Option<&Path> {
        match self {
            ModelSource::File(path) => Some(path),
            ModelSource::Bundled { .. } => None,
        }
    }

    fn gpu_key(&self) -> PathBuf {
        match self {
            ModelSource::File(path) => path.clone(),
            ModelSource::Bundled { filename, .. } => PathBuf::from(filename),
        }
    }

    fn resolve(filename: &str, models_dir: &Path) -> ModelSource {
        let path = models_dir.join(filename);
        if path.exists() || !has_bundled_model(filename) {
            ModelSource::File(path)
        } else {
            match read_bundled_model(filename) {
                Some(bytes) => ModelSource::Bundled {
                    filename: filename.to_string(),
                    bytes,
                },
                None => ModelSource::File(path),
            }
        }
    }
}

#[cfg(target_env = "ohos")]
pub(crate) fn has_bundled_model(filename: &str) -> bool {
    crate::ohos_integration::rawfile_models::has(filename)
}

#[cfg(not(target_env = "ohos"))]
pub(crate) fn has_bundled_model(_filename: &str) -> bool {
    false
}

#[cfg(target_env = "ohos")]
fn read_bundled_model(filename: &str) -> Option<Vec<u8>> {
    crate::ohos_integration::rawfile_models::read(filename)
}

#[cfg(not(target_env = "ohos"))]
fn read_bundled_model(_filename: &str) -> Option<Vec<u8>> {
    None
}

#[cfg(target_env = "ohos")]
fn persist_downloaded_asset(dest: &Path, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Err(anyhow::anyhow!(
            "Downloaded asset for {} was empty",
            dest.display()
        ));
    }

    let parent = dest.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot determine parent directory for downloaded asset {}",
            dest.display()
        )
    })?;
    fs::create_dir_all(parent)?;

    let file_name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid downloaded asset path {}", dest.display()))?;
    let tmp_path = dest.with_file_name(format!(".{}.download", file_name));

    {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }

    if let Err(rename_error) = fs::rename(&tmp_path, dest) {
        // A stale destination is the common recoverable case on a normal file
        // system: drop it and retry the rename once. Both steps may themselves
        // fail (e.g. a read-only parent on OHOS), in which case the copy
        // fallback below still gets a chance.
        if dest.exists()
            && !dest.is_dir()
            && fs::remove_file(dest).is_ok()
            && fs::rename(&tmp_path, dest).is_ok()
        {
            return Ok(());
        }
        // Some OHOS file systems (the FUSE app-data mount) deny rename() while
        // allowing ordinary writes, so retrying cannot help. Fall back to a
        // plain byte copy and drop the temp file (D-31).
        log::warn!(
            "[ai] rename({}) failed ({}); falling back to byte copy",
            dest.display(),
            rename_error
        );
        fs::copy(&tmp_path, dest)?;
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

/// Materialise a model bundled in the HAP rawfile set into the app-data models
/// dir. The CANN (`.om`) and MindSpore Lite (`.ms`) engines take a filesystem
/// path, not a memory buffer, so the bundle is extracted once and then reused
/// exactly like a downloaded/sideloaded model. Returns `None` when the model is
/// neither on disk nor in the bundle. A file that is already on disk is kept
/// unless it is a stale extraction of the bundled copy (see
/// `bundled_copy_is_stale`).
#[cfg(target_env = "ohos")]
fn provision_bundled_model(
    app_handle: &tauri::AppHandle,
    filename: &str,
) -> Result<Option<PathBuf>> {
    let dest = get_models_dir(app_handle)?.join(filename);
    if dest.exists() && !bundled_copy_is_stale(&dest, filename) {
        return Ok(Some(dest));
    }
    if !has_bundled_model(filename) {
        return Ok(None);
    }
    log_stale_bundled_copy(&dest, filename);
    let bytes = read_bundled_model(filename)
        .ok_or_else(|| anyhow::anyhow!("bundled model '{filename}' could not be read"))?;
    persist_downloaded_asset(&dest, &bytes)?;
    log::info!(
        "[ai] extracted bundled model '{filename}' ({} bytes) to {}",
        bytes.len(),
        dest.display()
    );
    Ok(Some(dest))
}

/// OHOS: whether the on-disk copy of bundled `filename` differs in size from
/// the file in the HAP. The bundle is the release artefact: an extraction
/// left behind by an older app version has the same name but different
/// bytes, and reusing it would silently run the old model (2xBHI v1 vs v4
/// and the LaMa FFC rewrite share name, IO shape and file name).
#[cfg(target_env = "ohos")]
fn bundled_copy_is_stale(dest: &Path, filename: &str) -> bool {
    match (
        fs::metadata(dest).map(|meta| meta.len()),
        crate::ohos_integration::rawfile_models::size(filename),
    ) {
        (Ok(on_disk), Some(bundled)) => on_disk != bundled,
        _ => false,
    }
}

#[cfg(target_env = "ohos")]
fn log_stale_bundled_copy(dest: &Path, filename: &str) {
    if let (Ok(on_disk), Some(bundled)) = (
        fs::metadata(dest).map(|meta| meta.len()),
        crate::ohos_integration::rawfile_models::size(filename),
    ) {
        log::warn!(
            "[ai] '{filename}' on disk ({on_disk} bytes) differs from the bundled copy ({bundled} bytes); replacing it with the bundled one."
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AiMaskModel {
    Subject,
    Foreground,
    Sky,
    Text,
    Face,
    Depth,
}

// The feature → asset mapping lives in `ai::model_registry::mask_model_assets`
// (single source of truth shared with the Settings model-management view).
pub struct AiModels {
    models_dir: PathBuf,
    use_gpu: bool,
    downloaded: Mutex<HashSet<AiMaskModel>>,
    sam_encoder: Mutex<Option<Shared<ModelSession>>>,
    sam_decoder: Mutex<Option<Shared<Session>>>,
    birefnet: Mutex<Option<Shared<ModelSession>>>,
    esam3_image_encoder: Mutex<Option<Shared<ModelSession>>>,
    esam3_decoder: Mutex<Option<Shared<ModelSession>>>,
    esam3_text_encoder: Mutex<Option<Shared<ModelSession>>>,
    esam3_sky_prompt: Mutex<Option<Arc<Esam3Prompt>>>,
    esam3_face_prompt: Mutex<Option<Arc<Esam3Prompt>>>,
    clip_tokenizer: Mutex<Option<Arc<Tokenizer>>>,
    face_landmarks: Mutex<Option<Shared<ModelSession>>>,
    face_segmenter: Mutex<Option<Shared<ModelSession>>>,
    depth_anything: Mutex<Option<Shared<ModelSession>>>,
    /// OHOS: the shared NPU backend setting captured at construction — the
    /// same `ai_denoise_backend == "npu"` switch that gates denoise/LaMa/
    /// upscale. The mask-side accessors (`depth_anything()`,
    /// `esam3_image_encoder()`) have no `AppHandle`, so they cannot re-read
    /// settings per call. Always false off-OHOS.
    #[cfg_attr(not(target_env = "ohos"), allow(dead_code))]
    npu_backend: bool,
}

fn load_once<T>(
    slot: &Mutex<Option<Shared<T>>>,
    load: impl FnOnce() -> Result<T>,
) -> Result<Shared<T>> {
    let mut slot = slot.lock().unwrap();
    if let Some(loaded) = slot.as_ref() {
        return Ok(Arc::clone(loaded));
    }
    let loaded = Arc::new(Mutex::new(load()?));
    *slot = Some(Arc::clone(&loaded));
    Ok(loaded)
}

/// OHOS: probe once whether this device loads `.omc` files at all. XE90
/// firmware (platform form 10) rejects every `.omc`; `probe` is the smallest
/// bundled one, and `None` means "no probe file available", in which case the
/// usual `.omc` → `.om` order still applies.
#[cfg(target_env = "ohos")]
fn omc_probe_supported(probe: Option<PathBuf>) -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let Some(probe) = probe else {
            return true;
        };
        match crate::ohos_integration::om::OmModel::new(&probe, OM_PERF_MODE_CNN) {
            Ok(_) => true,
            Err(e) => {
                log::info!(
                    "NPU mode: this device rejects .omc models ({e}); using .om builds only."
                );
                false
            }
        }
    })
}

/// OHOS: the `.omc` probe for loaders that have no `AiModels` yet (the Shake
/// Reduction loader). The result is shared with `AiModels::omc_supported`.
#[cfg(target_env = "ohos")]
fn device_takes_omc(app_handle: &tauri::AppHandle, models_dir: &Path) -> bool {
    let probe = provision_bundled_model(app_handle, FACE_LANDMARKS_OMC_FILENAME)
        .ok()
        .flatten()
        .unwrap_or_else(|| models_dir.join(FACE_LANDMARKS_OMC_FILENAME));
    omc_probe_supported(probe.exists().then_some(probe))
}

impl AiModels {
    /// OHOS: resolve a CANN model file. A copy in the models dir (download /
    /// side-load) wins; otherwise materialise the copy bundled in the HAP
    /// rawfile set (`build-ohos.ps1 -Release` puts `$releaseNpuModels` there).
    #[cfg(target_env = "ohos")]
    fn cann_model_path(&self, filename: &str) -> Option<std::path::PathBuf> {
        let dest = self.models_dir.join(filename);
        if dest.exists() && !bundled_copy_is_stale(&dest, filename) {
            return Some(dest);
        }
        if !has_bundled_model(filename) {
            return None;
        }
        log_stale_bundled_copy(&dest, filename);
        let bytes = read_bundled_model(filename)?;
        match persist_downloaded_asset(&dest, &bytes) {
            Ok(()) => {
                log::info!(
                    "[ai] extracted bundled CANN model '{filename}' ({} bytes)",
                    bytes.len()
                );
                Some(dest)
            }
            Err(e) => {
                log::warn!("NPU mode: bundled {filename} extraction failed ({e}).");
                None
            }
        }
    }

    /// Build a fresh ORT `ModelSession` for `filename`. Callers own caching;
    /// the depth `.om` fallback also uses this constructor directly.
    fn build_model_session(&self, filename: &str, use_gpu: bool) -> Result<ModelSession> {
        let source = ModelSource::resolve(filename, &self.models_dir);
        match &source {
            ModelSource::File(path) => prepared_session(path, self.use_gpu && use_gpu),
            ModelSource::Bundled { .. } => {
                build_session(&source, SessionKind::OneShot, self.use_gpu && use_gpu, None)
            }
        }
    }

    fn cpu_session(
        &self,
        slot: &Mutex<Option<Shared<Session>>>,
        filename: &str,
    ) -> Result<Shared<Session>> {
        load_once(slot, || cpu_session(&self.models_dir.join(filename)))
    }

    fn warm(&self, model: AiMaskModel) {
        let loaders: &[fn(&Self)] = match model {
            AiMaskModel::Subject => &[|m| drop(m.sam_encoder()), |m| drop(m.sam_decoder())],
            AiMaskModel::Sky => &[
                |m| drop(m.esam3_image_encoder()),
                |m| drop(m.esam3_decoder()),
            ],
            AiMaskModel::Text => &[
                |m| drop(m.esam3_image_encoder()),
                |m| drop(m.esam3_decoder()),
                |m| drop(m.esam3_text_encoder()),
            ],
            AiMaskModel::Face => &[
                |m| drop(m.esam3_image_encoder()),
                |m| drop(m.esam3_decoder()),
                |m| drop(m.face_landmarks()),
                |m| drop(m.face_segmenter()),
            ],
            AiMaskModel::Foreground | AiMaskModel::Depth => &[],
        };
        std::thread::scope(|scope| {
            for load in loaders {
                scope.spawn(move || load(self));
            }
        });
    }

    fn esam3_text_encoder(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.esam3_text_encoder, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.esam3_text_cann_session() {
                return Ok(session);
            }
            self.build_model_session(ESAM3_TEXT_ENCODER_FILENAME, false)
        })
    }

    pub fn sam_encoder(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.sam_encoder, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.sam_encoder_cann_session() {
                return Ok(session);
            }
            self.build_model_session(ENCODER_FILENAME, false)
        })
    }

    /// OHOS: the ORT model a CANN session built by this `AiModels` switches
    /// to after a run-time NPU failure.
    #[cfg(target_env = "ohos")]
    fn ort_fallback(&self, filename: &'static str) -> OrtFallback {
        OrtFallback {
            models_dir: self.models_dir.clone(),
            filename,
        }
    }

    /// OHOS: can this device load form-16 `.omc` files at all? XE90 firmware
    /// (platform form 10) rejects every `.omc`; probing once with the smallest
    /// bundled `.omc` spares the large ones (the 203 MB SAM encoder) a doomed
    /// extraction and restore. `true` when no probe file is available, so the
    /// usual `.omc` → `.om` order still applies.
    #[cfg(target_env = "ohos")]
    fn omc_supported(&self) -> bool {
        omc_probe_supported(self.cann_model_path(FACE_LANDMARKS_OMC_FILENAME))
    }

    /// OHOS: the per-chip candidate order for a model that ships both an
    /// `.omc` (X90) and an `.om` (XE90) build.
    #[cfg(target_env = "ohos")]
    fn om_candidates(&self, omc: &'static str, om: &'static str) -> Vec<&'static str> {
        if self.omc_supported() {
            vec![omc, om]
        } else {
            vec![om]
        }
    }

    /// OHOS: SAM ViT-b encoder NPU route. X90 runs the single-graph `.omc`
    /// (2320ms); XE90 rejects `.omc` (form-10) and runs the 29-segment `.om`
    /// chain (docs/npu/KIRIN_XE90_SUPPORT.md 晚续 41–43).
    #[cfg(target_env = "ohos")]
    fn sam_encoder_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        let omc_path = self
            .omc_supported()
            .then(|| self.cann_model_path(SAM_ENCODER_OMC_FILENAME))
            .flatten();
        if let Some(om_path) = omc_path {
            match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                Ok(model) if sam_encoder_om_contract_matches(&model) => {
                    log::info!("NPU mode: using CANN SAM ViT-b encoder (.omc single graph).");
                    return Some(ModelSession::cann(
                        model,
                        self.ort_fallback(ENCODER_FILENAME),
                    ));
                }
                Ok(_) => log::warn!(
                    "NPU mode: {} IO contract mismatch, trying the 29-segment chain.",
                    SAM_ENCODER_OMC_FILENAME
                ),
                Err(e) => log::warn!(
                    "NPU mode: {} init failed ({e}), trying the 29-segment chain.",
                    SAM_ENCODER_OMC_FILENAME
                ),
            }
        }
        // XE90: 29-segment chain — every file must be in the models dir (or
        // extracted from the HAP rawfile bundle).
        let mut steps = Vec::with_capacity(crate::ai::sam_chain::SAM_CHAIN_STEPS.len());
        for (filename, inputs, output, input_bytes, output_bytes) in
            crate::ai::sam_chain::SAM_CHAIN_STEPS
        {
            let Some(model) = self.cann_model_path(filename) else {
                log::warn!(
                    "NPU mode: SAM chain file {filename} is missing — encoder stays on ORT."
                );
                return None;
            };
            steps.push(crate::ai::sam_chain::SamStep {
                model,
                inputs: inputs.to_vec(),
                output,
                input_bytes,
                output_bytes: *output_bytes,
            });
        }
        log::info!("NPU mode: using CANN SAM ViT-b encoder 29-segment chain.");
        Some(ModelSession::sam_chain(
            crate::ai::sam_chain::SamChain::new(steps),
            self.ort_fallback(ENCODER_FILENAME),
        ))
    }

    pub fn sam_decoder(&self) -> Result<Shared<Session>> {
        self.cpu_session(&self.sam_decoder, DECODER_FILENAME)
    }

    fn gpu_inference(&self) -> bool {
        self.use_gpu
            && half_precision_gpu()
            && gpu_provider_available()
            && !gpu_failed(&self.models_dir.join(BIREFNET_FP16_FILENAME))
    }

    /// The BiRefNet file this build runs on the CPU. Release HAPs carry the
    /// memory-lean rewrite of the fp32 model; it is the same network with the
    /// deformable sampling reorganised (1.3 GB instead of 5 GB per inference,
    /// BUG-2026-12-30-P08). Everything else keeps the pinned download.
    fn birefnet_filename(&self) -> &'static str {
        #[cfg(target_env = "ohos")]
        if has_bundled_model(BIREFNET_LEAN_FILENAME) {
            return BIREFNET_LEAN_FILENAME;
        }
        if self.gpu_inference() {
            BIREFNET_FP16_FILENAME
        } else {
            BIREFNET_FP32_FILENAME
        }
    }

    pub fn birefnet(&self) -> Result<Shared<ModelSession>> {
        let filename = self.birefnet_filename();
        load_once(&self.birefnet, || {
            #[cfg(target_env = "ohos")]
            // the chain directory decides: `phase_*.omc` on X90, `phase_*.om`
            // on XE90 (the same graphs; both devices run the sampling on the host)
            if self.npu_backend {
                if let Some(session) = self.birefnet_cann_session(filename) {
                    return Ok(session);
                }
            }
            // OHOS: BiRefNet is compute-bound and ORT defaults to 4 threads.
            // Measured on the production fp32 model: X90 is fastest at 14 threads
            // (6.29 s vs 11.70 s at 4), XE90 at 8 (8.67 s vs 9.75 s).
            // available_parallelism is 20 on X90 and 9 on XE90 in these builds.
            #[cfg(target_env = "ohos")]
            let _ort_threads = {
                let cores = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                let threads = if cores >= 12 { 14 } else { 8 };
                log::info!(
                    "[ai-fg] ORT intra-op threads = {threads} (available_parallelism = {cores})"
                );
                OrtThreadScope::enter(threads)
            };
            self.build_model_session(filename, half_precision_gpu())
        })
    }

    /// OHOS: load the BiRefNet chain only when its side-loaded plan and model
    /// files exist. Any failure falls back to the existing ORT session.
    #[cfg(target_env = "ohos")]
    fn birefnet_cann_session(&self, fallback_filename: &'static str) -> Option<ModelSession> {
        match crate::ai::birefnet_chain::BirefnetChain::from_dir(&self.models_dir) {
            Ok(chain) => {
                log::info!(
                    "NPU mode: using CANN BiRefNet chain (6 NPU phases + 20 host DeformableSample steps)."
                );
                Some(ModelSession::birefnet_chain(
                    chain,
                    self.ort_fallback(fallback_filename),
                ))
            }
            Err(e) => {
                log::info!("NPU mode: BiRefNet chain unavailable ({e}); using ORT.");
                None
            }
        }
    }

    pub fn esam3_image_encoder(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.esam3_image_encoder, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.esam3_cann_session() {
                return Ok(session);
            }
            self.build_model_session(ESAM3_IMAGE_ENCODER_FILENAME, gpu_allowed_on_platform())
        })
    }

    pub fn esam3_decoder(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.esam3_decoder, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.esam3_decoder_cann_session() {
                return Ok(session);
            }
            self.build_model_session(ESAM3_DECODER_FILENAME, true)
        })
    }

    /// OHOS: the two-stage NPU decoder — geometry on the CPU (ORT), the
    /// transformer on the NPU as `.omc` (X90) or `.om` (XE90 firmware form 10
    /// rejects `.omc`). X90: 1.80 s + 27 ms vs 2.41 s CPU; XE90: 3.49 s vs
    /// 4.2 s CPU (docs/npu/ESAM3_DECODER_CANN92.md Round 67).
    #[cfg(target_env = "ohos")]
    fn esam3_decoder_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        // X90 prefers the `.omc` and falls back to the `.om`; XE90 firmware
        // (form 10) can only load the `.om`.
        let candidates: Vec<&str> = if self.omc_supported() {
            vec![ESAM3_DECODER_TF_OMC_FILENAME, ESAM3_DECODER_TF_OM_FILENAME]
        } else {
            vec![ESAM3_DECODER_TF_OM_FILENAME]
        };
        // XE90: the staged decoder first when all of its files are present.
        if !self.omc_supported()
            && let Some(session) = self.esam3_decoder_staged_cann_session()
        {
            return Some(session);
        }
        let Some(geo_path) = self.cann_model_path(ESAM3_DECODER_GEO_FILENAME) else {
            log::warn!(
                "NPU mode: no {} in the models dir or the HAP bundle, using the ORT ESAM3 decoder.",
                ESAM3_DECODER_GEO_FILENAME
            );
            return None;
        };
        let geometry = match prepared_session(&geo_path, false) {
            Ok(geometry) => geometry,
            Err(e) => {
                log::warn!(
                    "NPU mode: {} init failed ({e}), using the ORT ESAM3 decoder.",
                    ESAM3_DECODER_GEO_FILENAME
                );
                return None;
            }
        };
        for transformer in candidates {
            let Some(om_path) = self.cann_model_path(transformer) else {
                log::warn!(
                    "NPU mode: no {transformer} in the models dir or the HAP bundle, trying the next decoder backend."
                );
                continue;
            };
            match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                Ok(model) if esam3_decoder_tf_om_contract_matches(&model) => {
                    log::info!("NPU mode: using the two-stage CANN ESAM3 decoder ({transformer}).");
                    return Some(ModelSession::esam3_decoder_cann(
                        model,
                        geometry,
                        self.ort_fallback(ESAM3_DECODER_FILENAME),
                    ));
                }
                Ok(_) => log::warn!(
                    "NPU mode: {transformer} IO contract mismatch, trying the next decoder backend."
                ),
                Err(e) => log::warn!(
                    "NPU mode: {transformer} init failed ({e}), trying the next decoder backend."
                ),
            }
        }
        log::warn!("NPU mode: no usable CANN ESAM3 decoder, using the ORT decoder.");
        None
    }

    /// OHOS: the staged XE90 ESAM3 decoder (`Esam3DecoderStaged`), when the six
    /// stage `.om` files, the five glue ONNX files and the geometry ONNX are
    /// all present and their IO contracts line up. Returns `None` to fall
    /// back to the single-graph decoder.
    #[cfg(target_env = "ohos")]
    fn esam3_decoder_staged_cann_session(&self) -> Option<ModelSession> {
        let mut stages = Vec::with_capacity(ESAM3_DECODER_STAGES);
        for k in 0..ESAM3_DECODER_STAGES {
            let name = format!("{ESAM3_DECODER_STAGE_PREFIX}{k}.om");
            let Some(path) = self.cann_model_path(&name) else {
                log::info!("NPU mode: no {name}, using the single-graph ESAM3 decoder.");
                return None;
            };
            match crate::ohos_integration::om::OmModel::new(&path, OM_PERF_MODE_CNN) {
                Ok(model) => stages.push(model),
                Err(e) => {
                    log::warn!(
                        "NPU mode: {name} init failed ({e}), using the single-graph ESAM3 decoder."
                    );
                    return None;
                }
            }
        }
        let mut glue = Vec::with_capacity(ESAM3_DECODER_GLUES);
        for k in 1..=ESAM3_DECODER_GLUES {
            let name = format!("{ESAM3_DECODER_GLUE_PREFIX}{k}.onnx");
            let Some(path) = self.cann_model_path(&name) else {
                log::info!("NPU mode: no {name}, using the single-graph ESAM3 decoder.");
                return None;
            };
            match prepared_session(&path, false) {
                Ok(session) => glue.push(session),
                Err(e) => {
                    log::warn!(
                        "NPU mode: {name} init failed ({e}), using the single-graph ESAM3 decoder."
                    );
                    return None;
                }
            }
        }
        let Some(geo_path) = self.cann_model_path(ESAM3_DECODER_GEO_FILENAME) else {
            return None;
        };
        let mut geometry = prepared_session(&geo_path, false).ok()?;
        if let Err(e) = esam3_decoder_staged_contract_matches(&stages, &mut glue, &mut geometry) {
            log::warn!(
                "NPU mode: staged ESAM3 decoder IO contract mismatch ({e}), using the single-graph decoder."
            );
            return None;
        }
        log::info!(
            "NPU mode: using the staged CANN ESAM3 decoder ({} NPU stages, {} host glue graphs).",
            stages.len(),
            glue.len()
        );
        Some(ModelSession::esam3_decoder_staged_cann(
            stages,
            glue,
            geometry,
            self.ort_fallback(ESAM3_DECODER_FILENAME),
        ))
    }

    pub fn depth_anything(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.depth_anything, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.depth_cann_session() {
                return Ok(session);
            }
            self.build_model_session(DEPTH_FILENAME, true)
        })
    }

    fn depth_anything_stream(&self) -> Result<ModelSession> {
        #[cfg(target_env = "ohos")]
        if let Some(session) = self.depth_cann_session() {
            return Ok(session);
        }
        build_session(
            &ModelSource::resolve(DEPTH_FILENAME, &self.models_dir),
            SessionKind::Persistent,
            self.use_gpu,
            None,
        )
    }

    /// OHOS: try the CANN `.om` DepthAnything V2 graph when the NPU backend
    /// setting is on and the side-loaded/bundled `.om` passes the IO contract
    /// (docs/npu/DEPTH_ANYTHING_CANN92.md). Returns `None` to fall back to ORT.
    #[cfg(target_env = "ohos")]
    fn depth_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        let Some(om_path) = self.cann_model_path(DEPTH_OM_FILENAME) else {
            log::warn!(
                "NPU mode: no {} in the models dir or the HAP bundle, using the ORT depth model.",
                DEPTH_OM_FILENAME
            );
            return None;
        };
        match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
            Ok(model) if depth_om_contract_matches(&model) => {
                log::info!("NPU mode: using CANN .om DepthAnything V2 model.");
                Some(ModelSession::cann(model, self.ort_fallback(DEPTH_FILENAME)))
            }
            Ok(_) => {
                log::warn!(
                    "NPU mode: {} IO contract mismatch, using the ORT depth model.",
                    DEPTH_OM_FILENAME
                );
                None
            }
            Err(e) => {
                log::warn!(
                    "NPU mode: {} init failed ({e}), using the ORT depth model.",
                    DEPTH_OM_FILENAME
                );
                None
            }
        }
    }

    /// OHOS: try the CANN `.om` ESAM3 image encoder when the NPU backend
    /// setting is on. The `.om` emits only fpn_0/1/2 — OMG folds the
    /// input-independent pos_0/1/2 away — so the constant `pos_2` asset is
    /// loaded alongside it (docs/npu/ESAM3_IMAGE_TEXT_CANN92.md §1.5).
    #[cfg(target_env = "ohos")]
    fn esam3_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        let Some(om_path) = self.cann_model_path(ESAM3_IMAGE_OM_FILENAME) else {
            log::warn!(
                "NPU mode: no {} in the models dir or the HAP bundle, using the ORT ESAM3 encoder.",
                ESAM3_IMAGE_OM_FILENAME
            );
            return None;
        };
        let pos2 = self.esam3_pos2()?;
        match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
            Ok(model) if esam3_om_contract_matches(&model) => {
                log::info!("NPU mode: using CANN .om ESAM3 image encoder.");
                Some(ModelSession::esam3_cann(
                    model,
                    pos2,
                    self.ort_fallback(ESAM3_IMAGE_ENCODER_FILENAME),
                ))
            }
            Ok(_) => {
                log::warn!(
                    "NPU mode: {} IO contract mismatch, using the ORT ESAM3 encoder.",
                    ESAM3_IMAGE_OM_FILENAME
                );
                None
            }
            Err(e) => {
                log::warn!(
                    "NPU mode: {} init failed ({e}), using the ORT ESAM3 encoder.",
                    ESAM3_IMAGE_OM_FILENAME
                );
                None
            }
        }
    }

    /// OHOS: the constant ESAM3 `pos_2` tensor ([1,256,72,72] f32) that the
    /// `.om` drops. Read from the models dir or the HAP rawfile bundle.
    #[cfg(target_env = "ohos")]
    fn esam3_pos2(&self) -> Option<ndarray::ArrayD<f32>> {
        let bytes = fs::read(self.models_dir.join(ESAM3_POS2_FILENAME))
            .ok()
            .or_else(|| read_bundled_model(ESAM3_POS2_FILENAME))?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        match ndarray::Array::from_shape_vec(IxDyn(&[1, 256, 72, 72]), values) {
            Ok(pos2) => Some(pos2),
            Err(e) => {
                log::warn!(
                    "NPU mode: {} has a bad shape ({e}), using the ORT ESAM3 encoder.",
                    ESAM3_POS2_FILENAME
                );
                None
            }
        }
    }

    /// OHOS: try the CANN `.om` ESAM3 text encoder (int32 tokens in; three
    /// outputs language_features/padding/embeds). Falls back to ORT.
    #[cfg(target_env = "ohos")]
    fn esam3_text_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        let Some(om_path) = self.cann_model_path(ESAM3_TEXT_OM_FILENAME) else {
            log::warn!(
                "NPU mode: no {} in the models dir or the HAP bundle, using the ORT ESAM3 text encoder.",
                ESAM3_TEXT_OM_FILENAME
            );
            return None;
        };
        match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
            Ok(model) if esam3_text_om_contract_matches(&model) => {
                log::info!("NPU mode: using CANN .om ESAM3 text encoder.");
                Some(ModelSession::cann(
                    model,
                    self.ort_fallback(ESAM3_TEXT_ENCODER_FILENAME),
                ))
            }
            Ok(_) => {
                log::warn!(
                    "NPU mode: {} IO contract mismatch, using the ORT ESAM3 text encoder.",
                    ESAM3_TEXT_OM_FILENAME
                );
                None
            }
            Err(e) => {
                log::warn!(
                    "NPU mode: {} init failed ({e}), using the ORT ESAM3 text encoder.",
                    ESAM3_TEXT_OM_FILENAME
                );
                None
            }
        }
    }

    /// OHOS: try the CANN selfie-multiclass graphs. Order matters: on X90 the
    /// `.omc` build is 15.8ms while the `.om` build is 90.7ms (≈ CPU 88.6ms);
    /// on XE90 the form-16 `.omc` is rejected (restore fails) and the `.om`
    /// build runs at 13.9ms. So try `.omc` first, then `.om`, then ORT.
    #[cfg(target_env = "ohos")]
    fn selfie_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        // X90: the `.om` build is no faster than the CPU (84.9 ms vs 88.6 ms),
        // so it is only a candidate where `.omc` cannot run (XE90: 13.9 ms).
        let candidates: Vec<&'static str> = if self.omc_supported() {
            vec![SELFIE_OMC_FILENAME]
        } else {
            vec![SELFIE_OM_FILENAME]
        };
        for filename in candidates {
            let Some(om_path) = self.cann_model_path(filename) else {
                log::warn!(
                    "NPU mode: no {} in the models dir or the HAP bundle, trying the next selfie backend.",
                    filename
                );
                continue;
            };
            match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                Ok(model) if selfie_om_contract_matches(&model) => {
                    log::info!("NPU mode: using CANN selfie-multiclass model {filename}.");
                    return Some(ModelSession::cann(
                        model,
                        self.ort_fallback(FACE_SEGMENTER_FILENAME),
                    ));
                }
                Ok(_) => log::warn!(
                    "NPU mode: {} IO contract mismatch, trying the next selfie backend.",
                    filename
                ),
                Err(e) => log::warn!(
                    "NPU mode: {} init failed ({e}), trying the next selfie backend.",
                    filename
                ),
            }
        }
        None
    }

    /// OHOS: try the CANN face-landmarks graphs — `.omc` first (X90: 4.5ms vs
    /// 5.7ms `.om`, 8.14ms CPU), then `.om` (XE90: 5.2ms; `.omc` is rejected
    /// there as form-16), then ORT.
    #[cfg(target_env = "ohos")]
    fn face_landmarks_cann_session(&self) -> Option<ModelSession> {
        if !self.npu_backend {
            return None;
        }
        for filename in self.om_candidates(FACE_LANDMARKS_OMC_FILENAME, FACE_LANDMARKS_OM_FILENAME)
        {
            let Some(om_path) = self.cann_model_path(filename) else {
                log::warn!(
                    "NPU mode: no {} in the models dir or the HAP bundle, trying the next face-landmarks backend.",
                    filename
                );
                continue;
            };
            match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                Ok(model) if face_landmarks_om_contract_matches(&model) => {
                    log::info!("NPU mode: using CANN face-landmarks model {filename}.");
                    return Some(ModelSession::cann(
                        model,
                        self.ort_fallback(FACE_LANDMARKS_FILENAME),
                    ));
                }
                Ok(_) => log::warn!(
                    "NPU mode: {} IO contract mismatch, trying the next face-landmarks backend.",
                    filename
                ),
                Err(e) => log::warn!(
                    "NPU mode: {} init failed ({e}), trying the next face-landmarks backend.",
                    filename
                ),
            }
        }
        None
    }

    pub fn face_landmarks(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.face_landmarks, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.face_landmarks_cann_session() {
                return Ok(session);
            }
            self.build_model_session(FACE_LANDMARKS_FILENAME, false)
        })
    }

    pub fn face_segmenter(&self) -> Result<Shared<ModelSession>> {
        load_once(&self.face_segmenter, || {
            #[cfg(target_env = "ohos")]
            if let Some(session) = self.selfie_cann_session() {
                return Ok(session);
            }
            self.build_model_session(FACE_SEGMENTER_FILENAME, false)
        })
    }

    pub fn esam3_sky_prompt(&self) -> Result<Arc<Esam3Prompt>> {
        self.stored_prompt(&self.esam3_sky_prompt, ESAM3_SKY_PROMPT_FILENAME)
    }

    pub fn esam3_face_prompt(&self) -> Result<Arc<Esam3Prompt>> {
        self.stored_prompt(&self.esam3_face_prompt, ESAM3_FACE_PROMPT_FILENAME)
    }

    fn stored_prompt(
        &self,
        slot: &Mutex<Option<Arc<Esam3Prompt>>>,
        filename: &str,
    ) -> Result<Arc<Esam3Prompt>> {
        let mut slot = slot.lock().unwrap();
        if let Some(prompt) = slot.as_ref() {
            return Ok(Arc::clone(prompt));
        }
        let bytes = fs::read(self.models_dir.join(filename))
            .ok()
            .or_else(|| read_bundled_model(filename))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "prompt file {} not found in models dir or HAP bundle",
                    filename
                )
            })?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        let feature_len = ESAM3_PROMPT_TOKENS * ESAM3_EMBED_DIM;
        if values.len() != feature_len + ESAM3_PROMPT_TOKENS {
            return Err(anyhow::anyhow!("Invalid prompt embedding {}", filename));
        }
        let prompt = Arc::new(Esam3Prompt {
            features: Array::from_shape_vec(
                IxDyn(&[ESAM3_PROMPT_TOKENS, 1, ESAM3_EMBED_DIM]),
                values[..feature_len].to_vec(),
            )?,
            padding: Array::from_shape_vec(
                IxDyn(&[1, ESAM3_PROMPT_TOKENS]),
                values[feature_len..].to_vec(),
            )?,
        });
        *slot = Some(Arc::clone(&prompt));
        Ok(prompt)
    }

    pub fn esam3_text_prompt(&self, text: &str) -> Result<Esam3Prompt> {
        let tokenizer = {
            let mut slot = self.clip_tokenizer.lock().unwrap();
            match slot.as_ref() {
                Some(tokenizer) => Arc::clone(tokenizer),
                None => {
                    let tokenizer = Arc::new(
                        Tokenizer::from_file(self.models_dir.join(CLIP_TOKENIZER_FILENAME))
                            .map_err(|e| anyhow::anyhow!(e.to_string()))?,
                    );
                    *slot = Some(Arc::clone(&tokenizer));
                    tokenizer
                }
            }
        };
        let encoding = tokenizer
            .encode(text.trim(), true)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let ids = encoding.get_ids();
        let mut tokens = Array::<i64, _>::zeros((1, ESAM3_PROMPT_TOKENS));
        let kept = ids.len().min(ESAM3_PROMPT_TOKENS);
        for (i, &id) in ids[..kept].iter().enumerate() {
            tokens[[0, i]] = id as i64;
        }
        if let Some(&end) = ids.last()
            && ids.len() > ESAM3_PROMPT_TOKENS
        {
            tokens[[0, ESAM3_PROMPT_TOKENS - 1]] = end as i64;
        }

        let session = self.esam3_text_encoder()?;
        let mut session = session.lock().unwrap();
        #[cfg(target_env = "ohos")]
        if let Some(prompt) = session.cann_run("ESAM3 text encoder", |cann| {
            let CannModel::Plain(model) = cann else {
                anyhow::bail!("unexpected CANN graph for the ESAM3 text encoder")
            };
            let tokens_i32: Vec<i32> = tokens.iter().map(|&v| v as i32).collect();
            model.write_input_i32(0, &tokens_i32)?;
            model.run()?;
            let features = ndarray::Array::from_shape_vec(
                IxDyn(&[ESAM3_PROMPT_TOKENS, 1, ESAM3_EMBED_DIM]),
                model.read_output_f32(0)?,
            )
            .map_err(|e| anyhow::anyhow!("ESAM3 text features reshape failed: {e}"))?;
            let padding = ndarray::Array::from_shape_vec(
                IxDyn(&[1, ESAM3_PROMPT_TOKENS]),
                model.read_output_f32(1)?,
            )
            .map_err(|e| anyhow::anyhow!("ESAM3 text padding reshape failed: {e}"))?;
            anyhow::ensure!(
                features.iter().all(|v| v.is_finite()) && padding.iter().all(|v| v.is_finite()),
                "ESAM3 text NPU output contains NaN/Inf"
            );
            Ok(Esam3Prompt { features, padding })
        })? {
            return Ok(prompt);
        }
        let t_tokens = Tensor::from_array(tokens)?;
        session.run(|session| {
            let outputs = session.run(ort::inputs!["tokens" => &t_tokens])?;
            Ok(Esam3Prompt {
                features: outputs["language_features"]
                    .try_extract_array::<f32>()?
                    .to_owned(),
                padding: outputs["language_padding"]
                    .try_extract_array::<f32>()?
                    .to_owned(),
            })
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionKind {
    OneShot,
    Persistent,
}

struct CpuFallback {
    source: ModelSource,
    kind: SessionKind,
    patch: Option<ModelPatch>,
    fixed_dims: Vec<(&'static str, i64)>,
}

/// OHOS: the ESAM3 image-encoder CANN `.om` graph plus the constant `pos_2`
/// tensor that the `.om` drops — `pos_2` is input-independent and OMG folds
/// it away (docs/npu/ESAM3_IMAGE_TEXT_CANN92.md §1.5), so the decoder still
/// needs the precomputed constant.
#[cfg(target_env = "ohos")]
pub struct Esam3Om {
    pub model: crate::ohos_integration::om::OmModel,
    pub pos2: ndarray::ArrayD<f32>,
}

/// OHOS: the CANN `.om` graph a `ModelSession` carries when the NPU backend is
/// on. `Plain` is a bare `OmModel` (LaMa, DepthAnything V2, ESAM3 text
/// encoder, selfie, ...); `Esam3Encoder` also carries the constant `pos_2`
/// tensor that the `.om` drops.
#[cfg(target_env = "ohos")]
pub enum CannModel {
    Plain(crate::ohos_integration::om::OmModel),
    Esam3Encoder(Esam3Om),
    /// ESAM3 decoder: the geometry part on the CPU (ORT) feeding the
    /// transformer on the NPU (docs/npu/ESAM3_DECODER_CANN92.md Round 67).
    Esam3Decoder(Box<Esam3DecoderOm>),
    /// XE90 ESAM3 decoder as six NPU stages with the box relative-position
    /// encoding (and everything else derived from the predicted boxes) on the
    /// host between them (docs/npu/ESAM3_DECODER_CANN92.md, 2026-12-29).
    Esam3DecoderStaged(Box<Esam3DecoderStaged>),
    /// XE90 SAM ViT-b encoder — 29-segment `.om` chain.
    SamChain(crate::ai::sam_chain::SamChain),
    /// X90 OSOR-SDXL UNet — 7-segment `.omc` chain (docs/npu/OSOR_UNET_NPU.md).
    UnetChain(crate::ai::unet_chain::UnetChain),
    /// X90 BiRefNet foreground mask — 6 phase + 20 kernel steps from chain_plan.txt.
    BirefnetChain(crate::ai::birefnet_chain::BirefnetChain),
}

/// OHOS: the two halves of the NPU ESAM3 decoder.
#[cfg(target_env = "ohos")]
pub struct Esam3DecoderOm {
    /// `.omc` (X90) / `.om` (XE90) transformer: 8 inputs, 4 outputs.
    pub model: crate::ohos_integration::om::OmModel,
    /// ORT session of the geometry part (5 inputs, 4 boundary tensors).
    pub geometry: ModelSession,
}

/// OHOS: the staged XE90 ESAM3 decoder. Inside the single `.om` the chain
/// that turns each decoder layer's predicted boxes into the next layer's
/// attention bias and positional embeddings costs about 0.14 s per layer,
/// and no rewrite inside that model removes it (the model is also at the
/// device's partition limit).  `9_split_stages.py` therefore cuts the
/// transformer into stages that end with a layer's bbox head; the tensors
/// derived from those boxes are computed by `glue` on the CPU and fed to the
/// next stage.  Stages and glue pass tensors by ONNX name.
#[cfg(target_env = "ohos")]
pub struct Esam3DecoderStaged {
    /// NPU stages 0..5, executed in order.
    pub stages: Vec<crate::ohos_integration::om::OmModel>,
    /// Host (ORT) glue 1..5: input = boxes of stage k-1, outputs consumed by
    /// stage k.
    pub glue: Vec<ModelSession>,
    /// The geometry part (CPU), as in the single-graph decoder.
    pub geometry: ModelSession,
}

/// File names of the staged XE90 ESAM3 decoder (`build_stages.sh`).
#[cfg(target_env = "ohos")]
const ESAM3_DECODER_STAGES: usize = 6;
#[cfg(target_env = "ohos")]
const ESAM3_DECODER_GLUES: usize = 5;
#[cfg(target_env = "ohos")]
const ESAM3_DECODER_STAGE_PREFIX: &str = "efficientsam3_ev_m_decoder_stage";
#[cfg(target_env = "ohos")]
const ESAM3_DECODER_GLUE_PREFIX: &str = "efficientsam3_ev_m_decoder_glue";

/// OHOS: how a CANN session rebuilds itself as an ORT session when the NPU
/// graph fails at run time (`ModelSession::cann_run`).
#[cfg(target_env = "ohos")]
struct OrtFallback {
    models_dir: PathBuf,
    filename: &'static str,
}

pub struct ModelSession {
    session: Option<Session>,
    cpu_fallback: Option<CpuFallback>,
    generation: u64,
    /// OHOS: CANN `.om` graph (when the NPU backend is on).
    #[cfg(target_env = "ohos")]
    cann: Option<CannModel>,
    /// OHOS: the ORT model this session switches to after a run-time NPU
    /// failure.
    #[cfg(target_env = "ohos")]
    ort_fallback: Option<OrtFallback>,
}

pub const INVALID_OUTPUT: &str = "The AI model returned invalid values";

pub const CANCELLED: &str = "Task cancelled";

fn gpu_failed(model_path: &Path) -> bool {
    GPU_FAILED.lock().unwrap().iter().any(|p| p == model_path)
}

impl ModelSession {
    pub fn run<T>(&mut self, infer: impl Fn(&mut Session) -> Result<T>) -> Result<T> {
        #[cfg(target_env = "ohos")]
        if self.cann.is_some() {
            return Err(anyhow::anyhow!(
                "CANN .om model cannot run through the ONNX Runtime session path"
            ));
        }
        if let Some(fallback) = &self.cpu_fallback {
            let model_path = fallback.source.gpu_key();
            if !gpu_failed(&model_path) {
                match infer(self.session.as_mut().expect("ORT session")) {
                    Ok(output) => return Ok(output),
                    Err(e) if e.to_string() == CANCELLED => return Err(e),
                    Err(e) => {
                        log::warn!(
                            "GPU inference failed, using the CPU for {} from now on: {}",
                            model_path.display(),
                            e
                        );
                        GPU_FAILED.lock().unwrap().push(model_path);
                    }
                }
            }
            self.session = Some(create_session(
                &fallback.source,
                fallback.kind,
                false,
                fallback.patch,
                &fallback.fixed_dims,
            )?);
            self.cpu_fallback = None;
        }
        infer(self.session.as_mut().expect("ORT session"))
    }

    #[cfg(target_env = "ohos")]
    pub fn has_cann_om(&self) -> bool {
        self.cann.is_some()
    }

    /// OHOS: load a cached CANN chain now (no inference). Returns whether this
    /// session actually has a cacheable chain and loaded it.
    #[cfg(target_env = "ohos")]
    pub fn warm_cann(&self) -> Result<bool> {
        match &self.cann {
            Some(CannModel::UnetChain(chain)) => chain.warm(),
            Some(CannModel::SamChain(chain)) => chain.warm(),
            _ => Ok(false),
        }
    }

    #[cfg(target_env = "ohos")]
    /// OHOS: run `attempt` on this session's CANN graph. `Ok(None)` means
    /// "no CANN graph here, or it just failed at run time" — in both cases the
    /// caller takes its ORT path. After a run-time failure the session has
    /// been switched to ORT, so that same call then runs on the CPU.
    pub fn cann_run<T>(
        &mut self,
        what: &str,
        attempt: impl FnOnce(&mut CannModel) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(cann) = self.cann.as_mut() else {
            return Ok(None);
        };
        match attempt(cann) {
            Ok(value) => Ok(Some(value)),
            Err(e) => {
                log::warn!(
                    "NPU mode: {what} failed at run time ({e}); switching this session to ORT."
                );
                self.demote_cann_to_ort().map_err(|build| {
                    anyhow::anyhow!(
                        "{what}: the NPU run failed ({e}) and the ORT fallback could not be built ({build})"
                    )
                })?;
                Ok(None)
            }
        }
    }

    /// OHOS: replace the CANN graph with a CPU ORT session for the same model.
    #[cfg(target_env = "ohos")]
    fn demote_cann_to_ort(&mut self) -> Result<()> {
        let fallback = self
            .ort_fallback
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no ORT fallback is recorded for this CANN session"))?;
        let source = ModelSource::resolve(fallback.filename, &fallback.models_dir);
        let ort = match &source {
            ModelSource::File(path) => prepared_session(path, false),
            ModelSource::Bundled { .. } => {
                build_session(&source, SessionKind::OneShot, false, None)
            }
        }?;
        // Build the replacement first; only then free the NPU graph.
        self.cann = None;
        self.session = ort.session;
        Ok(())
    }

    #[cfg(target_env = "ohos")]
    fn sam_chain(chain: crate::ai::sam_chain::SamChain, fallback: OrtFallback) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::SamChain(chain)),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn cann(model: crate::ohos_integration::om::OmModel, fallback: OrtFallback) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::Plain(model)),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn esam3_cann(
        model: crate::ohos_integration::om::OmModel,
        pos2: ndarray::ArrayD<f32>,
        fallback: OrtFallback,
    ) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::Esam3Encoder(Esam3Om { model, pos2 })),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn esam3_decoder_cann(
        model: crate::ohos_integration::om::OmModel,
        geometry: ModelSession,
        fallback: OrtFallback,
    ) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::Esam3Decoder(Box::new(Esam3DecoderOm {
                model,
                geometry,
            }))),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn unet_chain(chain: crate::ai::unet_chain::UnetChain, fallback: OrtFallback) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::UnetChain(chain)),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn esam3_decoder_staged_cann(
        stages: Vec<crate::ohos_integration::om::OmModel>,
        glue: Vec<ModelSession>,
        geometry: ModelSession,
        fallback: OrtFallback,
    ) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::Esam3DecoderStaged(Box::new(
                Esam3DecoderStaged {
                    stages,
                    glue,
                    geometry,
                },
            ))),
            ort_fallback: Some(fallback),
        }
    }

    #[cfg(target_env = "ohos")]
    fn birefnet_chain(
        chain: crate::ai::birefnet_chain::BirefnetChain,
        fallback: OrtFallback,
    ) -> ModelSession {
        ModelSession {
            session: None,
            cpu_fallback: None,
            generation: SESSION_GENERATION.load(Ordering::Relaxed),
            cann: Some(CannModel::BirefnetChain(chain)),
            ort_fallback: Some(fallback),
        }
    }
}
static ENVIRONMENT: OnceCell<Environment> = OnceCell::new();

fn environment() -> ort::Result<&'static Environment> {
    ENVIRONMENT.get_or_try_init(|| {
        let environment = ort::init().with_name("AI").with_telemetry(false).build()?;
        crate::register_exit_handler();
        Ok(environment)
    })
}

pub fn load_session(path: &Path) -> ort::Result<Session> {
    session_builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .commit_from_file(path)
}

pub fn session_builder() -> ort::Result<SessionBuilder> {
    let builder =
        Session::builder(environment()?)?.with_auto_device(AutoDevicePolicy::PreferCPU)?;
    #[cfg(target_env = "ohos")]
    {
        let threads = ORT_INTRA_THREADS.with(|c| c.get());
        if threads > 0 {
            return Ok(builder.with_intra_threads(threads)?);
        }
    }
    Ok(match performance_cores() {
        Some(cores) => builder.with_intra_threads(cores)?,
        None => builder,
    })
}

/// OHOS: ORT's default on the XE90 is 4 intra-op threads while the device has
/// 14 cores; the object-removal ORT sessions (encoder/decoder are still CPU
/// there) were measured at 4thr 20.6 s + 45.4 s vs 14thr 14.9 s + 31.4 s
/// (ort_bench). `RemovalModels::open` raises the count for the sessions built
/// in its scope via this thread-local; everywhere else stays on the default.
#[cfg(target_env = "ohos")]
thread_local! {
    static ORT_INTRA_THREADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// OHOS: RAII scope that makes `session_builder()` build ORT sessions with
/// `threads` intra-op threads (0 = default) on this thread.
#[cfg(target_env = "ohos")]
struct OrtThreadScope;

#[cfg(target_env = "ohos")]
impl OrtThreadScope {
    fn enter(threads: usize) -> Self {
        ORT_INTRA_THREADS.with(|c| c.set(threads));
        OrtThreadScope
    }
}

#[cfg(target_env = "ohos")]
impl Drop for OrtThreadScope {
    fn drop(&mut self) {
        ORT_INTRA_THREADS.with(|c| c.set(0));
    }
}

/// OHOS: intra-op threads for the object-removal ORT sessions — the device's
/// usable cores (capped at 16).
#[cfg(target_env = "ohos")]
fn object_removal_ort_threads() -> usize {
    // available_parallelism honours the app's cgroup CPU quota (9 here, while
    // the affinity mask is all 14 cores).  ort_bench on the same device showed
    // 14 threads still faster than 8 for these two models (encoder 17.2->14.9 s,
    // decoder 37.3->31.4 s), so oversubscribe a little: 2x the quota, capped 16.
    let base = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    (base * 2).clamp(8, 16)
}

#[cfg(target_os = "macos")]
fn performance_cores() -> Option<usize> {
    static CORES: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        let mut cores: libc::c_int = 0;
        let mut size = size_of::<libc::c_int>();
        let found = unsafe {
            libc::sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&mut cores as *mut libc::c_int).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        (found && cores > 0).then_some(cores as usize)
    })
}

#[cfg(not(target_os = "macos"))]
fn performance_cores() -> Option<usize> {
    None
}

#[cfg(target_os = "windows")]
fn high_performance_dml_device_id() -> Option<i32> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IDXGIAdapter1, IDXGIFactory6,
    };

    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let preferred: IDXGIAdapter1 = factory
            .EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            .ok()?;
        let luid = preferred.GetDesc1().ok()?.AdapterLuid;
        (0..)
            .map_while(|i| factory.EnumAdapters1(i).ok())
            .position(|adapter| {
                adapter
                    .GetDesc1()
                    .is_ok_and(|desc| desc.AdapterLuid == luid)
            })
            .map(|index| index as i32)
    }
}

#[cfg(target_os = "windows")]
fn add_gpu_provider(builder: SessionBuilder, _model_path: &Path) -> ort::Result<SessionBuilder> {
    let directml = ort::ep::DirectML::default()
        .with_device_id(high_performance_dml_device_id().unwrap_or(0))
        .build()
        .error_on_failure();
    Ok(builder.with_execution_providers([directml])?)
}

#[cfg(target_os = "macos")]
fn add_gpu_provider(builder: SessionBuilder, model_path: &Path) -> ort::Result<SessionBuilder> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat};

    let coreml = ort::ep::CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::CPUAndGPU);
    let coreml = match coreml_cache_dir(model_path) {
        Some(dir) => coreml.with_model_cache_dir(dir.to_string_lossy()),
        None => coreml,
    };
    Ok(builder.with_execution_providers([coreml.build().error_on_failure()])?)
}

#[cfg(target_os = "macos")]
fn coreml_cache_dir(model_path: &Path) -> Option<PathBuf> {
    let (size, modified) = file_stamp(model_path)?;
    let stem = format!("{}-", model_path.file_stem()?.to_string_lossy());
    let root = model_path.parent()?.join(COREML_CACHE_DIR);
    let dir = root.join(format!("{}{}-{}", stem, size, modified));
    let versioned = |name: &str| {
        name.strip_prefix(&stem)
            .and_then(|rest| rest.split_once('-'))
            .is_some_and(|(size, modified)| {
                size.parse::<u64>().is_ok() && modified.parse::<u128>().is_ok()
            })
    };
    for entry in fs::read_dir(&root).into_iter().flatten().flatten() {
        if versioned(&entry.file_name().to_string_lossy()) && entry.path() != dir {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

#[cfg(target_os = "macos")]
fn gpu_compiled(model_path: &Path) -> bool {
    coreml_cache_dir(model_path).is_some_and(|dir| dir.join(COREML_READY).exists())
}

#[cfg(not(target_os = "macos"))]
fn gpu_compiled(_model_path: &Path) -> bool {
    true
}

fn compile_in_background(model_path: PathBuf) {
    if gpu_failed(&model_path) || !gpu_provider_available() {
        return;
    }
    std::thread::spawn(move || {
        let source = ModelSource::File(model_path);
        if let Err(e) = create_session(&source, SessionKind::OneShot, true, None, &[]) {
            log::warn!(
                "GPU acceleration unavailable for {}: {}",
                source.gpu_key().display(),
                e
            );
        }
    });
}

fn cpu_session(model_path: &Path) -> Result<Session> {
    Ok(create_session(
        &ModelSource::File(model_path.to_path_buf()),
        SessionKind::OneShot,
        false,
        None,
        &[],
    )?)
}

pub fn prepared_session(model_path: &Path, use_gpu: bool) -> Result<ModelSession> {
    let compiled = use_gpu && gpu_compiled(model_path);
    if use_gpu && !compiled {
        compile_in_background(model_path.to_path_buf());
    }
    build_session(
        &ModelSource::File(model_path.to_path_buf()),
        SessionKind::OneShot,
        compiled,
        None,
    )
}

#[cfg(target_os = "linux")]
const WEBGPU_EP: &str = "WebGpuExecutionProvider";

#[cfg(target_os = "linux")]
const WEBGPU_PLUGIN_LIBRARY: &str = "libonnxruntime_providers_webgpu.so";

#[cfg(target_os = "linux")]
fn webgpu_devices(environment: &Environment) -> impl Iterator<Item = ort::device::Device<'_>> {
    environment
        .devices()
        .filter(|device| device.ep().is_ok_and(|ep| ep == WEBGPU_EP))
}

#[cfg(target_os = "linux")]
fn register_webgpu_plugin(environment: &Environment) -> bool {
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .map(|runtime| Path::new(&runtime).with_file_name(WEBGPU_PLUGIN_LIBRARY))
        .unwrap_or_else(|| PathBuf::from(WEBGPU_PLUGIN_LIBRARY));
    let reason = if !path.exists() {
        format!("{} is missing", path.display())
    } else if let Err(e) = environment.register_ep_library(WEBGPU_EP, &path) {
        e.to_string()
    } else if webgpu_devices(environment).next().is_none() {
        "no WebGPU adapter was found".to_string()
    } else {
        log::info!("AI models use WebGPU through {}", path.display());
        return true;
    };
    log::warn!(
        "WebGPU acceleration for AI models is unavailable: {}",
        reason
    );
    false
}

#[cfg(target_os = "linux")]
fn webgpu_device() -> Option<ort::device::Device<'static>> {
    static REGISTERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let environment = environment().ok()?;
    if !*REGISTERED.get_or_init(|| register_webgpu_plugin(environment)) {
        return None;
    }
    webgpu_devices(environment).next()
}

#[cfg(target_os = "linux")]
fn add_gpu_provider(builder: SessionBuilder, _model_path: &Path) -> ort::Result<SessionBuilder> {
    let device = webgpu_device().ok_or_else(|| ort::Error::new("No WebGPU adapter"))?;
    let options = [(
        format!("{}.powerPreference", WEBGPU_EP),
        "high-performance".to_string(),
    )];
    Ok(builder.with_devices([device], Some(&options[..]))?)
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn add_gpu_provider(builder: SessionBuilder, _model_path: &Path) -> ort::Result<SessionBuilder> {
    Ok(builder)
}

#[cfg(target_os = "linux")]
fn gpu_provider_available() -> bool {
    webgpu_device().is_some()
}

#[cfg(not(target_os = "linux"))]
fn gpu_provider_available() -> bool {
    cfg!(any(target_os = "windows", target_os = "macos"))
}

fn gpu_allowed_on_platform() -> bool {
    !cfg!(target_os = "macos")
}

fn half_precision_gpu() -> bool {
    gpu_allowed_on_platform() && !cfg!(target_os = "linux")
}

fn webgpu_half_precision(app_handle: &tauri::AppHandle) -> bool {
    cfg!(target_os = "linux")
        && get_or_init_gpu_context(&app_handle.state::<AppState>(), app_handle).is_ok_and(
            |context| {
                context
                    .adapter
                    .features()
                    .contains(wgpu::Features::SHADER_F16)
            },
        )
}

type ModelPatch = fn() -> ort::Result<Model>;

fn i64_initializer(values: &[i64]) -> ort::Result<Tensor<i64>> {
    let mut tensor = Tensor::<i64>::new(&Allocator::default(), [values.len()])?;
    tensor.extract_tensor_mut().1.copy_from_slice(values);
    Ok(tensor)
}

fn create_session(
    source: &ModelSource,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
    fixed_dims: &[(&str, i64)],
) -> ort::Result<Session> {
    #[cfg(target_os = "macos")]
    let _compiling = use_gpu.then(|| COREML_COMPILE.lock().unwrap_or_else(|e| e.into_inner()));
    let mut builder = session_builder()?;
    if use_gpu || kind == SessionKind::OneShot {
        builder = builder.with_memory_pattern(false)?;
    }
    if use_gpu && kind == SessionKind::OneShot {
        builder = builder.with_config_entry("ep.dml.disable_memory_arena", "1")?;
    }
    for &(name, size) in fixed_dims {
        builder = builder.with_dimension_override(name, size)?;
    }
    if use_gpu {
        let gpu_path = source.path().unwrap_or(Path::new(""));
        builder = add_gpu_provider(builder, gpu_path)?;
    }
    let cpu = CPU::default()
        .with_arena_allocator(kind == SessionKind::Persistent)
        .build();
    let mut builder = builder.with_execution_providers([cpu])?;
    let session = match patch {
        Some(patch) => {
            let model = patch()?;
            let mut session = match source {
                ModelSource::File(path) => builder.edit_from_file(path)?,
                ModelSource::Bundled { bytes, .. } => builder.edit_from_memory(bytes)?,
            };
            session.apply_model(&model)?;
            session.into_session()
        }
        None => match source {
            ModelSource::File(path) => builder.commit_from_file(path),
            ModelSource::Bundled { bytes, .. } => builder.commit_from_memory(bytes),
        },
    }?;
    #[cfg(target_os = "macos")]
    if use_gpu
        && let Some(path) = source.path()
        && let Some(dir) = coreml_cache_dir(path)
    {
        let _ = fs::write(dir.join(COREML_READY), []);
    }
    Ok(session)
}

fn build_session(
    source: &ModelSource,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
) -> Result<ModelSession> {
    build_session_with_dims(source, kind, use_gpu, patch, &[])
}

fn build_session_with_dims(
    source: &ModelSource,
    kind: SessionKind,
    use_gpu: bool,
    patch: Option<ModelPatch>,
    fixed_dims: &[(&'static str, i64)],
) -> Result<ModelSession> {
    let gpu_key = source.gpu_key();
    if use_gpu && !gpu_failed(&gpu_key) && gpu_provider_available() {
        match create_session(source, kind, true, patch, fixed_dims) {
            Ok(session) => {
                return Ok(ModelSession {
                    session: Some(session),
                    cpu_fallback: Some(CpuFallback {
                        source: source.clone(),
                        kind,
                        patch,
                        fixed_dims: fixed_dims.to_vec(),
                    }),
                    generation: SESSION_GENERATION.load(Ordering::Relaxed),
                    #[cfg(target_env = "ohos")]
                    cann: None,
                    #[cfg(target_env = "ohos")]
                    ort_fallback: None,
                });
            }
            Err(e) => log::warn!(
                "GPU acceleration unavailable for {}, falling back to CPU: {}",
                gpu_key.display(),
                e
            ),
        }
    }
    Ok(ModelSession {
        session: Some(create_session(source, kind, false, patch, fixed_dims)?),
        cpu_fallback: None,
        generation: SESSION_GENERATION.load(Ordering::Relaxed),
        #[cfg(target_env = "ohos")]
        cann: None,
        #[cfg(target_env = "ohos")]
        ort_fallback: None,
    })
}
pub fn gpu_acceleration_enabled(app_handle: &tauri::AppHandle) -> bool {
    crate::app::settings::load_settings(app_handle.clone())
        .map(|settings| settings.ai_gpu_acceleration)
        .unwrap_or(true)
}

/// OHOS: CANN graphs that failed at run time, by `.om` filename. The session
/// builders skip those rungs from then on, so the retry and every later task
/// run on ORT instead.
#[cfg(target_env = "ohos")]
static CANN_RUN_FAILED: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);

/// OHOS: has the CANN graph `om_filename` already failed at run time?
#[cfg(target_env = "ohos")]
fn cann_graph_failed(om_filename: &str) -> bool {
    CANN_RUN_FAILED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|failed| failed.contains(om_filename))
}

/// OHOS: record a run-time failure of the CANN graph `om_filename` and forget
/// the cached session `cached` that holds it, so the task is retried on ORT
/// and later tasks are built without that graph.
#[cfg(target_env = "ohos")]
pub fn forget_failed_cann(om_filename: &'static str, cached: CachedModel) {
    log::warn!("NPU mode: {om_filename} failed at run time; it is not used again in this run.");
    CANN_RUN_FAILED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(om_filename);
    if let Some(app_handle) = crate::render::gpu::context::app_handle() {
        let state = app_handle.state::<AppState>();
        if let Some(ai) = state
            .ai_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            match cached {
                CachedModel::Denoise => ai.denoise_model = None,
                CachedModel::Upscale => ai.upscale_model = None,
                CachedModel::Clip => ai.clip_models = None,
                CachedModel::Masks => {}
            }
        }
    }
}

/// OHOS: a fresh CPU ORT session for `filename` (models dir, else the HAP
/// bundle) — used to retry a task after a CANN run-time failure.
#[cfg(target_env = "ohos")]
pub fn ort_cpu_model_session(filename: &str) -> Result<ModelSession> {
    let app_handle = crate::render::gpu::context::app_handle()
        .ok_or_else(|| anyhow::anyhow!("app handle is not available yet"))?;
    let models_dir = get_models_dir(app_handle)?;
    let source = ModelSource::resolve(filename, &models_dir);
    match &source {
        ModelSource::File(path) => prepared_session(path, false),
        ModelSource::Bundled { .. } => build_session(&source, SessionKind::OneShot, false, None),
    }
}

/// OHOS: whether the shared NPU backend setting is on — the same
/// `ai_denoise_backend == "npu"` switch that gates the denoise / LaMa /
/// upscale `.om` paths. Always false off-OHOS.
fn npu_backend_enabled(_app_handle: &tauri::AppHandle) -> bool {
    #[cfg(target_env = "ohos")]
    {
        crate::app::settings::load_settings(_app_handle.clone())
            .unwrap_or_default()
            .ai_denoise_backend
            .as_deref()
            .is_some_and(|backend| backend == "npu")
    }
    #[cfg(not(target_env = "ohos"))]
    {
        false
    }
}

pub fn reset_ai_sessions(ai_state_mutex: &Mutex<Option<AiState>>) {
    if let Some(ai_state) = ai_state_mutex.lock().unwrap().as_mut() {
        ai_state.release_sessions();
    }
    PARKED_SESSIONS.lock().unwrap().clear();
    GPU_FAILED.lock().unwrap().clear();
    SESSION_GENERATION.fetch_add(1, Ordering::Relaxed);
}

#[cfg(target_env = "ohos")]
pub struct ClipNpu {
    /// `clipvis_om.om`: [1,3,224,224] f32 → [1,512,1,1] f32.
    pub vision: Mutex<crate::ohos_integration::om::OmModel>,
    /// `clip_text_mi2.om`: input_ids int32 [1,77] + padding mask [1,1,77,77]
    /// → hidden [1,1,77,512] (out 1) + a fixed-eos text_embeds (out 0, unused).
    pub text: Mutex<crate::ohos_integration::om::OmModel>,
    /// `/text_projection/MatMul` weight [512,512] f32 (host-side pooling).
    pub proj: ndarray::Array2<f32>,
}

pub struct ClipModels {
    /// The combined ORT model. `None` while the OHOS NPU towers serve CLIP;
    /// it is built on the first use of the ORT path (`with_ort`), i.e. only
    /// after a run-time NPU failure.
    pub model: Mutex<Option<ModelSession>>,
    /// Where `CLIP_MODEL_FILENAME` lives — needed to build the ORT model late.
    models_dir: PathBuf,
    pub tokenizer: Tokenizer,
    /// OHOS: CANN `.om` split of the CLIP towers (vision + mask-input text +
    /// host-side pooling/projection). None → the ORT combined model is used.
    #[cfg(target_env = "ohos")]
    pub npu: Option<ClipNpu>,
}

impl ClipModels {
    /// Run `infer` on the combined ORT model, building it first if CLIP has
    /// only used the NPU so far.
    pub fn with_ort<T>(&self, infer: impl Fn(&mut Session) -> Result<T>) -> Result<T> {
        let mut slot = self.model.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            log::info!("CLIP: building the CPU (ORT) model on first use.");
            let source = ModelSource::resolve(CLIP_MODEL_FILENAME, &self.models_dir);
            let built = build_session(&source, SessionKind::Persistent, false, None).map_err(|e| {
                anyhow::anyhow!(
                    "the CLIP CPU model {} could not be loaded ({e}); it is downloaded by the next CLIP task",
                    CLIP_MODEL_FILENAME
                )
            })?;
            *slot = Some(built);
        }
        slot.as_mut()
            .expect("the ORT model was just built")
            .run(infer)
    }
}

pub(crate) fn get_models_dir(app_handle: &tauri::AppHandle) -> Result<PathBuf> {
    let models_dir = crate::app_paths::app_data_dir(app_handle)?.join("models");
    if !models_dir.exists() {
        fs::create_dir_all(&models_dir)?;
    }
    Ok(models_dir)
}

/// Report whether the side-loaded CANN denoise model is present in the models
/// directory, plus its size. The `.om` is a per-SoC artifact that is not
/// shipped with the app, so Settings uses this to tell the user whether the
/// NPU backend can actually engage or will silently fall back to CPU.
#[cfg(target_env = "ohos")]
pub fn denoise_om_status(app_handle: &tauri::AppHandle) -> Result<(bool, u64)> {
    let path = get_models_dir(app_handle)?.join(DENOISE_OM_FILENAME);
    match fs::metadata(&path) {
        Ok(meta) => Ok((true, meta.len())),
        // A release HAP can carry the .om in its rawfile bundle; report it as
        // available before the first extraction (Settings copy stays honest).
        Err(_) => Ok((
            crate::ohos_integration::rawfile_models::has(DENOISE_OM_FILENAME),
            crate::ohos_integration::rawfile_models::size(DENOISE_OM_FILENAME).unwrap_or(0),
        )),
    }
}

/// Initialise ONNX Runtime once, lazily. `ort::init()` panics (ort lib.rs:111)
/// when the dylib is missing, so a plain `?` is not enough — catch the panic
/// and turn it into a normal error the AI commands can surface (BUILD-18).
/// On OpenHarmony the dylib may legitimately be absent from a stripped build;
/// AI features degrade gracefully when this returns Err.
pub fn ensure_ort_available() -> Result<(), String> {
    static INIT: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let init = std::panic::catch_unwind(|| environment().map(|_| ()));
        match init {
            Ok(Ok(())) => {
                log::info!("[ai] ONNX Runtime initialised");
                Ok(())
            }
            Ok(Err(error)) => {
                let message = format!(
                    "ONNX Runtime is unavailable on this device — AI features are disabled: {error}"
                );
                log::error!("[ai] {message}");
                Err(message)
            }
            Err(_) => {
                let message = "ONNX Runtime is missing from this build — AI features are disabled"
                    .to_string();
                log::error!("[ai] {message}");
                Err(message)
            }
        }
    })
    .clone()
}

type Cancelled<'a> = &'a (dyn Fn() -> bool + Sync);

async fn download_model(
    app_handle: &tauri::AppHandle,
    asset: &ModelAsset,
    dest: &Path,
    cancelled: Cancelled<'_>,
) -> Result<()> {
    let parent = dest.parent().ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot determine parent directory for downloaded asset {}",
            dest.display()
        )
    })?;
    fs::create_dir_all(parent)?;
    let file_name = dest
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("Invalid downloaded asset path {}", dest.display()))?;
    let tmp_path = dest.with_file_name(format!(".{}.download", file_name));

    let written = async {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .build()?;
        let mut response = client.get(asset.url).send().await?.error_for_status()?;
        let total = response.content_length().unwrap_or(0);
        let mut file = fs::File::create(&tmp_path)?;
        let mut written = 0u64;
        let mut last_progress = Instant::now();
        let report = |current: u64| {
            let _ = app_handle.emit(
                "ai-model-download-progress",
                serde_json::json!({ "name": asset.name, "current": current, "total": total }),
            );
        };
        while let Some(chunk) = response.chunk().await? {
            if cancelled() {
                anyhow::bail!("Download cancelled");
            }
            file.write_all(&chunk)?;
            written += chunk.len() as u64;
            if total > 0 && last_progress.elapsed() >= Duration::from_millis(200) {
                last_progress = Instant::now();
                report(written);
            }
        }
        if total > 0 {
            report(written);
        }
        file.sync_all()?;
        anyhow::Ok(written)
    }
    .await;
    let written = written.inspect_err(|_| {
        let _ = fs::remove_file(&tmp_path);
    })?;
    if written == 0 {
        let _ = fs::remove_file(&tmp_path);
        return Err(anyhow::anyhow!(
            "Downloaded asset for {} was empty",
            dest.display()
        ));
    }

    if let Err(rename_error) = fs::rename(&tmp_path, dest) {
        // A stale destination is the common recoverable case on a normal file
        // system: drop it and retry the rename once. Both steps may themselves
        // fail (e.g. a read-only parent on OHOS), in which case the copy
        // fallback below still gets a chance.
        if dest.exists()
            && !dest.is_dir()
            && fs::remove_file(dest).is_ok()
            && fs::rename(&tmp_path, dest).is_ok()
        {
            return Ok(());
        }
        // Some OHOS file systems (the FUSE app-data mount) deny rename() while
        // allowing ordinary writes, so retrying cannot help. Fall back to a
        // plain byte copy and drop the temp file (D-31).
        log::warn!(
            "[ai] rename({}) failed ({}); falling back to byte copy",
            dest.display(),
            rename_error
        );
        fs::copy(&tmp_path, dest)?;
        let _ = fs::remove_file(&tmp_path);
    }
    Ok(())
}

fn file_stamp(path: &Path) -> Option<(u64, u128)> {
    let metadata = fs::metadata(path).ok()?;
    let modified = metadata
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some((metadata.len(), modified))
}

#[derive(Serialize, Deserialize, PartialEq)]
struct VerifiedModel {
    sha256: String,
    size: u64,
    modified: u128,
}

pub(crate) fn verify_sha256(path: &Path, expected_hash: &str) -> Result<bool> {
    let Some((size, modified)) = file_stamp(path) else {
        return Ok(false);
    };
    let record = VerifiedModel {
        sha256: expected_hash.to_string(),
        size,
        modified,
    };
    let key = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    let ledger_path = path.with_file_name(VERIFIED_LEDGER);
    let read_ledger = || -> HashMap<String, VerifiedModel> {
        fs::read(&ledger_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    };
    {
        let _guard = VERIFIED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if read_ledger().get(&key) == Some(&record) {
            return Ok(true);
        }
    }
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; HASH_CHUNK];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    let valid = hex::encode(hasher.finalize()) == expected_hash;
    let _guard = VERIFIED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut ledger = read_ledger();
    let changed = if valid {
        ledger.insert(key, record)
            != Some(VerifiedModel {
                sha256: expected_hash.to_string(),
                size,
                modified,
            })
    } else {
        ledger.remove(&key).is_some()
    };
    if changed && let Ok(bytes) = serde_json::to_vec(&ledger) {
        let _ = fs::write(&ledger_path, bytes);
    }
    Ok(valid)
}

pub(crate) async fn download_and_verify_model(
    app_handle: &tauri::AppHandle,
    models_dir: &Path,
    asset: &ModelAsset,
) -> Result<()> {
    download_and_verify_model_until(app_handle, models_dir, asset, &|| false).await
}

async fn download_and_verify_model_until(
    app_handle: &tauri::AppHandle,
    models_dir: &Path,
    asset: &ModelAsset,
    cancelled: Cancelled<'_>,
) -> Result<()> {
    let dest_path = models_dir.join(asset.filename);
    let file_exists = dest_path.exists();
    let is_valid = match asset.sha256 {
        Some(expected_hash) => verify_sha256(&dest_path, expected_hash)?,
        None => dest_path.exists(),
    };

    if !is_valid {
        // BUG-2026-11-28-13 follow-up: a Quick Erase run downloaded
        // lama_fp16.onnx although the file was later reported ready, and the
        // on-site evidence could not decide between a stale file, a race, or
        // a different verdict at that instant. Log the exact pre-download
        // verdict (path / exists / hash outcome) so the next repro is
        // decisive instead of guesswork.
        log::info!(
            "[ai-model] {} not usable at {:?} (exists={file_exists}, hash_check={}), fetching",
            asset.name,
            dest_path,
            asset.sha256.is_some(),
        );
        // Release HAPs bundle the high-frequency models in rawfile; a bundled
        // copy only counts when it matches the pinned sha256. This branch is
        // only taken when there is no local file at all: a file that exists
        // but fails verification is replaced by the re-download below, and
        // ModelSource::resolve prefers an existing file over the bundle. On
        // a bundled mismatch - or when nothing is bundled (debug builds) -
        // fall through to the download path.
        if !dest_path.exists()
            && let Some(bytes) = read_bundled_model(asset.filename)
        {
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let bundled_hash = hex::encode(hasher.finalize());
            let bundled_valid = match asset.sha256 {
                Some(expected_hash) => bundled_hash == expected_hash,
                None => true,
            };
            if bundled_valid {
                log::info!(
                    "Using bundled model {} (HAP rawfile bundle)",
                    asset.filename
                );
                return Ok(());
            }
            log::warn!(
                "Bundled model {} failed sha256 verification, downloading instead",
                asset.filename
            );
        }
        if dest_path.exists() {
            println!("Model {} has incorrect hash. Re-downloading.", asset.name);
            fs::remove_file(&dest_path)?;
        }
        let _ = app_handle.emit("ai-model-download-start", asset.name);
        let download_result = async {
            download_model(app_handle, asset, &dest_path, cancelled).await?;
            if let Some(expected_hash) = asset.sha256
                && !verify_sha256(&dest_path, expected_hash)?
            {
                return Err(anyhow::anyhow!(
                    "Failed to verify model {} after download. Hash mismatch.",
                    asset.name
                ));
            }
            Ok(())
        }
        .await;
        let _ = app_handle.emit(
            "ai-model-download-finish",
            serde_json::json!({
                "name": asset.name,
                "error": download_result.as_ref().err().map(|e| e.to_string()),
                "cancelled": download_result.is_err() && cancelled(),
            }),
        );
        download_result?;
    }
    Ok(())
}

pub async fn get_or_init_ai_models(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
    model: AiMaskModel,
) -> Result<Arc<AiModels>> {
    let is_downloaded = |models: &AiModels| models.downloaded.lock().unwrap().contains(&model);

    if let Some(models) = cached_ai_state(ai_state_mutex, CachedModel::Masks, |state| {
        state.models.clone()
    }) && is_downloaded(&models)
    {
        return Ok(models);
    }

    let _guard = ai_init_lock.lock().await;

    let models = match cached_ai_state(ai_state_mutex, CachedModel::Masks, |state| {
        state.models.clone()
    }) {
        Some(models) => models,
        None => {
            let models = Arc::new(AiModels {
                models_dir: get_models_dir(app_handle)?,
                use_gpu: gpu_acceleration_enabled(app_handle),
                downloaded: Mutex::new(HashSet::new()),
                sam_encoder: Mutex::new(None),
                sam_decoder: Mutex::new(None),
                birefnet: Mutex::new(None),
                esam3_image_encoder: Mutex::new(None),
                esam3_decoder: Mutex::new(None),
                esam3_text_encoder: Mutex::new(None),
                esam3_sky_prompt: Mutex::new(None),
                esam3_face_prompt: Mutex::new(None),
                clip_tokenizer: Mutex::new(None),
                face_landmarks: Mutex::new(None),
                face_segmenter: Mutex::new(None),
                depth_anything: Mutex::new(None),
                npu_backend: npu_backend_enabled(app_handle),
            });
            cache_ai_state(ai_state_mutex, CachedModel::Masks, |state| {
                state.models = Some(models.clone())
            });
            models
        }
    };

    if !is_downloaded(&models) {
        for asset in mask_model_assets(model, models.gpu_inference()) {
            #[cfg(target_env = "ohos")]
            if asset.filename == BIREFNET_FP32_FILENAME && has_bundled_model(BIREFNET_LEAN_FILENAME)
            {
                // The bundle's lean rewrite replaces this download entirely.
                continue;
            }
            download_and_verify_model(app_handle, &models.models_dir, asset).await?;
        }
        let warming = Arc::clone(&models);
        let _ = tokio::task::spawn_blocking(move || warming.warm(model)).await;
        models.downloaded.lock().unwrap().insert(model);
    }

    Ok(models)
}

const SPEECH_DIR: &str = "parakeet-tdt-0.6b-v3";

const SPEECH_ASSETS: [ModelAsset; 4] = [
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/vocab.txt",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/vocab.txt?download=true",
        sha256: Some("d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
        name: "Speech Vocabulary",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/nemo128.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/nemo128.onnx?download=true",
        sha256: Some("a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f"),
        name: "Speech Preprocessor",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/decoder_joint-model.int8.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/decoder_joint-model.int8.onnx?download=true",
        sha256: Some("eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70"),
        name: "Speech Decoder",
    },
    ModelAsset {
        filename: "parakeet-tdt-0.6b-v3/encoder-model.int8.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/parakeet-tdt-0.6b-v3/encoder-model.int8.onnx?download=true",
        sha256: Some("6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09"),
        name: "Speech Encoder",
    },
];

static SPEECH_DOWNLOAD: TokioMutex<()> = TokioMutex::const_new(());

const VOICE_DIR: &str = "deepfilternet3";

const VOICE_ASSETS: [ModelAsset; 3] = [
    ModelAsset {
        filename: "deepfilternet3/enc.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/deepfilternet3/enc.onnx?download=true",
        sha256: Some("7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916"),
        name: "Voice Isolation Encoder",
    },
    ModelAsset {
        filename: "deepfilternet3/erb_dec.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/deepfilternet3/erb_dec.onnx?download=true",
        sha256: Some("ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895"),
        name: "Voice Isolation Mask Decoder",
    },
    ModelAsset {
        filename: "deepfilternet3/df_dec.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/deepfilternet3/df_dec.onnx?download=true",
        sha256: Some("23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a"),
        name: "Voice Isolation Filter Decoder",
    },
];

static VOICE_DOWNLOAD: TokioMutex<()> = TokioMutex::const_new(());

const STEMS_DIR: &str = "htdemucs";

const STEMS_ASSETS: [ModelAsset; 1] = [ModelAsset {
    filename: "htdemucs/htdemucs_fwd.onnx",
    url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/htdemucs_fwd.onnx?download=true",
    sha256: Some("da134ea2b2aefcbd856a40ecc8235479016966462268d03c069e2a0355d62598"),
    name: "Instrument Separation Model",
}];

static STEMS_DOWNLOAD: TokioMutex<()> = TokioMutex::const_new(());

const REMOVAL_DIR: &str = "osor-sdxl";

const REMOVAL_ASSETS: [ModelAsset; 4] = [
    ModelAsset {
        filename: "osor-sdxl/osor_sdxl_encoder_fp16.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/osor-sdxl/osor_sdxl_encoder_fp16.onnx?download=true",
        sha256: Some("2cf9377bd72dfc58f3a2b66e749f4358999ee7ef4fb7d89106d658cb155197f2"),
        name: "Inpainting Encoder",
    },
    ModelAsset {
        filename: "osor-sdxl/osor_sdxl_decoder_fp16.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/osor-sdxl/osor_sdxl_decoder_fp16.onnx?download=true",
        sha256: Some("413db671e5f4b598797e08878436ea16e38142cba8448efefba70e8a95073fce"),
        name: "Inpainting Decoder",
    },
    ModelAsset {
        filename: "osor-sdxl/osor_sdxl_unet_q8.onnx",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/osor-sdxl/osor_sdxl_unet_q8.onnx?download=true",
        sha256: Some("9659c72c62113eb33b9579b98f2d7c00fee099002a04a72f21fd132499aaf532"),
        name: "Inpainting Model",
    },
    ModelAsset {
        filename: "osor-sdxl/osor_sdxl_unet_q8.onnx.data",
        url: "https://hf-mirror.com/CyberTimon/RapidRAW-Models/resolve/main/osor-sdxl/osor_sdxl_unet_q8.onnx.data?download=true",
        sha256: Some("0b3eb2bf1dfc0edb2555077ed6b6c0cbcdee7fcc775d828f5efe1be9b062e087"),
        name: "Inpainting Model",
    },
];

static REMOVAL_DOWNLOAD: TokioMutex<()> = TokioMutex::const_new(());

/// CANN `.omc` (X90 only — XE90 rejects form-16) OSOR-SDXL object-removal
/// encoder/decoder. Built from the fp16 ONNX converted to fp32 with a scalar
/// x1 `Mul` inserted after every InstanceNormalization: without it OMG's
/// `instancenorm_mul_add` fusion miscomputes (cos 0.434 → 0.999999). X90
/// PerfMode 4: encoder 1.15 s vs 11.8 s ORT CPU (cos 0.999499), decoder
/// 2.36 s vs 25.6 s (cos 0.999949); docs/npu/OBJECT_REMOVAL_OSOR.md §7.6.
/// The UNet (2.57 GB q8, 5464 nodes) has no NPU build and stays on ORT.
#[cfg(target_env = "ohos")]
pub const OSOR_ENCODER_OMC_FILENAME: &str = "osor_sdxl_encoder_x90.omc";
#[cfg(target_env = "ohos")]
pub const OSOR_DECODER_OMC_FILENAME: &str = "osor_sdxl_decoder_x90.omc";
/// XE90 `.om` builds of the same graphs, after the channel-tiled native
/// GroupNorm rewrite (and partial-Conv elimination of the largest join).
/// docs/npu/OSOR_UNET_NPU.md §17: encoder 1.82 s, decoder 3.51 s at PerfMode 4.
#[cfg(target_env = "ohos")]
pub const OSOR_ENCODER_XE90_OM_FILENAME: &str = "osor_sdxl_encoder_xe90.om";
#[cfg(target_env = "ohos")]
pub const OSOR_DECODER_XE90_OM_FILENAME: &str = "osor_sdxl_decoder_xe90.om";

pub struct RemovalModels {
    pub encoder: ModelSession,
    pub unet: ModelSession,
    pub decoder: ModelSession,
}

impl RemovalModels {
    pub async fn download(
        app_handle: &tauri::AppHandle,
        cancelled: Cancelled<'_>,
    ) -> Result<PathBuf> {
        get_or_download_assets(
            app_handle,
            &REMOVAL_ASSETS,
            &REMOVAL_DOWNLOAD,
            REMOVAL_DIR,
            cancelled,
        )
        .await
    }

    /// Build the three object-removal sessions. `npu` (OHOS only, decided by
    /// `object_removal_npu_available`) makes the encoder and decoder run on the
    /// CANN graph (X90 `.omc`, XE90 `.om`); every failure falls back to ORT.
    pub fn open(dir: &Path, npu: bool) -> Result<Self> {
        // OHOS: build any ORT fallback sessions with all cores (the XE90
        // encoder/decoder were CPU-bound before their `.om` builds existed).
        #[cfg(target_env = "ohos")]
        let _ort_threads = {
            let threads = object_removal_ort_threads();
            if threads > 4 {
                log::info!("object-removal ORT sessions: intra-op threads = {threads}");
            }
            OrtThreadScope::enter(threads)
        };
        let session = |model: ParkedModel, filename: &str| match take_parked_session(model) {
            Some(session) => Ok(session),
            None => build_session(
                &ModelSource::File(dir.join(filename)),
                SessionKind::OneShot,
                half_precision_gpu(),
                None,
            ),
        };
        #[cfg(target_env = "ohos")]
        let (encoder, decoder) = {
            // Reuse the parked sessions (CANN `.omc`/`.om` OmModels, or the
            // ORT fallback) instead of rebuilding them every call.
            let mut enc = take_parked_session(ParkedModel::RemovalEncoder);
            let mut dec = take_parked_session(ParkedModel::RemovalDecoder);
            if npu {
                // X90: rebuild only when the parked session is missing or not a
                // CANN one. XE90 then tries its `.om` build below.
                if !enc.as_ref().is_some_and(|s| s.has_cann_om())
                    && let Some(cann) = cann_object_removal_session(
                        dir,
                        OSOR_ENCODER_OMC_FILENAME,
                        osor_encoder_omc_contract_matches,
                        "osor-sdxl/osor_sdxl_encoder_fp16.onnx",
                    )
                {
                    enc = Some(cann);
                }
                if !enc.as_ref().is_some_and(|s| s.has_cann_om())
                    && let Some(cann) = cann_object_removal_session(
                        dir,
                        OSOR_ENCODER_XE90_OM_FILENAME,
                        osor_encoder_omc_contract_matches,
                        "osor-sdxl/osor_sdxl_encoder_fp16.onnx",
                    )
                {
                    enc = Some(cann);
                }
                if !dec.as_ref().is_some_and(|s| s.has_cann_om())
                    && let Some(cann) = cann_object_removal_session(
                        dir,
                        OSOR_DECODER_OMC_FILENAME,
                        osor_decoder_omc_contract_matches,
                        "osor-sdxl/osor_sdxl_decoder_fp16.onnx",
                    )
                {
                    dec = Some(cann);
                }
                if !dec.as_ref().is_some_and(|s| s.has_cann_om())
                    && let Some(cann) = cann_object_removal_session(
                        dir,
                        OSOR_DECODER_XE90_OM_FILENAME,
                        osor_decoder_omc_contract_matches,
                        "osor-sdxl/osor_sdxl_decoder_fp16.onnx",
                    )
                {
                    dec = Some(cann);
                }
            }
            (
                match enc {
                    Some(s) => s,
                    None => session(ParkedModel::RemovalEncoder, "osor_sdxl_encoder_fp16.onnx")?,
                },
                match dec {
                    Some(s) => s,
                    None => session(ParkedModel::RemovalDecoder, "osor_sdxl_decoder_fp16.onnx")?,
                },
            )
        };
        #[cfg(not(target_env = "ohos"))]
        let (encoder, decoder) = {
            let _ = npu;
            (
                session(ParkedModel::RemovalEncoder, "osor_sdxl_encoder_fp16.onnx")?,
                session(ParkedModel::RemovalDecoder, "osor_sdxl_decoder_fp16.onnx")?,
            )
        };
        // OHOS: the UNet can run as a segmented CANN chain when the segment
        // files + 3 constant inputs are side-loaded in the models dir
        // (docs/npu/OSOR_UNET_NPU.md): X90 7 × `.omc`, XE90 13 × `.om`.
        // Reuse a parked session first: the XE90 chain keeps its 13 loaded
        // models inside the session, so parking is what makes that cache
        // survive between object-removal calls. Any miss → ORT.
        let unet = match take_parked_session(ParkedModel::RemovalUnet) {
            Some(parked) => parked,
            None => {
                #[cfg(target_env = "ohos")]
                let unet_cann = if npu {
                    cann_unet_chain_session(dir).or_else(|| cann_unet_chain_session_xe90(dir))
                } else {
                    None
                };
                #[cfg(not(target_env = "ohos"))]
                let unet_cann: Option<ModelSession> = None;
                match unet_cann {
                    Some(chain) => chain,
                    None => session(ParkedModel::RemovalUnet, "osor_sdxl_unet_q8.onnx")?,
                }
            }
        };
        Ok(Self {
            encoder,
            unet,
            decoder,
        })
    }

    pub fn park(self) {
        park_session(ParkedModel::RemovalEncoder, self.encoder);
        park_session(ParkedModel::RemovalUnet, self.unet);
        park_session(ParkedModel::RemovalDecoder, self.decoder);
    }

    /// OHOS: load the object-removal NPU chain ahead of the first call (the
    /// XE90 `.om` chain restore is ~47 s). No-op when there is no cached chain.
    #[cfg(target_env = "ohos")]
    pub fn warm(&self) -> Result<bool> {
        self.unet.warm_cann()
    }
}

/// OHOS: warm the object-removal NPU chain when the AI panel opens so the first
/// Generate does not pay the ~47 s XE90 13-segment `.om` restore. The models
/// are parked again afterwards (REMOVAL_IDLE). Returns whether a chain was
/// loaded by this call.
pub async fn prewarm_object_removal(app_handle: &tauri::AppHandle) -> Result<bool, String> {
    #[cfg(not(target_env = "ohos"))]
    {
        let _ = app_handle;
        Ok(false)
    }
    #[cfg(target_env = "ohos")]
    {
        let dir = RemovalModels::download(app_handle, &|| false)
            .await
            .map_err(|e| e.to_string())?;
        if !object_removal_npu_available(app_handle, &dir) {
            return Ok(false);
        }
        tauri::async_runtime::spawn_blocking(move || -> Result<bool> {
            let models = RemovalModels::open(&dir, true)?;
            let warmed = models.warm().unwrap_or(false);
            models.park();
            Ok(warmed)
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
    }
}

pub fn speech_model_downloaded(app_handle: &tauri::AppHandle) -> bool {
    get_models_dir(app_handle).is_ok_and(|models_dir| {
        SPEECH_ASSETS
            .iter()
            .all(|asset| models_dir.join(asset.filename).exists())
    })
}

async fn get_or_download_assets(
    app_handle: &tauri::AppHandle,
    assets: &[ModelAsset],
    download_lock: &TokioMutex<()>,
    dir: &str,
    cancelled: Cancelled<'_>,
) -> Result<PathBuf> {
    let models_dir = get_models_dir(app_handle)?;
    let _guard = download_lock.lock().await;
    for asset in assets {
        download_and_verify_model_until(app_handle, &models_dir, asset, cancelled).await?;
    }
    Ok(models_dir.join(dir))
}

pub async fn get_or_download_speech_model(
    app_handle: &tauri::AppHandle,
    cancelled: Cancelled<'_>,
) -> Result<PathBuf> {
    get_or_download_assets(
        app_handle,
        &SPEECH_ASSETS,
        &SPEECH_DOWNLOAD,
        SPEECH_DIR,
        cancelled,
    )
    .await
}

pub async fn get_or_download_voice_model(
    app_handle: &tauri::AppHandle,
    cancelled: Cancelled<'_>,
) -> Result<PathBuf> {
    get_or_download_assets(
        app_handle,
        &VOICE_ASSETS,
        &VOICE_DOWNLOAD,
        VOICE_DIR,
        cancelled,
    )
    .await
}

pub async fn get_or_download_stems_model(
    app_handle: &tauri::AppHandle,
    cancelled: Cancelled<'_>,
) -> Result<PathBuf> {
    get_or_download_assets(
        app_handle,
        &STEMS_ASSETS,
        &STEMS_DOWNLOAD,
        STEMS_DIR,
        cancelled,
    )
    .await
}

pub async fn get_or_init_denoise_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<DenoiseSession>> {
    if let Some(denoise_model) = cached_ai_state(ai_state_mutex, CachedModel::Denoise, |state| {
        state.denoise_model.clone()
    }) {
        return Ok(denoise_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(denoise_model) = cached_ai_state(ai_state_mutex, CachedModel::Denoise, |state| {
        state.denoise_model.clone()
    }) {
        return Ok(denoise_model);
    }

    let models_dir = get_models_dir(app_handle)?;

    // OpenHarmony NPU path (CANN .om first, then MindSpore Lite .ms), only
    // when the user selected the NPU backend. Any problem falls back to ORT.
    #[cfg(target_env = "ohos")]
    {
        let npu_selected = crate::app::settings::load_settings(app_handle.clone())
            .unwrap_or_default()
            .ai_denoise_backend
            .as_deref()
            .is_some_and(|backend| backend == "npu");
        if npu_selected {
            // BUG-2026-12-01-12: on packages without the CANN runtime every
            // first denoise paid for a dlopen failure plus a doomed .ms
            // download before falling back to ORT. Probe once and skip.
            if !crate::ohos_integration::om::cann_runtime_present() {
                log::info!(
                    "NPU mode: CANN runtime not loadable in this package, going straight to ORT."
                );
            } else {
                // Prefer a side-loaded/downloaded .om; otherwise extract the copy
                // bundled into a release HAP (build-ohos.ps1 -Release).
                let om_path = match provision_bundled_model(app_handle, DENOISE_OM_FILENAME) {
                    Ok(Some(path)) => path,
                    Ok(None) => models_dir.join(DENOISE_OM_FILENAME),
                    Err(e) => {
                        log::warn!(
                            "NPU mode: bundled {} extraction failed ({e}), trying .ms/ORT fallback.",
                            DENOISE_OM_FILENAME
                        );
                        models_dir.join(DENOISE_OM_FILENAME)
                    }
                };
                if om_path.exists() && !cann_graph_failed(DENOISE_OM_FILENAME) {
                    match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                        Ok(model) if denoise_om_contract_matches(&model) => {
                            log::info!("NPU mode: using CANN .om denoise model.");
                            let denoise_model = Arc::new(DenoiseSession::Cann(Mutex::new(model)));
                            crate::register_exit_handler();
                            cache_ai_state(ai_state_mutex, CachedModel::Denoise, |state| {
                                state.denoise_model = Some(denoise_model.clone())
                            });
                            return Ok(denoise_model);
                        }
                        Ok(_) => {
                            log::warn!(
                                "NPU mode: {} IO contract mismatch, trying .ms/ORT fallback.",
                                DENOISE_OM_FILENAME
                            );
                        }
                        Err(e) => {
                            log::warn!(
                                "NPU mode: .om denoise init failed ({e}), trying .ms/ORT fallback."
                            );
                        }
                    }
                }

                match try_provision_ms_model(app_handle, &models_dir).await {
                    Ok(Some(ms_path)) => {
                        match crate::ohos_integration::ms_lite::MsModel::new(&ms_path) {
                            Ok(ms_model) => {
                                log::info!("NPU mode: using MindSpore Lite .ms denoise model.");
                                let denoise_model =
                                    Arc::new(DenoiseSession::Nnrt(Mutex::new(ms_model)));
                                crate::register_exit_handler();
                                cache_ai_state(ai_state_mutex, CachedModel::Denoise, |state| {
                                    state.denoise_model = Some(denoise_model.clone())
                                });
                                return Ok(denoise_model);
                            }
                            Err(e) => {
                                log::warn!(
                                    "NPU mode: MsModel build failed ({e}), falling back to ORT CPU."
                                );
                            }
                        }
                    }
                    _ => {
                        log::warn!("NPU mode: .ms model not available, falling back to ORT CPU.");
                    }
                }
            }
        }
    }

    download_and_verify_model(app_handle, &models_dir, &DENOISE_ASSET).await?;

    ensure_ort_available().map_err(anyhow::Error::msg)?;
    let source = ModelSource::resolve(DENOISE_FILENAME, &models_dir);
    let session = build_session(
        &source,
        SessionKind::Persistent,
        gpu_acceleration_enabled(app_handle),
        Some(denoise_crop_as_slice),
    )?;
    let denoise_model = Arc::new(DenoiseSession::Ort(Mutex::new(session)));

    crate::register_exit_handler();

    cache_ai_state(ai_state_mutex, CachedModel::Denoise, |state| {
        state.denoise_model = Some(denoise_model.clone())
    });

    Ok(denoise_model)
}

/// Validate the CANN (.om) denoise model's IO contract: one f32 input
/// `[1,3,504,504]` and one f32 output `[1,3,504,504]` (the app's
/// nind_denoise_utnet_684 lineage after Pad→Slice surgery -> omg; 504 is
/// the fixed tile size all TileParams variants use).
#[cfg(target_env = "ohos")]
fn denoise_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let expected_bytes = 3 * 504 * 504 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 504, 504] && i.byte_size == expected_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 3, 504, 504] && o.byte_size == expected_bytes)
}

/// The LaMa `.om` is converted from the same ONNX with its inputs pinned to a
/// static 768x768 (docs/npu/LAMA_CANN_NPU_ANALYSIS.md §3): fp32 NCHW I/O, two
/// inputs in omg topological first-use order (image 3ch, then mask 1ch).
#[cfg(target_env = "ohos")]
fn lama_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let side = LAMA_OM_SIDE;
    let img_bytes = 3 * side * side * std::mem::size_of::<f32>();
    let msk_bytes = side * side * std::mem::size_of::<f32>();
    let side = side as i32;
    model.input_count() == 2
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, side, side] && i.byte_size == img_bytes)
        && model
            .input_info(1)
            .is_some_and(|i| i.dims == [1, 1, side, side] && i.byte_size == msk_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 3, side, side] && o.byte_size == img_bytes)
}

/// Validate the CANN (.om) DepthAnything V2 ViT-S graph's IO contract: one
/// f32 input `[1,3,518,518]` and one f32 output `[1,1,518,518]` (static 518
/// tile — docs/npu/DEPTH_ANYTHING_CANN92.md).
#[cfg(target_env = "ohos")]
fn depth_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let in_bytes = 3 * 518 * 518 * std::mem::size_of::<f32>();
    let out_bytes = 518 * 518 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 518, 518] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 1, 518, 518] && o.byte_size == out_bytes)
}

/// Validate the CANN (.om) ESAM3 image-encoder graph's IO contract: one f32
/// input `[1,3,1008,1008]` and three f32 outputs fpn_0/1/2
/// `[1,256,288,288] / [1,256,144,144] / [1,256,72,72]` (pos_0/1/2 are folded
/// away by OMG — docs/npu/ESAM3_IMAGE_TEXT_CANN92.md §1.5).
#[cfg(target_env = "ohos")]
fn esam3_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let in_bytes = 3 * 1008 * 1008 * std::mem::size_of::<f32>();
    let f32sz = std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 3
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 1008, 1008] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 256, 288, 288] && o.byte_size == 256 * 288 * 288 * f32sz)
        && model
            .output_info(1)
            .is_some_and(|o| o.dims == [1, 256, 144, 144] && o.byte_size == 256 * 144 * 144 * f32sz)
        && model
            .output_info(2)
            .is_some_and(|o| o.dims == [1, 256, 72, 72] && o.byte_size == 256 * 72 * 72 * f32sz)
}

/// Validate the CANN (.om) ESAM3 text-encoder graph's IO contract: one int32
/// input `[1,16,1,1]` (tokens) and three f32 outputs — language_features
/// `[1,16,1,256]`, language_padding `[1,16,1,1]`, language_embeds
/// `[1,16,1,512]` (docs/npu/ESAM3_IMAGE_TEXT_CANN92.md §2).
#[cfg(target_env = "ohos")]
fn esam3_text_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    let i32sz = std::mem::size_of::<i32>();
    model.input_count() == 1
        && model.output_count() == 3
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 16, 1, 1] && i.byte_size == 16 * i32sz)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 16, 1, 256] && o.byte_size == 16 * 256 * f32sz)
        && model
            .output_info(1)
            .is_some_and(|o| o.dims == [1, 16, 1, 1] && o.byte_size == 16 * f32sz)
        && model
            .output_info(2)
            .is_some_and(|o| o.dims == [1, 16, 1, 512] && o.byte_size == 16 * 512 * f32sz)
}

/// Validate the two-stage CANN ESAM3 decoder transformer's IO contract by
/// buffer sizes (the `.omc` and the `.om` build pad their dims differently):
/// fpn_0, fpn_1, language_features, language_padding, the four geometry
/// boundary tensors (one of them BOOL, 9 bytes) in, then pred_logits,
/// pred_boxes, pred_masks and presence_logit out.
#[cfg(target_env = "ohos")]
fn esam3_decoder_tf_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    let inputs = [
        256 * 288 * 288 * f32sz,
        256 * 144 * 144 * f32sz,
        16 * 256 * f32sz,
        16 * f32sz,
        9 * 256 * f32sz,
        9,
        5184 * 256 * f32sz,
        5184 * 256 * f32sz,
    ];
    let outputs = [200 * f32sz, 200 * 4 * f32sz, 200 * 288 * 288 * f32sz, f32sz];
    model.input_count() == inputs.len()
        && model.output_count() == outputs.len()
        && inputs.iter().enumerate().all(|(i, bytes)| {
            model
                .input_info(i)
                .is_some_and(|info| info.byte_size == *bytes)
        })
        && outputs.iter().enumerate().all(|(i, bytes)| {
            model
                .output_info(i)
                .is_some_and(|info| info.byte_size == *bytes)
        })
}

/// OHOS: IO contract of the staged ESAM3 decoder.  The stages together take
/// the same eight inputs as the single-graph model (four from the app, four
/// from the geometry part; any stage may take any of them), the last stage
/// returns the four model outputs, and every input of a stage or of a glue
/// graph must be an app input, a geometry output or an output of an earlier
/// stage or glue graph, all matched by tensor name (the stages exchange
/// tensors by name at run time).
#[cfg(target_env = "ohos")]
fn esam3_decoder_staged_contract_matches(
    stages: &[crate::ohos_integration::om::OmModel],
    glue: &mut [ModelSession],
    geometry: &mut ModelSession,
) -> Result<(), String> {
    use crate::ohos_integration::om::OmModel;
    let f32sz = std::mem::size_of::<f32>();
    let final_outputs = [
        ("pred_logits", 200 * f32sz),
        ("pred_boxes", 200 * 4 * f32sz),
        ("pred_masks", 200 * 288 * 288 * f32sz),
        ("presence_logit", f32sz),
    ];
    let name_of = |info: Option<crate::ohos_integration::om::IoInfo>| -> Result<String, String> {
        let info = info.ok_or("missing tensor info")?;
        if info.name.is_empty() {
            return Err("unnamed tensor".into());
        }
        Ok(info.name)
    };
    let inputs_of = |m: &OmModel| -> Result<Vec<(String, usize)>, String> {
        (0..m.input_count())
            .map(|i| {
                Ok((
                    name_of(m.input_info(i))?,
                    m.input_info(i).map_or(0, |x| x.byte_size),
                ))
            })
            .collect()
    };
    let outputs_of = |m: &OmModel| -> Result<Vec<(String, usize)>, String> {
        (0..m.output_count())
            .map(|o| {
                Ok((
                    name_of(m.output_info(o))?,
                    m.output_info(o).map_or(0, |x| x.byte_size),
                ))
            })
            .collect()
    };
    if stages.len() != ESAM3_DECODER_STAGES || glue.len() != ESAM3_DECODER_GLUES {
        return Err("unexpected stage count".into());
    }
    // The four inputs the app provides itself must each be an input of
    // exactly one stage, with the single-graph byte size.  Which stage that
    // is follows from the split (the fpn features feed the last stage since
    // it holds the pixel decoder), and a stage keeps the ONNX input order,
    // which differs from the single graph's.
    let named = [
        ("fpn_0", 256 * 288 * 288 * f32sz),
        ("fpn_1", 256 * 144 * 144 * f32sz),
        ("language_features", 16 * 256 * f32sz),
        ("language_padding", 16 * f32sz),
    ];
    let stage_inputs: Vec<Vec<(String, usize)>> =
        stages.iter().map(inputs_of).collect::<Result<_, _>>()?;
    for (name, bytes) in named {
        let taking = stage_inputs
            .iter()
            .filter(|ins| ins.iter().any(|(n, _)| n == name))
            .count();
        if taking != 1
            || !stage_inputs
                .iter()
                .any(|ins| ins.iter().any(|(n, b)| n == name && *b == bytes))
        {
            return Err(format!(
                "app input {name} of {bytes} bytes is not an input of exactly one stage"
            ));
        }
    }
    let last = outputs_of(stages.last().expect("non-empty"))?;
    for (name, bytes) in final_outputs {
        if !last.iter().any(|(n, b)| n == name && *b == bytes) {
            return Err(format!("stage 5 lacks output {name} of {bytes} bytes"));
        }
    }
    // order: geometry outputs first, then stage k / glue k alternating
    let mut produced: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let geometry_outputs = geometry
        .run(|session| {
            Ok(session
                .outputs()
                .iter()
                .map(|output| output.name().to_string())
                .collect::<Vec<_>>())
        })
        .map_err(|e| e.to_string())?;
    for name in geometry_outputs {
        if !stage_inputs
            .iter()
            .any(|ins| ins.iter().any(|(n, _)| n == &name))
        {
            return Err(format!("geometry output {name} is not a stage input"));
        }
        produced.insert(name, 0);
    }
    let mut order = 1;
    for (k, stage) in stages.iter().enumerate() {
        for (name, _) in inputs_of(stage)? {
            // the four inputs the app provides itself may enter at any stage
            let app_input = named.iter().any(|(n, _)| *n == name);
            if !app_input && !produced.contains_key(&name) {
                return Err(format!(
                    "stage {k} input {name} is produced nowhere before it"
                ));
            }
        }
        for (name, _) in outputs_of(stage)? {
            produced.insert(name, order);
        }
        order += 1;
        if k < glue.len() {
            let (inputs, outputs) = glue[k]
                .run(|session| {
                    Ok((
                        session
                            .inputs()
                            .iter()
                            .map(|i| i.name().to_string())
                            .collect::<Vec<_>>(),
                        session
                            .outputs()
                            .iter()
                            .map(|o| o.name().to_string())
                            .collect::<Vec<_>>(),
                    ))
                })
                .map_err(|e| e.to_string())?;
            if inputs.len() != 1 || !produced.contains_key(&inputs[0]) {
                return Err(format!(
                    "glue {} inputs {inputs:?} are not a single earlier tensor",
                    k + 1
                ));
            }
            for name in outputs {
                produced.insert(name, order);
            }
            order += 1;
        }
    }
    Ok(())
}

/// Validate the CANN selfie-multiclass graph's IO contract (both the `.omc`
/// and the `.om` build have the same one): NHWC f32 `[1,256,256,3]` in,
/// `[1,256,256,6]` logits out.
#[cfg(target_env = "ohos")]
fn selfie_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let in_bytes = 256 * 256 * 3 * std::mem::size_of::<f32>();
    let out_bytes = 256 * 256 * 6 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 256, 256, 3] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 256, 256, 6] && o.byte_size == out_bytes)
}

/// Validate the CANN face-landmarks graph's IO contract (both builds): NHWC
/// f32 `[1,256,256,3]` in; outputs `[1,1,1,1434]` (478 landmarks × 3),
/// `[1,1,1,1]` score and `[1,1,1,1]` (the ORT `[1,1]` third output).
#[cfg(target_env = "ohos")]
fn face_landmarks_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    let in_bytes = 256 * 256 * 3 * f32sz;
    model.input_count() == 1
        && model.output_count() == 3
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 256, 256, 3] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 1, 1, 1434] && o.byte_size == 1434 * f32sz)
        && model
            .output_info(1)
            .is_some_and(|o| o.dims == [1, 1, 1, 1] && o.byte_size == f32sz)
        && model
            .output_info(2)
            .is_some_and(|o| o.dims == [1, 1, 1, 1] && o.byte_size == f32sz)
}

/// OHOS: `sam_vit_b_encoder.omc` — uint8 [1,3,1024,1024] → [1,256,64,64] f32.
#[cfg(target_env = "ohos")]
fn sam_encoder_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 1024, 1024] && i.byte_size == 3 * 1024 * 1024)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 256, 64, 64] && o.byte_size == 256 * 64 * 64 * f32sz)
}

/// The DepthAnything3 `.om` is static 518x518 NCHW f32 with depth + sky out
/// (docs/npu/DEPTH_ANYTHING3_CANN92.md §2).
#[cfg(target_env = "ohos")]
fn normal_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    let plane = 518 * 518 * f32sz;
    model.input_count() == 1
        && model.output_count() == 2
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 518, 518] && i.byte_size == 3 * plane)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 1, 518, 518] && o.byte_size == plane)
        && model
            .output_info(1)
            .is_some_and(|o| o.dims == [1, 1, 518, 518] && o.byte_size == plane)
}

/// The RapidRes `.om` is converted from the same ONNX with its tile input
/// pinned to the upscale tile size (544x544, overlap 16) and must upscale
/// exactly 2x (docs/npu/RAPIDRES_NPU_FEASIBILITY.md §1).
#[cfg(target_env = "ohos")]
fn upscale_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    const TILE: usize = crate::ai::tiling::UPSCALE_TILE_SIZE;
    let out = TILE * 2;
    let in_bytes = 3 * TILE * TILE * std::mem::size_of::<f32>();
    let out_bytes = 3 * out * out * std::mem::size_of::<f32>();
    let tile = TILE as i32;
    let out_dim = out as i32;
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, tile, tile] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 3, out_dim, out_dim] && o.byte_size == out_bytes)
}

/// Provision the MindSpore Lite denoise model: prefer a copy bundled in the
/// HAP rawfile set (release builds), otherwise download/verify it. Either way
/// the pinned SHA256 is enforced. Any failure (bad hash, download error, IO
/// error) results in `Ok(None)`, causing the caller to fall back to the ORT CPU
/// path.
#[cfg(target_env = "ohos")]
async fn try_provision_ms_model(
    app_handle: &tauri::AppHandle,
    models_dir: &Path,
) -> Result<Option<PathBuf>> {
    match provision_bundled_model(app_handle, DENOISE_MS_FILENAME) {
        Ok(Some(path)) => {
            if verify_sha256(&path, DENOISE_MS_SHA256)? {
                return Ok(Some(path));
            }
            log::warn!(
                "NPU mode: bundled {} failed sha256 verification, removing and downloading.",
                path.display()
            );
            let _ = fs::remove_file(&path);
        }
        Ok(None) => {}
        Err(e) => log::warn!("NPU mode: bundled .ms extraction failed ({e}), downloading."),
    }

    match download_and_verify_model(app_handle, models_dir, &DENOISE_MS_ASSET).await {
        Ok(()) => Ok(Some(models_dir.join(DENOISE_MS_FILENAME))),
        Err(e) => {
            log::warn!("NPU model download failed ({e}), falling back to ORT.");
            Ok(None)
        }
    }
}

pub async fn get_or_init_upscale_model(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<UpscaleSession>> {
    if let Some(upscale_model) = cached_ai_state(ai_state_mutex, CachedModel::Upscale, |state| {
        state.upscale_model.clone()
    }) {
        return Ok(upscale_model);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(upscale_model) = cached_ai_state(ai_state_mutex, CachedModel::Upscale, |state| {
        state.upscale_model.clone()
    }) {
        return Ok(upscale_model);
    }

    let models_dir = get_models_dir(app_handle)?;

    // OpenHarmony NPU path, mirroring the denoise selection: the shared NPU
    // backend setting gates it, a side-loaded or HAP-bundled SoC-specific
    // `.om` provides the graph (converted from the same ONNX with its tile input pinned to
    // 544x544 — docs/npu/RAPIDRES_NPU_FEASIBILITY.md §6). Any problem falls
    // back to ORT.
    #[cfg(target_env = "ohos")]
    {
        let npu_selected = crate::app::settings::load_settings(app_handle.clone())
            .unwrap_or_default()
            .ai_denoise_backend
            .as_deref()
            .is_some_and(|backend| backend == "npu");
        if npu_selected {
            // Same lookup as every other CANN model: a copy in the models dir
            // (download / side-load) wins, otherwise materialise the copy that
            // `build-ohos.ps1 -Release` bundles into the HAP.
            let om_path = match provision_bundled_model(app_handle, UPSCALE_OM_FILENAME) {
                Ok(Some(path)) => path,
                Ok(None) => models_dir.join(UPSCALE_OM_FILENAME),
                Err(e) => {
                    log::warn!(
                        "NPU mode: bundled {UPSCALE_OM_FILENAME} extraction failed ({e}), trying the models-dir copy."
                    );
                    models_dir.join(UPSCALE_OM_FILENAME)
                }
            };
            if om_path.exists() && !cann_graph_failed(UPSCALE_OM_FILENAME) {
                match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                    Ok(model) if upscale_om_contract_matches(&model) => {
                        log::info!("NPU mode: using CANN .om upscale model.");
                        let upscale_model = Arc::new(UpscaleSession::Cann(Mutex::new(model)));
                        crate::register_exit_handler();
                        cache_ai_state(ai_state_mutex, CachedModel::Upscale, |state| {
                            state.upscale_model = Some(upscale_model.clone())
                        });
                        return Ok(upscale_model);
                    }
                    Ok(_) => {
                        log::warn!(
                            "NPU mode: {} IO contract mismatch, trying .onnx/ORT fallback.",
                            UPSCALE_OM_FILENAME
                        );
                    }
                    Err(e) => {
                        log::warn!(
                            "NPU mode: .om upscale init failed ({e}), trying .onnx/ORT fallback."
                        );
                    }
                }
            } else {
                log::warn!(
                    "NPU mode: no {} in the models dir or the HAP bundle, using the ORT upscale model.",
                    UPSCALE_OM_FILENAME
                );
            }
        }
    }

    download_and_verify_model(app_handle, &models_dir, &UPSCALE_ASSET).await?;

    let tile = crate::ai::tiling::UPSCALE_TILE_SIZE as i64;
    let session = build_session_with_dims(
        &ModelSource::resolve(UPSCALE_FILENAME, &models_dir),
        SessionKind::Persistent,
        gpu_acceleration_enabled(app_handle),
        None,
        &UPSCALE_SPATIAL_DIMS.map(|dim| (dim, tile)),
    )?;
    let upscale_model = Arc::new(UpscaleSession::Ort(Mutex::new(session)));

    crate::register_exit_handler();

    cache_ai_state(ai_state_mutex, CachedModel::Upscale, |state| {
        state.upscale_model = Some(upscale_model.clone())
    });

    Ok(upscale_model)
}

/// OHOS: load the CANN CLIP towers (vision + mask-input text + projection
/// weight) when the NPU backend is on. Any missing file / contract mismatch
/// falls back to the ORT combined model (returns None).
#[cfg(target_env = "ohos")]
fn build_clip_npu(app_handle: &tauri::AppHandle, models_dir: &std::path::Path) -> Option<ClipNpu> {
    if !npu_backend_enabled(app_handle) {
        return None;
    }
    if cann_graph_failed(CLIP_VISION_OM_FILENAME) || cann_graph_failed(CLIP_TEXT_OM_FILENAME) {
        return None;
    }
    let om = |filename: &str| -> Option<crate::ohos_integration::om::OmModel> {
        let path = match provision_bundled_model(app_handle, filename) {
            Ok(Some(path)) => path,
            Ok(None) => models_dir.join(filename),
            Err(e) => {
                log::warn!("NPU mode: bundled {filename} extraction failed ({e}).");
                models_dir.join(filename)
            }
        };
        if !path.exists() {
            log::warn!("NPU mode: no {filename} — CLIP stays on ORT.");
            return None;
        }
        match crate::ohos_integration::om::OmModel::new(&path, OM_PERF_MODE_CNN) {
            Ok(model) => Some(model),
            Err(e) => {
                log::warn!("NPU mode: {filename} init failed ({e}) — CLIP stays on ORT.");
                None
            }
        }
    };
    let vision = om(CLIP_VISION_OM_FILENAME)?;
    if !clip_vision_om_contract_matches(&vision) {
        log::warn!("NPU mode: {CLIP_VISION_OM_FILENAME} IO contract mismatch — CLIP stays on ORT.");
        return None;
    }
    let text = om(CLIP_TEXT_OM_FILENAME)?;
    if !clip_text_om_contract_matches(&text) {
        log::warn!("NPU mode: {CLIP_TEXT_OM_FILENAME} IO contract mismatch — CLIP stays on ORT.");
        return None;
    }
    let proj_bytes = fs::read(models_dir.join(CLIP_TEXT_PROJ_FILENAME))
        .ok()
        .or_else(|| read_bundled_model(CLIP_TEXT_PROJ_FILENAME))?;
    let proj_weights: Vec<f32> = proj_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let proj = ndarray::Array2::from_shape_vec((512, 512), proj_weights).ok()?;
    log::info!("NPU mode: using CANN CLIP vision + text towers (host text projection).");
    Some(ClipNpu {
        vision: Mutex::new(vision),
        text: Mutex::new(text),
        proj,
    })
}

/// OHOS: `clipvis_om.om` — [1,3,224,224] f32 → [1,512,1,1] f32.
#[cfg(target_env = "ohos")]
fn clip_vision_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 224, 224] && i.byte_size == 3 * 224 * 224 * f32sz)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 512, 1, 1] && o.byte_size == 512 * f32sz)
}

/// OHOS: `clip_text_mi2.om` — input_ids int32 [1,77] + padding mask
/// [1,1,77,77] f32 → text_embeds [1,512] + final-layer-norm hidden
/// [1,1,77,512] f32.
#[cfg(target_env = "ohos")]
fn clip_text_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let f32sz = std::mem::size_of::<f32>();
    let i32sz = std::mem::size_of::<i32>();
    model.input_count() == 2
        && model.output_count() == 2
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 77, 1, 1] && i.byte_size == 77 * i32sz)
        && model
            .input_info(1)
            .is_some_and(|i| i.dims == [1, 1, 77, 77] && i.byte_size == 77 * 77 * f32sz)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 512, 1, 1] && o.byte_size == 512 * f32sz)
        && model
            .output_info(1)
            .is_some_and(|o| o.dims == [1, 1, 77, 512] && o.byte_size == 77 * 512 * f32sz)
}

pub async fn get_or_init_clip_models(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
) -> Result<Arc<ClipModels>> {
    if let Some(clip_models) = cached_ai_state(ai_state_mutex, CachedModel::Clip, |state| {
        state.clip_models.clone()
    }) {
        return Ok(clip_models);
    }

    let _guard = ai_init_lock.lock().await;

    if let Some(clip_models) = cached_ai_state(ai_state_mutex, CachedModel::Clip, |state| {
        state.clip_models.clone()
    }) {
        return Ok(clip_models);
    }

    let models_dir = get_models_dir(app_handle)?;

    download_and_verify_model(app_handle, &models_dir, &CLIP_TOKENIZER_ASSET).await?;

    // The tokenizer json is tiny; prefer the app-data file, fall back to the
    // HAP bundle, and only then error out (the ensure step above guarantees
    // one of the two exists).
    let tokenizer_bytes = fs::read(models_dir.join(CLIP_TOKENIZER_FILENAME))
        .ok()
        .or_else(|| read_bundled_model(CLIP_TOKENIZER_FILENAME));
    let tokenizer = match tokenizer_bytes {
        Some(bytes) => Tokenizer::from_bytes(&bytes).map_err(|e| anyhow::anyhow!(e.to_string()))?,
        None => {
            return Err(anyhow::anyhow!(
                "CLIP tokenizer {} not found in models dir or HAP bundle",
                CLIP_TOKENIZER_FILENAME
            ));
        }
    };

    crate::register_exit_handler();

    // NPU first: with both towers and the projection on the NPU, the 606 MB
    // combined ORT model is neither downloaded nor loaded. `with_ort` builds
    // it only if a run-time NPU failure sends CLIP back to ORT (the failed
    // graph is skipped when this function runs again).
    #[cfg(target_env = "ohos")]
    let npu = build_clip_npu(app_handle, &models_dir);
    #[cfg(target_env = "ohos")]
    let need_ort_model = npu.is_none();
    #[cfg(not(target_env = "ohos"))]
    let need_ort_model = true;

    let model = if need_ort_model {
        download_and_verify_model(app_handle, &models_dir, &CLIP_MODEL_ASSET).await?;
        let source = ModelSource::resolve(CLIP_MODEL_FILENAME, &models_dir);
        Some(build_session(
            &source,
            SessionKind::Persistent,
            gpu_allowed_on_platform() && gpu_acceleration_enabled(app_handle),
            None,
        )?)
    } else {
        log::info!(
            "NPU mode: CLIP runs on the NPU; the combined ORT model is only downloaded if a fallback needs it."
        );
        None
    };

    let clip_models = Arc::new(ClipModels {
        model: Mutex::new(model),
        models_dir,
        tokenizer,
        #[cfg(target_env = "ohos")]
        npu,
    });

    cache_ai_state(ai_state_mutex, CachedModel::Clip, |state| {
        state.clip_models = Some(clip_models.clone())
    });

    Ok(clip_models)
}

pub async fn load_shake_reduction_model(
    app_handle: &tauri::AppHandle,
    ai_init_lock: &TokioMutex<()>,
) -> Result<ModelSession> {
    let models_dir = get_models_dir(app_handle)?;

    // OpenHarmony NPU path (XE90 only), gated by the shared NPU backend
    // setting like denoise/LaMa/upscale. The bundled `shake_reduction_npu.om`
    // runs one 384x384 tile in 9.4 s against 13.7 s for ORT on the XE90;
    // X90 keeps ORT because its compiler cannot place this graph on the NPU
    // (scripts/npu/shake_xe90/README.md). Any problem falls back to ORT.
    #[cfg(target_env = "ohos")]
    {
        let npu_selected = crate::app::settings::load_settings(app_handle.clone())
            .unwrap_or_default()
            .ai_denoise_backend
            .as_deref()
            .is_some_and(|backend| backend == "npu");
        if npu_selected && !device_takes_omc(app_handle, &models_dir) {
            let om_path = match provision_bundled_model(app_handle, SHAKE_REDUCTION_OM_FILENAME) {
                Ok(Some(path)) => path,
                Ok(None) => models_dir.join(SHAKE_REDUCTION_OM_FILENAME),
                Err(e) => {
                    log::warn!(
                        "NPU mode: bundled {} extraction failed ({e}), trying ORT fallback.",
                        SHAKE_REDUCTION_OM_FILENAME
                    );
                    models_dir.join(SHAKE_REDUCTION_OM_FILENAME)
                }
            };
            if om_path.exists() {
                match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                    Ok(model) if shake_om_contract_matches(&model) => {
                        log::info!("NPU mode: using CANN .om Shake Reduction model.");
                        crate::register_exit_handler();
                        return Ok(ModelSession::cann(
                            model,
                            OrtFallback {
                                models_dir: models_dir.clone(),
                                filename: SHAKE_REDUCTION_FP32_ASSET.filename,
                            },
                        ));
                    }
                    Ok(_) => log::warn!(
                        "NPU mode: {} IO contract mismatch, falling back to ORT Shake Reduction.",
                        SHAKE_REDUCTION_OM_FILENAME
                    ),
                    Err(e) => log::warn!(
                        "NPU mode: {} could not be loaded ({e}), falling back to ORT Shake Reduction.",
                        SHAKE_REDUCTION_OM_FILENAME
                    ),
                }
            } else {
                log::info!(
                    "NPU mode: {} is not available; using ORT Shake Reduction.",
                    SHAKE_REDUCTION_OM_FILENAME
                );
            }
        }
    }

    let gpu = gpu_acceleration_enabled(app_handle)
        && gpu_provider_available()
        && !gpu_failed(&models_dir.join(SHAKE_REDUCTION_FP16_FILENAME));
    let asset = if gpu && (half_precision_gpu() || webgpu_half_precision(app_handle)) {
        &SHAKE_REDUCTION_FP16_ASSET
    } else {
        &SHAKE_REDUCTION_FP32_ASSET
    };
    {
        let _guard = ai_init_lock.lock().await;
        download_and_verify_model(app_handle, &models_dir, asset).await?;
    }
    build_session(
        &ModelSource::resolve(asset.filename, &models_dir),
        SessionKind::OneShot,
        gpu,
        None,
    )
}

/// The Shake Reduction `.om` takes one f32 NCHW tile `[1,3,384,384]` and
/// returns the steadied tile with the same shape (the tile size of
/// `SHAKE_REDUCTION_TILE`).
#[cfg(target_env = "ohos")]
fn shake_om_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let bytes = 3 * 384 * 384 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 384, 384] && i.byte_size == bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 3, 384, 384] && o.byte_size == bytes)
}

/// OSOR-SDXL encoder `.omc`: one f32 NCHW image `[1,3,768,768]` → the
/// `[1,4,96,96]` latent.
#[cfg(target_env = "ohos")]
fn osor_encoder_omc_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let in_bytes = 3 * 768 * 768 * std::mem::size_of::<f32>();
    let out_bytes = 4 * 96 * 96 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 3, 768, 768] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 4, 96, 96] && o.byte_size == out_bytes)
}

/// OSOR-SDXL decoder `.omc`: the `[1,4,96,96]` cleaned latent → `[1,3,768,768]`.
#[cfg(target_env = "ohos")]
fn osor_decoder_omc_contract_matches(model: &crate::ohos_integration::om::OmModel) -> bool {
    let in_bytes = 4 * 96 * 96 * std::mem::size_of::<f32>();
    let out_bytes = 3 * 768 * 768 * std::mem::size_of::<f32>();
    model.input_count() == 1
        && model.output_count() == 1
        && model
            .input_info(0)
            .is_some_and(|i| i.dims == [1, 4, 96, 96] && i.byte_size == in_bytes)
        && model
            .output_info(0)
            .is_some_and(|o| o.dims == [1, 3, 768, 768] && o.byte_size == out_bytes)
}

/// OHOS: open one OSOR-SDXL CANN graph (PerfMode 4). `None` → the caller
/// builds the ORT session instead. `ort_filename` is the path relative to the
/// models dir used if a run-time NPU failure demotes the session to ORT.
#[cfg(target_env = "ohos")]
fn cann_object_removal_session(
    dir: &Path,
    filename: &str,
    contract: fn(&crate::ohos_integration::om::OmModel) -> bool,
    ort_filename: &'static str,
) -> Option<ModelSession> {
    let models_dir = dir.parent().unwrap_or(dir);
    let path = models_dir.join(filename);
    if !path.exists() {
        return None;
    }
    match crate::ohos_integration::om::OmModel::new(&path, OM_PERF_MODE_CNN) {
        Ok(model) if contract(&model) => {
            log::info!("NPU mode: using CANN object-removal model ({filename})");
            crate::register_exit_handler();
            Some(ModelSession::cann(
                model,
                OrtFallback {
                    models_dir: models_dir.to_path_buf(),
                    filename: ort_filename,
                },
            ))
        }
        Ok(_) => {
            log::warn!("NPU mode: {filename} IO contract mismatch; falling back to ORT.");
            None
        }
        Err(e) => {
            log::warn!("NPU mode: {filename} init failed ({e}); falling back to ORT.");
            None
        }
    }
}

/// OHOS: open the X90 OSOR-SDXL UNet as its 7-segment `.omc` chain. `None`
/// (missing file, constant size mismatch) → the caller builds the ORT session.
/// `ort_filename` is the path relative to the models dir used if a run-time
/// NPU failure demotes the session to ORT.
#[cfg(target_env = "ohos")]
fn cann_unet_chain_session(dir: &Path) -> Option<ModelSession> {
    let models_dir = dir.parent().unwrap_or(dir);
    let chain = crate::ai::unet_chain::UnetChain::from_dir(models_dir)?;
    log::info!("NPU mode: using CANN .omc object-removal UNet chain (7 segments).");
    crate::register_exit_handler();
    Some(ModelSession::unet_chain(
        chain,
        OrtFallback {
            models_dir: models_dir.to_path_buf(),
            filename: "osor-sdxl/osor_sdxl_unet_q8.onnx",
        },
    ))
}

/// OHOS: open the XE90 OSOR-SDXL UNet as its 13-segment `.om` chain. The
/// returned chain caches its 13 loaded `OmModel`s across runs (`.om` restore
/// is ~3 s per segment; after the first call a run costs 2.6 s instead of
/// 38 s). `ort_filename` is the path relative to the models dir used if a
/// run-time NPU failure demotes the session to ORT.
#[cfg(target_env = "ohos")]
fn cann_unet_chain_session_xe90(dir: &Path) -> Option<ModelSession> {
    let models_dir = dir.parent().unwrap_or(dir);
    let chain = crate::ai::unet_chain::UnetChain::from_dir_xe90(models_dir)?;
    log::info!("NPU mode: using CANN .om object-removal UNet chain (13 segments, XE90).");
    crate::register_exit_handler();
    Some(ModelSession::unet_chain(
        chain,
        OrtFallback {
            models_dir: models_dir.to_path_buf(),
            filename: "osor-sdxl/osor_sdxl_unet_q8.onnx",
        },
    ))
}

/// OHOS: whether this object-removal run should take the CANN path. Needs the
/// shared NPU backend toggle and the device-specific artefacts: X90 uses
/// `.omc`; XE90 uses the 13-segment UNet `.om` chain plus the optional
/// encoder/decoder `.om` builds. Any miss keeps that part on ORT.
#[cfg(target_env = "ohos")]
pub fn object_removal_npu_available(app_handle: &tauri::AppHandle, dir: &Path) -> bool {
    let npu_selected = crate::app::settings::load_settings(app_handle.clone())
        .unwrap_or_default()
        .ai_denoise_backend
        .as_deref()
        .is_some_and(|backend| backend == "npu");
    if !npu_selected {
        return false;
    }
    let models_dir = dir.parent().unwrap_or(dir);
    if device_takes_omc(app_handle, models_dir) {
        let mut enc_dec = true;
        for name in [OSOR_ENCODER_OMC_FILENAME, OSOR_DECODER_OMC_FILENAME] {
            let present = match provision_bundled_model(app_handle, name) {
                Ok(Some(path)) => path.exists(),
                Ok(None) => models_dir.join(name).exists(),
                Err(e) => {
                    log::warn!("NPU mode: bundled {name} extraction failed ({e})");
                    models_dir.join(name).exists()
                }
            };
            if !present {
                log::info!("NPU mode: {name} missing; that part of object removal stays on ORT.");
                enc_dec = false;
            }
        }
        if enc_dec {
            return true;
        }
        // the UNet chain alone still qualifies (encoder/decoder then stay on ORT)
        return crate::ai::unet_chain::UnetChain::from_dir(models_dir).is_some();
    }
    // XE90 (`.omc` rejected): the UNet 13-segment `.om` chain is required;
    // the encoder/decoder additionally use their `.om` builds when present.
    crate::ai::unet_chain::UnetChain::from_dir_xe90(models_dir).is_some()
}

pub async fn with_lama<T>(
    app_handle: &tauri::AppHandle,
    ai_init_lock: &TokioMutex<()>,
    run: impl FnOnce(&mut ModelSession) -> T,
) -> Result<T> {
    let _running = LAMA_RUNNING.lock().await;
    let mut session = lama_session(app_handle, ai_init_lock).await?;
    let result = run(&mut session);
    park_session(ParkedModel::Lama, session);
    Ok(result)
}

async fn lama_session(
    app_handle: &tauri::AppHandle,
    ai_init_lock: &TokioMutex<()>,
) -> Result<ModelSession> {
    if let Some(session) = take_parked_session(ParkedModel::Lama) {
        return Ok(session);
    }
    let models_dir = get_models_dir(app_handle)?;

    // OpenHarmony NPU path, mirroring the denoise selection: the shared NPU
    // backend setting gates it and a side-loaded SoC-specific `.om` provides
    // the graph (fp32 weights, static 768x768 — docs/npu/LAMA_CANN_NPU_ANALYSIS.md).
    // Any problem falls back to the ORT model.
    #[cfg(target_env = "ohos")]
    {
        let npu_selected = crate::app::settings::load_settings(app_handle.clone())
            .unwrap_or_default()
            .ai_denoise_backend
            .as_deref()
            .is_some_and(|backend| backend == "npu");
        if npu_selected {
            // XE90: the rebuilt graph runs entirely on the NPU (0.84 s at
            // PerfMode 4). X90 needs the variant with the decoder ConvTranspose
            // rewritten into parity convs + DepthToSpace and the reflect Pads
            // into slice+concat (X90's ConvTranspose kernel fails, its Pad
            // kernel is 10-100x slower): 2.41 s at PerfMode 4, CPU 5.08 s.
            // Accuracy is below ORT in both cases and was accepted by the user
            // (docs/npu/LAMA_XE90_ACCURACY_ACCEPTANCE.md).
            // The older fp32w build stays as the last .om fallback on X90.
            let x90 = device_takes_omc(app_handle, &models_dir);
            let candidates: &[(&str, i32)] = if x90 {
                &[
                    (LAMA_X90_OM_FILENAME, OM_PERF_MODE_CNN),
                    (LAMA_OM_FILENAME, -1),
                ]
            } else {
                &[(LAMA_XE90_OM_FILENAME, OM_PERF_MODE_CNN)]
            };
            for (filename, perf_mode) in candidates {
                let om_path = match provision_bundled_model(app_handle, filename) {
                    Ok(Some(path)) => path,
                    Ok(None) => models_dir.join(filename),
                    Err(e) => {
                        log::warn!(
                            "NPU mode: bundled {} extraction failed ({e}), trying ORT fallback.",
                            filename
                        );
                        models_dir.join(filename)
                    }
                };
                if !om_path.exists() {
                    continue;
                }
                // PerfMode 4 (the small-op-dense CNN optimum) is what both
                // rewritten graphs are tuned for: XE90 0.84 s (vs 2.6-3.0 s at
                // the default), X90 2.41 s (vs 6.3 s at mode 0). The old fp32w
                // fallback keeps the vendor default (docs/npu/LAMA_CANN_NPU_ANALYSIS.md §3 C).
                match crate::ohos_integration::om::OmModel::new(&om_path, *perf_mode) {
                    Ok(model) if lama_om_contract_matches(&model) => {
                        log::info!("NPU mode: using CANN .om LaMa inpainting model ({filename})");
                        crate::register_exit_handler();
                        return Ok(ModelSession::cann(
                            model,
                            OrtFallback {
                                models_dir: models_dir.clone(),
                                filename: LAMA_ASSET.filename,
                            },
                        ));
                    }
                    Ok(_) => log::warn!(
                        "NPU mode: {} IO contract mismatch, trying next / ORT LaMa.",
                        filename
                    ),
                    Err(e) => log::warn!(
                        "NPU mode: {} init failed ({e}), trying next / ORT LaMa.",
                        filename
                    ),
                }
            }
        }
    }

    let gpu = gpu_acceleration_enabled(app_handle) && half_precision_gpu();
    let (asset, kind) = if gpu {
        (&LAMA_FP32_ASSET, SessionKind::Persistent)
    } else {
        (&LAMA_ASSET, SessionKind::OneShot)
    };
    {
        let _guard = ai_init_lock.lock().await;
        download_and_verify_model(app_handle, &models_dir, asset).await?;
    }
    build_session(
        &ModelSource::resolve(asset.filename, &models_dir),
        kind,
        gpu,
        None,
    )
}

async fn normal_model_stream(
    app_handle: &tauri::AppHandle,
    ai_init_lock: &TokioMutex<()>,
) -> Result<ModelSession> {
    let models_dir = get_models_dir(app_handle)?;
    // OHOS NPU path first: the DepthAnything3 `.om` (static 518x518, depth +
    // sky), 1.34GB — not in the release HAP bundle; side-load it into the
    // models dir (a bundled copy is still honoured when present). With the
    // graph in place the ORT asset is only needed if a run-time failure
    // switches the session to ORT.
    #[cfg(target_env = "ohos")]
    if npu_backend_enabled(app_handle) {
        let om_path = match provision_bundled_model(app_handle, NORMAL_OM_FILENAME) {
            Ok(Some(path)) => Some(path),
            Ok(None) => Some(models_dir.join(NORMAL_OM_FILENAME)),
            Err(e) => {
                log::warn!(
                    "NPU mode: bundled {} extraction failed ({e}), trying the models-dir copy.",
                    NORMAL_OM_FILENAME
                );
                Some(models_dir.join(NORMAL_OM_FILENAME))
            }
        };
        if let Some(om_path) = om_path {
            if om_path.exists() {
                match crate::ohos_integration::om::OmModel::new(&om_path, OM_PERF_MODE_CNN) {
                    Ok(model) if normal_om_contract_matches(&model) => {
                        log::info!("NPU mode: using CANN .om DepthAnything3 normal model.");
                        crate::register_exit_handler();
                        return Ok(ModelSession::cann(
                            model,
                            OrtFallback {
                                models_dir: models_dir.clone(),
                                filename: NORMAL_FILENAME,
                            },
                        ));
                    }
                    Ok(_) => log::warn!(
                        "NPU mode: {} IO contract mismatch, falling back to the ORT normal model.",
                        NORMAL_OM_FILENAME
                    ),
                    Err(e) => log::warn!(
                        "NPU mode: {} init failed ({e}), falling back to the ORT normal model.",
                        NORMAL_OM_FILENAME
                    ),
                }
            } else {
                log::warn!(
                    "NPU mode: no {} (side-load it into the models dir), using the ORT normal model.",
                    NORMAL_OM_FILENAME
                );
            }
        }
    }
    // ORT path: only now is the ONNX asset needed.
    {
        let _guard = ai_init_lock.lock().await;
        download_and_verify_model(app_handle, &models_dir, &NORMAL_ASSET).await?;
    }
    build_session(
        &ModelSource::resolve(NORMAL_FILENAME, &models_dir),
        SessionKind::Persistent,
        gpu_allowed_on_platform() && gpu_acceleration_enabled(app_handle),
        None,
    )
}

pub async fn effect_map_session(
    app_handle: &tauri::AppHandle,
    ai_state_mutex: &Mutex<Option<AiState>>,
    ai_init_lock: &TokioMutex<()>,
    kind: EffectMapKind,
) -> Result<ModelSession> {
    if let Some(session) = take_parked_session(ParkedModel::EffectMap(kind)) {
        return Ok(session);
    }
    match kind {
        EffectMapKind::Depth => {
            get_or_init_ai_models(app_handle, ai_state_mutex, ai_init_lock, AiMaskModel::Depth)
                .await?
                .depth_anything_stream()
        }
        EffectMapKind::Normal => normal_model_stream(app_handle, ai_init_lock).await,
    }
}

pub fn park_effect_map_session(kind: EffectMapKind, session: ModelSession) {
    park_session(ParkedModel::EffectMap(kind), session);
}

fn take_parked_session(model: ParkedModel) -> Option<ModelSession> {
    let mut parked = PARKED_SESSIONS.lock().unwrap();
    let index = parked.iter().position(|(parked, ..)| *parked == model)?;
    Some(parked.swap_remove(index).1)
}

fn park_session(model: ParkedModel, session: ModelSession) {
    if session.generation != SESSION_GENERATION.load(Ordering::Relaxed) {
        return;
    }
    let idle = match model {
        ParkedModel::EffectMap(_) => EFFECT_MAP_IDLE,
        ParkedModel::RemovalEncoder | ParkedModel::RemovalUnet | ParkedModel::RemovalDecoder => {
            REMOVAL_IDLE
        }
        _ => INTERACTIVE_IDLE,
    };
    PARKED_SESSIONS
        .lock()
        .unwrap()
        .push((model, session, Instant::now() + idle));
    reap_idle_sessions();
}

fn reap_idle_sessions() {
    let mut reaping = REAPING_SESSIONS.lock().unwrap();
    if !*reaping {
        *reaping = true;
        std::thread::spawn(reap_until_empty);
    }
}

fn cached_sessions() -> Option<&'static Mutex<Option<AiState>>> {
    crate::render::gpu::context::app_handle().map(|app| &app.state::<AppState>().inner().ai_state)
}

fn reap_until_empty() {
    loop {
        std::thread::sleep(REAP_INTERVAL);
        let expired: Vec<_> = {
            let mut parked = PARKED_SESSIONS.lock().unwrap();
            let now = Instant::now();
            let (expired, kept) = parked.drain(..).partition(|(.., until)| *until <= now);
            *parked = kept;
            expired
        };
        drop(expired);
        if let Some(ai_state) = cached_sessions() {
            let released = ai_state.lock().unwrap().as_mut().map(AiState::release_idle);
            drop(released);
        }
        let mut reaping = REAPING_SESSIONS.lock().unwrap();
        let cached = cached_sessions().is_some_and(|ai_state| {
            ai_state
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(AiState::holds_sessions)
        });
        if PARKED_SESSIONS.lock().unwrap().is_empty() && !cached {
            *reaping = false;
            return;
        }
    }
}

const ESAM3_PROMPT_TOKENS: usize = 16;

const ESAM3_EMBED_DIM: usize = 256;

pub struct Esam3Prompt {
    pub features: Array<f32, IxDyn>,
    pub padding: Array<f32, IxDyn>,
}

/// Denoise model backend. ORT is the default on every platform; on
/// OpenHarmony the NPU backends are selected through the AI denoise
/// backend setting (docs/npu/AI_DENOISE_HW_ACCELERATION.md).
pub enum DenoiseSession {
    Ort(Mutex<ModelSession>),
    /// MindSpore Lite NNRT (.ms model).
    #[cfg(target_env = "ohos")]
    Nnrt(Mutex<crate::ohos_integration::ms_lite::MsModel>),
    /// CANN/HIAI (.om model).
    #[cfg(target_env = "ohos")]
    Cann(Mutex<crate::ohos_integration::om::OmModel>),
}

/// RapidRes upscale model backend — the same NPU selection story as
/// `DenoiseSession` (the `ai_denoise_backend` setting governs the whole NPU
/// pipeline). ORT is the default; a side-loaded
/// `2xBHI_small_span_rapidraw.om` next to the ONNX in the models dir runs
/// on the CANN/HIAI NPU instead.
pub enum UpscaleSession {
    Ort(Mutex<ModelSession>),
    /// CANN/HIAI (.om model).
    #[cfg(target_env = "ohos")]
    Cann(Mutex<crate::ohos_integration::om::OmModel>),
}

#[derive(Default)]
pub struct AiState {
    pub models: Option<Arc<AiModels>>,
    pub denoise_model: Option<Arc<DenoiseSession>>,
    pub upscale_model: Option<Arc<UpscaleSession>>,
    pub clip_models: Option<Arc<ClipModels>>,
    pub embeddings: Option<ImageEmbeddings>,
    pub esam3_features: Option<Arc<Esam3Features>>,
    pub face_analysis: Option<Arc<FaceAnalysis>>,
    pub depth_map: Option<CachedDepthMap>,
    last_used: [Option<Instant>; 4],
}

#[derive(Clone, Copy)]
pub(crate) enum CachedModel {
    Masks,
    Denoise,
    Upscale,
    Clip,
}

type ReleasedSessions = (
    Option<Arc<AiModels>>,
    Option<Arc<DenoiseSession>>,
    Option<Arc<UpscaleSession>>,
    Option<Arc<ClipModels>>,
);

impl AiState {
    fn holds_sessions(&self) -> bool {
        self.models.is_some()
            || self.denoise_model.is_some()
            || self.upscale_model.is_some()
            || self.clip_models.is_some()
    }

    fn release_idle(&mut self) -> ReleasedSessions {
        let idle = |model: CachedModel| {
            self.last_used[model as usize].is_some_and(|used| used.elapsed() >= INTERACTIVE_IDLE)
        };
        let (masks, denoise, upscale, clip) = (
            idle(CachedModel::Masks),
            idle(CachedModel::Denoise),
            idle(CachedModel::Upscale),
            idle(CachedModel::Clip),
        );
        (
            self.models
                .take_if(|models| masks && Arc::strong_count(models) == 1),
            self.denoise_model
                .take_if(|model| denoise && Arc::strong_count(model) == 1),
            self.upscale_model
                .take_if(|model| upscale && Arc::strong_count(model) == 1),
            self.clip_models
                .take_if(|models| clip && Arc::strong_count(models) == 1),
        )
    }

    pub fn release_sessions(&mut self) {
        self.models = None;
        self.denoise_model = None;
        self.upscale_model = None;
        self.clip_models = None;
    }

    /// Drop every cached session that no running inference holds (the idle
    /// time of `release_idle` does not apply). Returns how many were dropped.
    #[cfg(target_env = "ohos")]
    fn release_unused(&mut self) -> usize {
        let mut released = 0;
        if self
            .models
            .as_ref()
            .is_some_and(|models| Arc::strong_count(models) == 1)
        {
            self.models = None;
            released += 1;
        }
        if self
            .denoise_model
            .as_ref()
            .is_some_and(|model| Arc::strong_count(model) == 1)
        {
            self.denoise_model = None;
            released += 1;
        }
        if self
            .upscale_model
            .as_ref()
            .is_some_and(|model| Arc::strong_count(model) == 1)
        {
            self.upscale_model = None;
            released += 1;
        }
        if self
            .clip_models
            .as_ref()
            .is_some_and(|models| Arc::strong_count(models) == 1)
        {
            self.clip_models = None;
            released += 1;
        }
        released
    }
}

/// OHOS: the low-memory killer ends the process once MemAvailable falls under
/// about 1 GB, so an inference that needs more than what is left must not
/// start (BUG-2026-12-30-P08: the CPU foreground mask on a 12 GB phone). The
/// model sessions nobody is using are dropped first; when that is not enough
/// the caller fails with a message instead of taking the app down.
#[cfg(target_env = "ohos")]
pub(crate) fn ensure_inference_memory(what: &str, peak_bytes: u64) -> Result<()> {
    const KILLER_HEADROOM_BYTES: u64 = 1 << 30;
    let needed = peak_bytes.saturating_add(KILLER_HEADROOM_BYTES);
    let fits = || {
        crate::app::memory_budget::available_memory_bytes()
            .is_none_or(|available| available >= needed)
    };
    if fits() {
        return Ok(());
    }
    let released = cached_sessions().map_or(0, |ai_state| {
        ai_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map_or(0, AiState::release_unused)
    });
    if fits() {
        log::info!(
            "{what}: released {released} idle model session(s) to free memory for inference"
        );
        return Ok(());
    }
    log::warn!(
        "{what}: needs about {} MiB of free memory; refusing to run (idle sessions released: {released})",
        needed >> 20
    );
    anyhow::bail!("Not enough free memory to generate {what}. Close other apps and try again.")
}

fn cached_ai_state<T>(
    ai_state_mutex: &Mutex<Option<AiState>>,
    model: CachedModel,
    get: impl Fn(&AiState) -> Option<T>,
) -> Option<T> {
    let mut guard = ai_state_mutex.lock().unwrap();
    let state = guard.as_mut()?;
    let cached = get(state);
    if cached.is_some() {
        state.last_used[model as usize] = Some(Instant::now());
    }
    cached
}

fn cache_ai_state(
    ai_state_mutex: &Mutex<Option<AiState>>,
    model: CachedModel,
    store: impl FnOnce(&mut AiState),
) {
    {
        let mut guard = ai_state_mutex.lock().unwrap();
        let state = guard.get_or_insert_with(AiState::default);
        store(state);
        state.last_used[model as usize] = Some(Instant::now());
    }
    reap_idle_sessions();
}

pub const DENOISE_OUTPUT: &str = "denoised";

fn denoise_crop_as_slice() -> ort::Result<Model> {
    let output_type = ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape: Shape::new([1, 3, -1, -1]),
        dimension_symbols: SymbolicDimensions::empty(4),
    };

    let mut graph = Graph::new()?;
    graph.add_initializer("crop_starts", i64_initializer(&[2, 2])?, false)?;
    graph.add_initializer("crop_ends", i64_initializer(&[-2, -2])?, false)?;
    graph.add_initializer("crop_axes", i64_initializer(&[2, 3])?, false)?;
    graph.add_node(Node::new(
        "Slice",
        ONNX_DOMAIN,
        "crop_slice",
        ["conv2d_9", "crop_starts", "crop_ends", "crop_axes"],
        [DENOISE_OUTPUT],
        [],
    )?)?;
    graph.set_outputs([Outlet::new(DENOISE_OUTPUT, output_type)])?;

    let mut model = Model::new([Opset::new(ONNX_DOMAIN, 18)?])?;
    model.set_graph(graph)?;
    Ok(model)
}
