//! OSOR-SDXL UNet on the Kirin NPU — segmented CANN chain (docs/npu/OSOR_UNET_NPU.md).
//!
//! The whole UNet does not fit one OMG model: the folded fp16 weights are
//! 4.9 GiB and OMG's compiled-model buffer is a uint32 (5.14 GB > 4 GiB), and
//! one DMA buffer tops out at 1.5 GiB anyway.  The graph is therefore split by
//! weight budget into sequential segments.  Each is a plain NPU partition with
//! 0 unsupported ops; all boundary tensors are fp16 and are passed by name
//! (skip connections included: `add_13`, `add_22`, `cat_7`, ...).
//!
//! Two builds:
//!   * X90: 7 × `.omc` (800 MiB budget), one model at a time (`from_dir`).
//!     Device: run 3745 ms + init ~1.5 s, wall 5.3–5.5 s vs 29.36 s ORT CPU
//!     (q8), cos 0.999993.
//!   * XE90: 13 × `.om` (400 MiB budget).  Compute is 2.41 s vs 47.24 s CPU,
//!     but the `.om` restore is ~3 s per segment (40.8 s total) — so XE90
//!     keeps the 13 `OmModel`s loaded across runs (`from_dir_xe90`): load
//!     once 38.3 s, then 2.58–2.60 s per run (18×) at ~5.1 GB RSS.
//!
//! Alongside the segment files the models dir holds three fp16 constant
//! inputs that were initializers in the original q8 graph and had to become
//! graph inputs for OMG (its cube check rejects a constant A operand):
//!   pe         [1,77,2048]  (cross-attention context)  315392 B
//!   time       [1,320]      (`_to_copy_1`)                640 B
//!   add        [1,2816]     (`_to_copy_3`)               5632 B

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;

use crate::ohos_integration::om::OmModel;

/// `OmModel` perf mode 4 — the device-proven mode for these graphs.
pub const UNET_CHAIN_PERF_MODE: i32 = 4;

/// Latent input `[1,9,96,96]` f32 (`SIZE`/`LATENT` of retouch::object_removal).
pub const UNET_CHAIN_INPUT_VALUES: usize = 9 * 96 * 96;
/// Output `[1,5,96,96]` f32.
pub const UNET_CHAIN_OUTPUT_VALUES: usize = 5 * 96 * 96;

/// Constant input files (flat names in the models dir) and their exact bytes.
/// Shared by the X90 and XE90 chains (same values, same fp16 bytes).
pub const UNET_PE_FILE: &str = "osor_unet_x90_pe.f16";
pub const UNET_PE_BYTES: usize = 315_392;
pub const UNET_TIME_FILE: &str = "osor_unet_x90_time.f16";
pub const UNET_TIME_BYTES: usize = 640;
pub const UNET_ADD_FILE: &str = "osor_unet_x90_add.f16";
pub const UNET_ADD_BYTES: usize = 5_632;

/// One segment: model file, the named tensors it consumes and produces.
pub struct UnetStep {
    pub model: PathBuf,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
}

/// (file, inputs, outputs) — X90: the 7 `.omc` segments from
/// `scripts/npu/object_removal/osor_unet_segment.py` (budget 800 MiB).
pub const UNET_CHAIN_STEPS: &[(&str, &[&str], &[&str])] = &[
    (
        "osor_unet_x90_seg0.omc",
        &["_to_copy_1", "_to_copy_3", "input", "pe"],
        &[
            "add_13",
            "add_2",
            "add_22",
            "add_24",
            "add_4",
            "add_52",
            "conv2d",
            "conv2d_11",
            "conv2d_5",
            "layer_norm_40",
            "silu_3",
        ],
    ),
    (
        "osor_unet_x90_seg1.omc",
        &["add_24", "add_52", "layer_norm_40", "pe", "silu_3"],
        &["add_55", "add_88", "silu_20"],
    ),
    (
        "osor_unet_x90_seg2.omc",
        &["add_88", "pe", "silu_20", "silu_3"],
        &["cat_4", "silu_26"],
    ),
    (
        "osor_unet_x90_seg3.omc",
        &["add_55", "cat_4", "pe", "silu_26", "silu_3"],
        &["cat_5", "silu_29"],
    ),
    (
        "osor_unet_x90_seg4.omc",
        &["cat_5", "conv2d_11", "pe", "silu_29", "silu_3"],
        &["cat_6", "silu_32"],
    ),
    (
        "osor_unet_x90_seg5.omc",
        &["add_22", "cat_6", "pe", "silu_3", "silu_32"],
        &["cat_7", "silu_37"],
    ),
    (
        "osor_unet_x90_seg6.omc",
        &[
            "add_13", "add_2", "add_4", "cat_7", "conv2d", "conv2d_5", "pe", "silu_3", "silu_37",
        ],
        &["output"],
    ),
];

/// (file, inputs, outputs) — XE90: the 13 `.om` segments from the same script
/// with `--budget-mb 400` (`.om` weights are fp16 too, so 400 MiB → ~400 MB
/// files; the 13 segments total 5.23 GB).
pub const UNET_CHAIN_STEPS_XE90: &[(&str, &[&str], &[&str])] = &[
    (
        "osor_unet_xe90_seg0.om",
        &["_to_copy_1", "_to_copy_3", "input", "pe"],
        &[
            "add_13",
            "add_2",
            "add_22",
            "add_24",
            "add_33",
            "add_4",
            "conv2d",
            "conv2d_11",
            "conv2d_5",
            "silu_3",
            "view_66",
        ],
    ),
    (
        "osor_unet_xe90_seg1.om",
        &["add_33", "pe", "view_66"],
        &["add_51", "view_114"],
    ),
    (
        "osor_unet_xe90_seg2.om",
        &["add_24", "add_51", "pe", "silu_3", "view_114"],
        &["add_55", "add_57", "add_69", "view_156"],
    ),
    (
        "osor_unet_xe90_seg3.om",
        &["add_57", "add_69", "pe", "view_156"],
        &["add_88", "silu_20"],
    ),
    (
        "osor_unet_xe90_seg4.om",
        &["add_88", "pe", "silu_20", "silu_3"],
        &["add_105", "add_90", "layer_norm_87", "linear_310"],
    ),
    (
        "osor_unet_xe90_seg5.om",
        &[
            "add_105",
            "add_88",
            "add_90",
            "layer_norm_87",
            "linear_310",
            "pe",
            "silu_3",
        ],
        &["cat_4", "silu_26"],
    ),
    (
        "osor_unet_xe90_seg6.om",
        &["cat_4", "pe", "silu_26", "silu_3"],
        &["add_125", "add_139", "layer_norm_116"],
    ),
    (
        "osor_unet_xe90_seg7.om",
        &["add_125", "add_139", "add_55", "layer_norm_116", "pe"],
        &["cat_5", "silu_29"],
    ),
    (
        "osor_unet_xe90_seg8.om",
        &["cat_5", "pe", "silu_29", "silu_3"],
        &["add_158", "add_172", "layer_norm_146"],
    ),
    (
        "osor_unet_xe90_seg9.om",
        &["add_158", "add_172", "conv2d_11", "layer_norm_146", "pe"],
        &["cat_6", "silu_32"],
    ),
    (
        "osor_unet_xe90_seg10.om",
        &["cat_6", "pe", "silu_3", "silu_32"],
        &["add_191", "add_205", "layer_norm_176"],
    ),
    (
        "osor_unet_xe90_seg11.om",
        &["add_191", "add_205", "layer_norm_176", "pe"],
        &["upsample_nearest2d"],
    ),
    (
        "osor_unet_xe90_seg12.om",
        &[
            "add_13",
            "add_2",
            "add_22",
            "add_4",
            "conv2d",
            "conv2d_5",
            "pe",
            "silu_3",
            "upsample_nearest2d",
        ],
        &["output"],
    ),
];

/// The three constant fp16 inputs, read from the models dir.
pub struct UnetConsts {
    pub pe: Vec<u8>,
    pub time: Vec<u8>,
    pub add: Vec<u8>,
}

/// A resolved UNet chain (X90 7 × `.omc` or XE90 13 × `.om`).
pub struct UnetChain {
    pub steps: Vec<UnetStep>,
    pub consts: UnetConsts,
    /// Keep the loaded `OmModel`s alive between runs. XE90: its `.om` restore
    /// is ~3 s per segment (40.8 s for 13), so keeping them loaded turns every
    /// later run into a 2.6 s one; the first run pays 38 s. X90: the 7 `.omc`
    /// models also init in ~2 s per run; the device has 32 GB RAM, so they are
    /// cached too (first run pays the init, later runs ~3.7 s).
    cache: bool,
    loaded: Mutex<Option<Vec<OmModel>>>,
}

fn read_const(models_dir: &Path, file: &str, want: usize) -> Option<Vec<u8>> {
    match std::fs::read(models_dir.join(file)) {
        Ok(bytes) if bytes.len() == want => Some(bytes),
        Ok(bytes) => {
            log::warn!(
                "NPU mode: UNet chain constant {file} is {} bytes, expected {want}.",
                bytes.len()
            );
            None
        }
        Err(e) => {
            log::info!("NPU mode: UNet chain constant {file} missing ({e}).");
            None
        }
    }
}

fn build_chain(
    models_dir: &Path,
    table: &'static [(
        &'static str,
        &'static [&'static str],
        &'static [&'static str],
    )],
    cache: bool,
) -> Option<UnetChain> {
    let mut steps = Vec::with_capacity(table.len());
    for (filename, inputs, outputs) in table {
        let model = models_dir.join(filename);
        if !model.exists() {
            log::info!("NPU mode: UNet chain file {filename} is missing.");
            return None;
        }
        steps.push(UnetStep {
            model,
            inputs,
            outputs,
        });
    }
    let pe = read_const(models_dir, UNET_PE_FILE, UNET_PE_BYTES)?;
    let time = read_const(models_dir, UNET_TIME_FILE, UNET_TIME_BYTES)?;
    let add = read_const(models_dir, UNET_ADD_FILE, UNET_ADD_BYTES)?;
    Some(UnetChain {
        steps,
        consts: UnetConsts { pe, time, add },
        cache,
        loaded: Mutex::new(None),
    })
}

impl UnetChain {
    /// X90: resolve the 7 `.omc` segments from `models_dir` (flat files).
    /// `None` when any segment or one of the 3 constants is missing.
    pub fn from_dir(models_dir: &Path) -> Option<UnetChain> {
        build_chain(models_dir, UNET_CHAIN_STEPS, true)
    }

    /// XE90: resolve the 13 `.om` segments from `models_dir`. The loaded
    /// models are cached in self across runs.
    pub fn from_dir_xe90(models_dir: &Path) -> Option<UnetChain> {
        build_chain(models_dir, UNET_CHAIN_STEPS_XE90, true)
    }

    /// Run the chain for one `[1,9,96,96]` f32 latent and return the
    /// `[1,5,96,96]` f32 UNet output (flattened).
    ///
    /// Both chains keep their loaded `OmModel`s alive after the first run
    /// (X90 7 × `.omc`, XE90 13 × `.om`); `warm()` loads them ahead of time.
    ///
    /// Tensors are matched by their runtime names
    /// (`HIAI_MR_BuiltModel_Get{Input,Output}TensorName`), which are the ONNX
    /// tensor names.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            input.len() == UNET_CHAIN_INPUT_VALUES,
            "unet chain: input has {} f32 values, expected {UNET_CHAIN_INPUT_VALUES}",
            input.len()
        );
        anyhow::ensure!(!self.steps.is_empty(), "unet chain: empty");

        if self.cache {
            self.warm()?;
            let guard = self.loaded.lock().unwrap();
            let models = guard.as_ref().expect("loaded");
            let mut blobs = self.initial_blobs(input);
            let mut uses = self.uses_map();
            for (step, model) in self.steps.iter().zip(models.iter()) {
                step_io(step, model, &mut blobs, &mut uses)?;
            }
            return finish_output(&mut blobs);
        }

        let mut blobs = self.initial_blobs(input);
        let mut uses = self.uses_map();
        for step in &self.steps {
            let name = step.model.display();
            let model = OmModel::new(&step.model, UNET_CHAIN_PERF_MODE)
                .map_err(|e| anyhow::anyhow!("unet chain: init {name} failed: {e}"))?;
            step_io(step, &model, &mut blobs, &mut uses)?;
        }
        finish_output(&mut blobs)
    }

    /// Load the cached `.om` models now instead of on the first `run` (XE90).
    /// No-op when the chain is not cached or already loaded. The UI prewarm
    /// path calls this when the AI panel opens so the first Generate does not
    /// pay the 13-segment restore (~47 s).
    pub fn warm(&self) -> Result<bool> {
        if !self.cache {
            return Ok(false);
        }
        let mut guard = self.loaded.lock().unwrap();
        if guard.is_some() {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        let mut models = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let name = step.model.display();
            let model = OmModel::new(&step.model, UNET_CHAIN_PERF_MODE)
                .map_err(|e| anyhow::anyhow!("unet chain: init {name} failed: {e}"))?;
            models.push(model);
        }
        *guard = Some(models);
        log::info!(
            "UNet chain warmed: {} segments in {} ms",
            self.steps.len(),
            started.elapsed().as_millis()
        );
        Ok(true)
    }

    fn initial_blobs(&self, input: &[f32]) -> HashMap<String, Vec<u8>> {
        let mut blobs: HashMap<String, Vec<u8>> = HashMap::new();
        blobs.insert("input".to_string(), f32_le_bytes(input));
        blobs.insert("pe".to_string(), self.consts.pe.clone());
        blobs.insert("_to_copy_1".to_string(), self.consts.time.clone());
        blobs.insert("_to_copy_3".to_string(), self.consts.add.clone());
        blobs
    }

    /// How many steps consume each boundary tensor (to drop it afterwards).
    fn uses_map(&self) -> HashMap<&'static str, usize> {
        let mut uses: HashMap<&'static str, usize> = HashMap::new();
        for step in &self.steps {
            for key in step.inputs {
                *uses.entry(key).or_insert(0) += 1;
            }
        }
        uses
    }
}

/// Feed one segment's named inputs from `blobs`, run it, store its named
/// outputs back, and drop boundary tensors no later step reads.
fn step_io(
    step: &UnetStep,
    model: &OmModel,
    blobs: &mut HashMap<String, Vec<u8>>,
    uses: &mut HashMap<&'static str, usize>,
) -> Result<()> {
    let name = step.model.display();
    anyhow::ensure!(
        model.input_count() == step.inputs.len() && model.output_count() == step.outputs.len(),
        "unet chain {name}: IO count mismatch ({} in / {} out, expected {} / {})",
        model.input_count(),
        model.output_count(),
        step.inputs.len(),
        step.outputs.len()
    );
    for i in 0..model.input_count() {
        let info = model
            .input_info(i)
            .ok_or_else(|| anyhow::anyhow!("unet chain {name}: no input info {i}"))?;
        anyhow::ensure!(
            step.inputs.contains(&info.name.as_str()),
            "unet chain {name}: unexpected input tensor '{}'",
            info.name
        );
        let bytes = blobs
            .get(&info.name)
            .ok_or_else(|| anyhow::anyhow!("unet chain: no blob '{}'", info.name))?;
        anyhow::ensure!(
            bytes.len() == info.byte_size,
            "unet chain {name}: input '{}' is {} bytes, the model wants {}",
            info.name,
            bytes.len(),
            info.byte_size
        );
        model.write_input_bytes(i, bytes)?;
    }
    model.run()?;
    for j in 0..model.output_count() {
        let info = model
            .output_info(j)
            .ok_or_else(|| anyhow::anyhow!("unet chain {name}: no output info {j}"))?;
        anyhow::ensure!(
            step.outputs.contains(&info.name.as_str()),
            "unet chain {name}: unexpected output tensor '{}'",
            info.name
        );
        let bytes = model.read_output_bytes(j)?;
        anyhow::ensure!(
            bytes.len() == info.byte_size,
            "unet chain {name}: output '{}' is {} bytes, the model gave {}",
            info.name,
            bytes.len(),
            info.byte_size
        );
        blobs.insert(info.name.clone(), bytes);
    }
    for key in step.inputs {
        if let Some(left) = uses.get_mut(key) {
            *left = left.saturating_sub(1);
            if *left == 0 {
                blobs.remove(*key);
            }
        }
    }
    Ok(())
}

fn finish_output(blobs: &mut HashMap<String, Vec<u8>>) -> Result<Vec<f32>> {
    let out = blobs
        .remove("output")
        .ok_or_else(|| anyhow::anyhow!("unet chain: no 'output' tensor produced"))?;
    anyhow::ensure!(
        out.len() == UNET_CHAIN_OUTPUT_VALUES * 4,
        "unet chain: output is {} bytes, expected {}",
        out.len(),
        UNET_CHAIN_OUTPUT_VALUES * 4
    );
    let values: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    anyhow::ensure!(
        values.iter().all(|v| v.is_finite()),
        "unet chain: output contains NaN/Inf"
    );
    Ok(values)
}

fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
