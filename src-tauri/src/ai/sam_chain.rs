//! XE90 SAM ViT-b encoder — 29-segment CANN `.om` chain.
//!
//! The single-graph `.omc` (X90, 2.32s) is rejected by the XE90 form-10 store,
//! and the XE90 single-graph `.om` is 20.6s (feature-map memory pressure), so
//! XE90 runs the encoder as the 29-segment chain measured in
//! docs/npu/KIRIN_XE90_SUPPORT.md 晚续 41–43 (Run 2.30s, wall 7.22s vs CPU
//! 11.1s): 8 window segments + 16 global-block query chunks (4 blocks × 4
//! chunks) + 4 chunk-merge "post" segments + the neck segment.
//!
//! Each step is a separate `.om`. Restoring a segment costs ~120 ms plus init
//! and deinit, so a restore-per-run chain spends ~4.5 s of its 7.2 s wall time
//! on loading (docs/npu/KIRIN_XE90_SUPPORT.md 晚续 15). The chain therefore
//! keeps the 29 `OmModel`s resident after the first run, like the OSOR UNet
//! chain does on XE90: measured in the app on 2026-12-29, an encoder run
//! costs 8.2-8.5 s when every segment is restored per run and about 2.8 s
//! from the resident models (process RSS 428 -> 780 MB).
//!
//! The first executions after a restore are also numerically unreliable: with
//! the same box prompt, the mask IoU against the CPU reference was 0.32-0.53
//! and 0.41-0.67 for the first two chain executions, 0.92-0.99 for the third
//! and 0.97-0.995 from the fourth on (three application processes), while the
//! CPU path is bit-identical on every run. A restore-per-run chain therefore
//! returned an unreliable embedding for every mask. The first call on the
//! resident models now executes the chain `WARMUP_EXECUTIONS` extra times on
//! the real input and returns the last result, as the BiRefNet chain does.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;

use crate::ohos_integration::om::OmModel;

/// Buffer key standing for the original uint8 encoder input
/// (`[1,3,1024,1024]` u8).
pub const SAM_CHAIN_INPUT: &str = "@in";

/// `OmModel` perf mode 4 — the device-proven mode for these graphs.
const SAM_CHAIN_PERF_MODE: i32 = 4;

/// Window-segment output / chain activation bytes: `[1,64,64,768]` f32.
const ACT_BYTES: usize = 1 * 64 * 64 * 768 * 4;
/// Global-block chunk output bytes: `[1,12,1024,64]` f32.
const CHUNK_BYTES: usize = 1 * 12 * 1024 * 64 * 4;
/// SAM encoder input bytes: `[1,3,1024,1024]` u8.
const INPUT_BYTES: usize = 1 * 3 * 1024 * 1024;
/// Final embedding bytes: `[1,256,64,64]` f32.
const EMBED_BYTES: usize = 1 * 256 * 64 * 64 * 4;

/// (model file, input buffer keys, output key, expected input bytes, expected
/// output bytes) — the a4-window manifest (`chain_a4w_manifest.txt`) with the
/// bundle-safe flat file names.
pub const SAM_CHAIN_STEPS: &[(&str, &[&str], &str, &[usize], usize)] = &[
    (
        "sam_vit_b_chain_seg0_om.om",
        &[SAM_CHAIN_INPUT],
        "s0",
        &[INPUT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg1_om.om",
        &["s0"],
        "s1",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_blk2_chunk0_om.om",
        &["s1"],
        "b2c0",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk2_chunk1_om.om",
        &["s1"],
        "b2c1",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk2_chunk2_om.om",
        &["s1"],
        "b2c2",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk2_chunk3_om.om",
        &["s1"],
        "b2c3",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk2_post_om.om",
        &["b2c0", "b2c1", "b2c2", "b2c3", "s1"],
        "b2",
        &[
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            ACT_BYTES,
        ],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg3_om.om",
        &["b2"],
        "s3",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg4_om.om",
        &["s3"],
        "s4",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_blk5_chunk0_om.om",
        &["s4"],
        "b5c0",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk5_chunk1_om.om",
        &["s4"],
        "b5c1",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk5_chunk2_om.om",
        &["s4"],
        "b5c2",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk5_chunk3_om.om",
        &["s4"],
        "b5c3",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk5_post_om.om",
        &["b5c0", "b5c1", "b5c2", "b5c3", "s4"],
        "b5",
        &[
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            ACT_BYTES,
        ],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg6_om.om",
        &["b5"],
        "s6",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg7_om.om",
        &["s6"],
        "s7",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_blk8_chunk0_om.om",
        &["s7"],
        "b8c0",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk8_chunk1_om.om",
        &["s7"],
        "b8c1",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk8_chunk2_om.om",
        &["s7"],
        "b8c2",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk8_chunk3_om.om",
        &["s7"],
        "b8c3",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk8_post_om.om",
        &["b8c0", "b8c1", "b8c2", "b8c3", "s7"],
        "b8",
        &[
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            ACT_BYTES,
        ],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg9_om.om",
        &["b8"],
        "s9",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg10_om.om",
        &["s9"],
        "s10",
        &[ACT_BYTES],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_blk11_chunk0_om.om",
        &["s10"],
        "b11c0",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk11_chunk1_om.om",
        &["s10"],
        "b11c1",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk11_chunk2_om.om",
        &["s10"],
        "b11c2",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk11_chunk3_om.om",
        &["s10"],
        "b11c3",
        &[ACT_BYTES],
        CHUNK_BYTES,
    ),
    (
        "sam_vit_b_chain_blk11_post_om.om",
        &["b11c0", "b11c1", "b11c2", "b11c3", "s10"],
        "b11",
        &[
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            CHUNK_BYTES,
            ACT_BYTES,
        ],
        ACT_BYTES,
    ),
    (
        "sam_vit_b_chain_seg12_om.om",
        &["b11"],
        "s12",
        &[ACT_BYTES],
        EMBED_BYTES,
    ),
];

/// One resolved step of the SAM ViT-b chain.
pub struct SamStep {
    pub model: PathBuf,
    pub inputs: Vec<&'static str>,
    pub output: &'static str,
    pub input_bytes: &'static [usize],
    pub output_bytes: usize,
}

/// The resolved 29-segment XE90 SAM ViT-b encoder chain.
pub struct SamChain {
    pub steps: Vec<SamStep>,
    /// The segments, restored once on the first run and kept resident.
    loaded: Mutex<Option<Vec<OmModel>>>,
    /// Set once the resident segments have run `WARMUP_EXECUTIONS` extra
    /// times on real input (see `run`).
    primed: AtomicBool,
}

/// Extra chain executions on the first run of a process; the result of the
/// last execution is the first one returned (see the module notes).
const WARMUP_EXECUTIONS: usize = 3;

impl SamChain {
    pub fn new(steps: Vec<SamStep>) -> SamChain {
        SamChain {
            steps,
            loaded: Mutex::new(None),
            primed: AtomicBool::new(false),
        }
    }

    /// Resolve every chain file from `models_dir` (the caller has already
    /// extracted any bundled copies). Returns `None` when one is missing.
    pub fn from_dir(models_dir: &std::path::Path) -> Option<SamChain> {
        let mut steps = Vec::with_capacity(SAM_CHAIN_STEPS.len());
        for (filename, inputs, output, input_bytes, output_bytes) in SAM_CHAIN_STEPS {
            let model = models_dir.join(filename);
            if !model.exists() {
                log::warn!("NPU mode: SAM chain file {filename} is missing.");
                return None;
            }
            steps.push(SamStep {
                model,
                inputs: inputs.to_vec(),
                output,
                input_bytes,
                output_bytes: *output_bytes,
            });
        }
        Some(SamChain::new(steps))
    }

    fn load(&self, step: &SamStep) -> Result<OmModel> {
        let name = step.model.display();
        let model = OmModel::new(&step.model, SAM_CHAIN_PERF_MODE)
            .map_err(|e| anyhow::anyhow!("sam chain: init {name} failed: {e}"))?;
        anyhow::ensure!(
            model.input_count() == step.inputs.len() && model.output_count() == 1,
            "sam chain {name}: IO count mismatch"
        );
        for (i, want) in step.input_bytes.iter().enumerate() {
            anyhow::ensure!(
                model
                    .input_info(i)
                    .is_some_and(|info| info.byte_size == *want),
                "sam chain {name}: input {i} byte size mismatch"
            );
        }
        anyhow::ensure!(
            model
                .output_info(0)
                .is_some_and(|info| info.byte_size == step.output_bytes),
            "sam chain {name}: output byte size mismatch"
        );
        Ok(model)
    }

    /// Restore every segment now instead of on the first `run` (no-op when
    /// they are already loaded). Returns whether the models are resident
    /// after the call. This does not count as a warm-up execution.
    pub fn warm(&self) -> Result<bool> {
        self.models().map(|_| true)
    }

    /// The resident segments, restored on the first call (~4.1 s). The guard
    /// stays held for the whole run, so chain runs are serialized. The
    /// `Option` is always `Some` when this returns.
    fn models(&self) -> Result<std::sync::MutexGuard<'_, Option<Vec<OmModel>>>> {
        let mut guard = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let started = std::time::Instant::now();
            let models = self
                .steps
                .iter()
                .map(|step| self.load(step))
                .collect::<Result<Vec<_>>>()?;
            *guard = Some(models);
            log::info!(
                "SAM chain loaded: {} segments in {} ms",
                self.steps.len(),
                started.elapsed().as_millis()
            );
        }
        Ok(guard)
    }

    /// Run the whole chain for one uint8 `[1,3,1024,1024]` encoder input and
    /// return the `[1,256,64,64]` f32 embedding (flattened). On the first run
    /// of a process the chain executes `WARMUP_EXECUTIONS` extra times on the
    /// same input and only the last result is returned, so the first mask is
    /// not one of the unreliable post-restore executions (module notes).
    pub fn run(&self, input: &[u8]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            input.len() == INPUT_BYTES,
            "sam chain: input is {} bytes, expected {INPUT_BYTES}",
            input.len()
        );
        let guard = self.models()?;
        let models = guard.as_ref().expect("SAM chain models loaded");
        if !self.primed.load(Ordering::Acquire) {
            for _ in 0..WARMUP_EXECUTIONS {
                log::info!("SAM chain: warm-up execution (result discarded)");
                self.run_once(input, &models)?;
            }
            self.primed.store(true, Ordering::Release);
        }
        self.run_once(input, &models)
    }

    fn run_once(&self, input: &[u8], models: &[OmModel]) -> Result<Vec<f32>> {
        let mut buffers: HashMap<&'static str, Vec<f32>> = HashMap::new();
        let mut uses: HashMap<&'static str, usize> = HashMap::new();
        for step in &self.steps {
            for key in &step.inputs {
                if *key != SAM_CHAIN_INPUT {
                    *uses.entry(*key).or_insert(0) += 1;
                }
            }
        }
        for (step, model) in self.steps.iter().zip(models.iter()) {
            let name = step.model.display();
            for (i, key) in step.inputs.iter().enumerate() {
                if *key == SAM_CHAIN_INPUT {
                    model.write_input_u8(i, input)?;
                } else {
                    let buf = buffers
                        .get(*key)
                        .ok_or_else(|| anyhow::anyhow!("sam chain: missing buffer '{key}'"))?;
                    model.write_input_f32(i, buf)?;
                }
            }
            model.run()?;
            let out = model.read_output_f32(0)?;
            // Drop buffers that no later step reads.
            for key in &step.inputs {
                if *key != SAM_CHAIN_INPUT {
                    if let Some(left) = uses.get_mut(key) {
                        *left = left.saturating_sub(1);
                        if *left == 0 {
                            buffers.remove(*key);
                        }
                    }
                }
            }
            anyhow::ensure!(
                out.iter().all(|v| v.is_finite()),
                "sam chain {name}: output contains NaN/Inf"
            );
            buffers.insert(step.output, out);
        }
        let last = self
            .steps
            .last()
            .ok_or_else(|| anyhow::anyhow!("sam chain: empty"))?;
        buffers
            .remove(last.output)
            .ok_or_else(|| anyhow::anyhow!("sam chain: no output produced"))
    }
}
