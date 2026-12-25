//! XE90 SAM ViT-b encoder — 29-segment CANN `.om` chain.
//!
//! The single-graph `.omc` (X90, 2.32s) is rejected by the XE90 form-10 store,
//! and the XE90 single-graph `.om` is 20.6s (feature-map memory pressure), so
//! XE90 runs the encoder as the 29-segment chain measured in
//! docs/npu/KIRIN_XE90_SUPPORT.md 晚续 41–43 (Run 2.30s, wall 7.22s vs CPU
//! 11.1s): 8 window segments + 16 global-block query chunks (4 blocks × 4
//! chunks) + 4 chunk-merge "post" segments + the neck segment.
//!
//! Each step is a separate `.om`; we restore → init → run → destroy one at a
//! time (keeping all 29 loaded is slower and memory-heavy).

use std::collections::HashMap;
use std::path::PathBuf;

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
}

impl SamChain {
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
        Some(SamChain { steps })
    }

    /// Run the whole chain for one uint8 `[1,3,1024,1024]` encoder input and
    /// return the `[1,256,64,64]` f32 embedding (flattened).
    pub fn run(&self, input: &[u8]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            input.len() == INPUT_BYTES,
            "sam chain: input is {} bytes, expected {INPUT_BYTES}",
            input.len()
        );
        let mut buffers: HashMap<&'static str, Vec<f32>> = HashMap::new();
        let mut uses: HashMap<&'static str, usize> = HashMap::new();
        for step in &self.steps {
            for key in &step.inputs {
                if *key != SAM_CHAIN_INPUT {
                    *uses.entry(*key).or_insert(0) += 1;
                }
            }
        }
        for step in &self.steps {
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
