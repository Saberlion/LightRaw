//! BiRefNet on the Kirin X90 NPU, executed as a plan-driven chain.
//!
//! `chain_plan.txt` defines the step order and names every boundary blob. The
//! six `phase_*.omc` models contain standard operators only; they are restored
//! once with PerfMode 4 and retained for the lifetime of the chain. The twenty
//! `kernel_*.omc` steps are DeformableSample calls that run on the host (see
//! `birefnet_deform.rs`): as custom NPU kernels they cost 4.1 s of the 5.85 s
//! device chain and do not compute correctly inside an application process.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use anyhow::Result;

use crate::ai::birefnet_deform;
use crate::ohos_integration::om::OmModel;

const BIREFNET_CHAIN_DIR: &str = "birefnet-chain";
const BIREFNET_CHAIN_PLAN: &str = "chain_plan.txt";
const BIREFNET_CHAIN_PERF_MODE: i32 = 4;
const GRAPH_INPUT: &str = "in";
const GRAPH_OUTPUT: &str = "final";

/// How one plan step is executed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StepModel {
    /// Index into `BirefnetChain::models`.
    Npu(usize),
    /// `kernel_<H>x<K>.omc`: DeformableSample on the host.
    HostDeform,
}

struct ChainStep {
    model: StepModel,
    file: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// One decision per output, not one decision for the whole step: different
    /// outputs can have different last consumers.
    own_outputs: Vec<bool>,
}

struct LoadedModel {
    file: String,
    model: OmModel,
}

/// A boundary tensor is either host-owned or a view into a model output buffer.
///
/// A borrowed view remains valid only until the same `OmModel` runs again.
/// `own_outputs` is precomputed specifically so that every consumer finishes
/// before that can happen. Models are never mutably borrowed: the vendor API
/// overwrites its ION buffers through `OmModel::run(&self)`.
enum Blob<'a> {
    Owned(Vec<u8>),
    Borrowed(&'a [u8]),
}

impl Blob<'_> {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(bytes) => bytes,
        }
    }
}

pub struct BirefnetChain {
    steps: Vec<ChainStep>,
    models: Vec<LoadedModel>,
    consumers: HashMap<String, usize>,
    /// Shared Rust references do not serialize the vendor's interior mutation.
    /// Keep concurrent `run(&self)` calls from invalidating borrowed outputs.
    run_lock: Mutex<()>,
    /// Set once the chain has executed three times on real input (see `run`).
    primed: std::sync::atomic::AtomicBool,
}

impl BirefnetChain {
    /// Load chain_plan.txt and every distinct .omc once (PerfMode 4).
    pub fn from_dir(models_dir: &Path) -> Result<Self> {
        let chain_dir = models_dir.join(BIREFNET_CHAIN_DIR);
        let plan_path = chain_dir.join(BIREFNET_CHAIN_PLAN);
        let plan = std::fs::read_to_string(&plan_path).map_err(|e| {
            anyhow::anyhow!(
                "birefnet chain: failed to read {}: {e}",
                plan_path.display()
            )
        })?;

        let mut steps = Vec::new();
        let mut model_indices: HashMap<String, usize> = HashMap::new();
        let mut model_files = Vec::new();
        let mut consumers: HashMap<String, usize> = HashMap::new();
        let mut produced = std::collections::HashSet::new();

        for (line_index, raw_line) in plan.lines().enumerate() {
            let line_number = line_index + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let mut fields = line.split_whitespace();
            let file = fields.next().expect("non-empty plan line");
            let input_ids = fields.next();
            let output_ids = fields.next();
            anyhow::ensure!(
                input_ids.is_some() && output_ids.is_some() && fields.next().is_none(),
                "birefnet chain: plan line {line_number} must contain exactly model_file input_ids output_ids"
            );
            anyhow::ensure!(
                Path::new(file).extension().is_some_and(|ext| ext == "omc"),
                "birefnet chain: plan line {line_number} names a non-.omc model '{file}'"
            );

            let inputs = parse_ids(input_ids.expect("checked above"), line_number, "input")?;
            let outputs = parse_ids(output_ids.expect("checked above"), line_number, "output")?;
            anyhow::ensure!(
                !outputs.iter().any(|id| id == GRAPH_INPUT),
                "birefnet chain: plan line {line_number} attempts to overwrite graph input 'in'"
            );
            for id in &inputs {
                anyhow::ensure!(
                    id == GRAPH_INPUT || produced.contains(id),
                    "birefnet chain: plan line {line_number} consumes '{id}' before any producer"
                );
            }
            for id in &outputs {
                anyhow::ensure!(
                    produced.insert(id.clone()),
                    "birefnet chain: plan line {line_number} has a duplicate producer for '{id}'"
                );
            }

            anyhow::ensure!(
                inputs.len() == 3 && outputs.len() == 1 || !file.starts_with("kernel_"),
                "birefnet chain: plan line {line_number}: a kernel step needs 3 inputs and 1 output"
            );
            // First-appearance order is also the model loading order. The plan
            // string is the identity key, matching the C runner's behaviour.
            // Kernel steps never load a model; their shapes come from the
            // tensors at run time.
            let model = if file.starts_with("kernel_") {
                StepModel::HostDeform
            } else {
                match model_indices.get(file) {
                    Some(&index) => StepModel::Npu(index),
                    None => {
                        let index = model_files.len();
                        model_files.push(file.to_string());
                        model_indices.insert(file.to_string(), index);
                        StepModel::Npu(index)
                    }
                }
            };
            for id in &inputs {
                *consumers.entry(id.clone()).or_insert(0) += 1;
            }
            steps.push(ChainStep {
                model,
                file: file.to_string(),
                inputs,
                outputs,
                own_outputs: Vec::new(),
            });
        }

        anyhow::ensure!(!steps.is_empty(), "birefnet chain: plan has no steps");
        let final_step = steps.last().expect("checked non-empty");
        anyhow::ensure!(
            final_step
                .outputs
                .iter()
                .filter(|id| *id == GRAPH_OUTPUT)
                .count()
                == 1
                && !steps[..steps.len() - 1]
                    .iter()
                    .any(|step| step.outputs.iter().any(|id| id == GRAPH_OUTPUT)),
            "birefnet chain: exactly the last step must produce 'final' once"
        );

        let mut models = Vec::with_capacity(model_files.len());
        for file in model_files {
            let path = chain_dir.join(&file);
            let model = OmModel::new(&path, BIREFNET_CHAIN_PERF_MODE).map_err(|e| {
                anyhow::anyhow!(
                    "birefnet chain: failed to load {} (PerfMode 4): {e}",
                    path.display()
                )
            })?;
            models.push(LoadedModel { file, model });
        }

        // Plan ids are positional graph labels, not HIAI tensor names. Validate
        // the full IO arity for every invocation, including repeated models.
        for (step_index, step) in steps.iter().enumerate() {
            let StepModel::Npu(model) = step.model else {
                continue;
            };
            let loaded = &models[model];
            anyhow::ensure!(
                loaded.model.input_count() == step.inputs.len()
                    && loaded.model.output_count() == step.outputs.len(),
                "birefnet chain: step {} ({}) has {} inputs / {} outputs, model expects {} / {}",
                step_index + 1,
                loaded.file,
                step.inputs.len(),
                step.outputs.len(),
                loaded.model.input_count(),
                loaded.model.output_count()
            );
        }

        compute_own_outputs(&mut steps);
        Ok(Self {
            steps,
            models,
            consumers,
            run_lock: Mutex::new(()),
            primed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Run all 26 steps and return the final f32 output values, checked finite.
    ///
    /// On X90 the first execution after load deviates from later ones at fp16
    /// level (measured 2026-12-28 in six application processes: the first
    /// run after every load differs noticeably, the second still differs in
    /// some pixels or is exact, and the third and later runs are bit-identical
    /// to the device reference; runs on zero input do not count). The first
    /// real call therefore executes the chain three times and returns the
    /// last result, so every mask the user sees is the stable one. This costs
    /// two extra inferences on the first call only.
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        let _run_guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.primed.load(std::sync::atomic::Ordering::Acquire) {
            for _ in 0..2 {
                log::info!("BiRefNet chain: warm-up execution (result discarded)");
                self.run_once(input)?;
            }
            self.primed
                .store(true, std::sync::atomic::Ordering::Release);
        }
        self.run_once(input)
    }

    fn run_once(&self, input: &[f32]) -> Result<Vec<f32>> {
        let (mut npu_ms, mut host_ms) = (0u128, 0u128);
        let mut blobs = HashMap::new();
        blobs.insert(GRAPH_INPUT.to_string(), Blob::Owned(f32_le_bytes(input)));
        let mut consumers = self.consumers.clone();

        for (step_index, step) in self.steps.iter().enumerate() {
            let started = std::time::Instant::now();
            match step.model {
                StepModel::Npu(model) => step_io(
                    step_index,
                    step,
                    &self.models[model],
                    &mut blobs,
                    &mut consumers,
                )?,
                StepModel::HostDeform => {
                    host_deform_io(step_index, step, &mut blobs, &mut consumers)?;
                }
            }
            match step.model {
                StepModel::Npu(_) => npu_ms += started.elapsed().as_millis(),
                StepModel::HostDeform => host_ms += started.elapsed().as_millis(),
            }
        }
        log::info!("BiRefNet chain: NPU phases {npu_ms} ms, host DeformableSample {host_ms} ms");
        finish_output(&mut blobs)
    }
}

/// Strictly parse a comma-separated, non-empty list of opaque string ids.
fn parse_ids(field: &str, line_number: usize, kind: &str) -> Result<Vec<String>> {
    let ids: Vec<String> = field.split(',').map(str::to_string).collect();
    anyhow::ensure!(
        !ids.is_empty() && ids.iter().all(|id| !id.is_empty()),
        "birefnet chain: plan line {line_number} has an invalid {kind} id list"
    );
    Ok(ids)
}

/// Apply the C runner's overwrite rule independently to each output.
///
/// For output O of step S, find the last later step that consumes O. If the
/// same model runs again in `(S, last_consumer]`, its output buffer would be
/// overwritten before all consumers execute, so O must be copied. Otherwise a
/// borrowed slice is valid through the last consumer.
fn compute_own_outputs(steps: &mut [ChainStep]) {
    for step_index in 0..steps.len() {
        let mut own_outputs = Vec::with_capacity(steps[step_index].outputs.len());
        {
            let step = &steps[step_index];
            for output in &step.outputs {
                let mut last_consumer = step_index;
                for later in step_index + 1..steps.len() {
                    if steps[later].inputs.iter().any(|id| id == output) {
                        last_consumer = later;
                    }
                }
                let mut overwritten = false;
                for later in step_index + 1..=last_consumer {
                    if let (StepModel::Npu(a), StepModel::Npu(b)) = (steps[later].model, step.model)
                        && a == b
                    {
                        overwritten = true;
                        break;
                    }
                }
                own_outputs.push(overwritten);
            }
        }
        steps[step_index].own_outputs = own_outputs;
    }
}

/// Evaluate one DeformableSample step on the host.
///
/// The three inputs are `feat`, `loc` and `mod` in plan order; the shapes are
/// derived from the tensor sizes and the `kernel_<H>x<K>` model name.
fn host_deform_io(
    step_index: usize,
    step: &ChainStep,
    blobs: &mut HashMap<String, Blob<'_>>,
    consumers: &mut HashMap<String, usize>,
) -> Result<()> {
    let name = &step.file;
    let (feat, loc, modulation) = (
        blob_bytes(blobs, &step.inputs[0], step_index, name)?,
        blob_bytes(blobs, &step.inputs[1], step_index, name)?,
        blob_bytes(blobs, &step.inputs[2], step_index, name)?,
    );
    let shapes =
        birefnet_deform::shapes_from_tensors(name, feat.len(), loc.len(), modulation.len())?;
    let output = birefnet_deform::deformable_sample(feat, loc, modulation, &shapes);
    blobs.insert(step.outputs[0].clone(), Blob::Owned(output));
    // Release inputs whose final consumer has run.
    for id in &step.inputs {
        if id == GRAPH_INPUT {
            continue;
        }
        let left = consumers
            .get_mut(id.as_str())
            .ok_or_else(|| anyhow::anyhow!("birefnet chain: missing consumer count for '{id}'"))?;
        anyhow::ensure!(*left > 0, "birefnet chain: consumer underflow for '{id}'");
        *left -= 1;
        if *left == 0 {
            blobs.remove(id.as_str());
        }
    }
    Ok(())
}

/// Bytes of a boundary blob that an earlier step produced.
fn blob_bytes<'a>(
    blobs: &'a HashMap<String, Blob<'a>>,
    id: &str,
    step_index: usize,
    name: &str,
) -> Result<&'a [u8]> {
    blobs.get(id).map(Blob::as_bytes).ok_or_else(|| {
        anyhow::anyhow!(
            "birefnet chain: step {} ({name}) input '{id}' was not produced",
            step_index + 1
        )
    })
}

/// Feed one model invocation, then publish its outputs as owned or borrowed
/// blobs strictly according to `own_outputs`.
fn step_io<'a>(
    step_index: usize,
    step: &ChainStep,
    loaded: &'a LoadedModel,
    blobs: &mut HashMap<String, Blob<'a>>,
    consumers: &mut HashMap<String, usize>,
) -> Result<()> {
    let model = &loaded.model;
    let name = &loaded.file;
    for (input_index, id) in step.inputs.iter().enumerate() {
        let info = model.input_info(input_index).ok_or_else(|| {
            anyhow::anyhow!(
                "birefnet chain: step {} ({name}) has no input info {input_index}",
                step_index + 1
            )
        })?;
        let bytes = blobs.get(id.as_str()).map(Blob::as_bytes).ok_or_else(|| {
            anyhow::anyhow!(
                "birefnet chain: step {} ({name}) input '{id}' was not produced",
                step_index + 1
            )
        })?;
        anyhow::ensure!(
            bytes.len() == info.byte_size,
            "birefnet chain: step {} ({name}) input '{id}' is {} bytes, model expects {}",
            step_index + 1,
            bytes.len(),
            info.byte_size
        );
        model.write_input_bytes(input_index, bytes).map_err(|e| {
            anyhow::anyhow!(
                "birefnet chain: step {} ({name}) failed to write input '{id}': {e}",
                step_index + 1
            )
        })?;
    }

    model.run().map_err(|e| {
        anyhow::anyhow!(
            "birefnet chain: step {} ({name}) failed to run: {e}",
            step_index + 1
        )
    })?;

    for (output_index, id) in step.outputs.iter().enumerate() {
        let info = model.output_info(output_index).ok_or_else(|| {
            anyhow::anyhow!(
                "birefnet chain: step {} ({name}) has no output info {output_index}",
                step_index + 1
            )
        })?;
        let blob = if step.own_outputs[output_index] {
            // This model runs again before every consumer has executed.
            Blob::Owned(model.read_output_bytes(output_index).map_err(|e| {
                anyhow::anyhow!(
                    "birefnet chain: step {} ({name}) failed to copy output '{id}': {e}",
                    step_index + 1
                )
            })?)
        } else {
            // The borrow is tied to `loaded`, hence to `&self`, and can remain
            // in `blobs` across later steps. `own_outputs == false` proves that
            // no later run of this model occurs before the last consumer.
            let bytes = model.output_bytes(output_index).map_err(|e| {
                anyhow::anyhow!(
                    "birefnet chain: step {} ({name}) failed to borrow output '{id}': {e}",
                    step_index + 1
                )
            })?;
            Blob::Borrowed(bytes)
        };
        anyhow::ensure!(
            blob.as_bytes().len() == info.byte_size,
            "birefnet chain: step {} ({name}) output '{id}' is {} bytes, model declares {}",
            step_index + 1,
            blob.as_bytes().len(),
            info.byte_size
        );
        blobs.insert(id.clone(), blob);
    }

    // Release only boundary blobs whose final consumer has run. The graph
    // input is intentionally retained, just as in the C runner.
    for id in &step.inputs {
        if id == GRAPH_INPUT {
            continue;
        }
        let left = consumers
            .get_mut(id.as_str())
            .ok_or_else(|| anyhow::anyhow!("birefnet chain: missing consumer count for '{id}'"))?;
        anyhow::ensure!(*left > 0, "birefnet chain: consumer underflow for '{id}'");
        *left -= 1;
        if *left == 0 {
            blobs.remove(id.as_str());
        }
    }
    Ok(())
}

fn finish_output(blobs: &mut HashMap<String, Blob<'_>>) -> Result<Vec<f32>> {
    let output = blobs
        .remove(GRAPH_OUTPUT)
        .ok_or_else(|| anyhow::anyhow!("birefnet chain: no 'final' output was produced"))?;
    let bytes = output.as_bytes();
    anyhow::ensure!(
        bytes.len() % std::mem::size_of::<f32>() == 0,
        "birefnet chain: final output is {} bytes, not a whole f32 sequence",
        bytes.len()
    );

    let mut values = Vec::with_capacity(bytes.len() / std::mem::size_of::<f32>());
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        anyhow::ensure!(
            value.is_finite(),
            "birefnet chain: final output value {index} is NaN/Inf ({value})"
        );
        values.push(value);
    }
    Ok(values)
}

fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}
