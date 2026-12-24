//! Shared TRELLIS.2 inference. Applications own GPU selection, desktop headroom,
//! background removal, and output publication.

use crate::{
    attention::{self, AttentionShape},
    dino_encoder::DinoEncoder,
    gpu::Vulkan,
    input, mesh,
    q4::Matrix,
    ss_decoder::SparseStructureDecoder,
    structure_flow::{Flow, Stage, denormalize_shape, structure_coords},
};
use crate::{
    trellis_gpu_attention::{Attention, KvCache},
    trellis_gpu_weights::{self, Projector, Weights, structure},
    trellis_shape_decoder::{ConvDevice, ShapeDecoder},
};
use std::{
    cell::{Cell, RefCell},
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// GGUF checkpoints, in stage order (the last is cascade-only).
pub const CHECKPOINTS: [&str; 6] = [
    "dinov3.gguf",
    "ss_flow.gguf",
    "ss_dec.gguf",
    "shape_flow_512.gguf",
    "shape_dec.gguf",
    "shape_flow_1024.gguf",
];
use CHECKPOINTS as MODELS;

const CASCADE_TOKEN_LIMIT: usize = 49_152;
// The Vulkan attention API stores each token axis in 16 bits.
pub(crate) const MAX_ATTENTION_TOKENS: usize = u16::MAX as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    R512,
    R1024,
    R1536,
    R2048,
}
impl Resolution {
    pub const fn side(self) -> u32 {
        match self {
            Self::R512 => 512,
            Self::R1024 => 1024,
            Self::R1536 => 1536,
            Self::R2048 => 2048,
        }
    }
    pub const fn cascade(self) -> bool {
        !matches!(self, Self::R512)
    }
}

/// Per-job options. The nonzero GPU budget limits planned allocations, not driver VRAM usage.
pub struct Options<'a> {
    pub resolution: Resolution,
    pub seed: u32,
    pub steps: usize,
    pub gpu: Option<&'a Vulkan>,
    pub vram_bytes: usize,
}

pub struct Generated {
    pub mesh: mesh::Mesh,
    /// Actual mesh grid side, which can be lower than the requested cascade tier.
    pub resolution: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    EncodeCoarse,
    SampleStructure,
    DecodeStructure,
    SampleCoarse,
    Subdivide,
    EncodeFine,
    SampleFine,
    DecodeShape,
    Mesh,
}

const PARAM_BYTES: usize = 4 * size_of::<u32>();
// Logical buffer sizes exclude Vulkan allocation blocks, transient uploads
// and driver bookkeeping. The 8 GiB hardware probe exceeded a 256 MiB margin.
fn compute_budget(bytes: usize) -> usize {
    let headroom = (256 << 20) + (bytes.saturating_sub(1 << 30) / 4).min(512 << 20);
    bytes.saturating_sub(headroom)
}
// Preserve room for a typical full projection/attention dispatch; larger
// requests are batched according to the actual remaining byte budget.
const MAX_FLOW_WORKSPACE: usize = 384 << 20;

fn flow_resident_limit(compute_bytes: usize) -> usize {
    compute_bytes - (compute_bytes / 16).min(MAX_FLOW_WORKSPACE)
}
// Pinned TRELLIS Flow runs 30 blocks per forward pass with a self- and
// cross-attention call in each. These callbacks let us observe real work
// without restarting Flow (its conditioning and GPU caches must stay live).
const STRUCTURE_ATTENTION_PER_PASS: usize = 30 * 2;

fn structure_attention_total(steps: usize) -> usize {
    let mut passes = 0;
    // Run the same guidance schedule on an empty latent to count both positive
    // and negative forwards. No model or tensors are involved in this count.
    let Ok(()) = Stage::Structure
        .sampler(steps)
        .sample(&mut [], |_, _, _, _| {
            passes += 1;
            Ok::<_, std::convert::Infallible>(())
        });
    passes * STRUCTURE_ATTENTION_PER_PASS
}

fn structure_percent(completed: usize, total: usize) -> u8 {
    // The final projections and Euler update still have to finish.
    (completed.saturating_mul(100) / total.max(1)).min(99) as u8
}
struct Compute<'a> {
    gpu: Option<&'a Vulkan>,
    projector: Option<Projector>,
    steps: usize,
    bytes: usize,
    cancel: &'a AtomicBool,
}

fn check_cancel(cancel: &AtomicBool) -> io::Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(io::Error::other("TRELLIS.2 generation cancelled."));
    }
    Ok(())
}

// Includes the packed weight upload (padded to four bytes), the parameter
// buffer, one input, one output and one output-sized readback.
fn projection_rows(bytes: usize, matrix: &Matrix<'_>) -> usize {
    let fixed = matrix.bytes().len().next_multiple_of(4) + PARAM_BYTES;
    let per_row = (matrix.inputs() + 2 * matrix.outputs()) * size_of::<f32>();
    bytes.saturating_sub(fixed) / per_row
}

fn attention_bytes(q: usize, k: usize, v: usize) -> usize {
    // Q, K, V, output, readback and four u32 parameters.
    q.saturating_mul(3)
        .saturating_add(k)
        .saturating_add(v)
        .saturating_mul(size_of::<f32>())
        .saturating_add(PARAM_BYTES)
}

impl Compute<'_> {
    fn resident_limit(&self) -> usize {
        flow_resident_limit(self.bytes)
    }

    fn stage_structure(&self, checkpoint: &Path) -> io::Result<Weights> {
        let mut weights = Weights::default();
        let reserved = structure::reserve().saturating_sub(self.bytes - self.resident_limit());
        self.stage_flow(checkpoint, &mut weights, reserved)?;
        Ok(weights)
    }

    fn stage_flow(
        &self,
        checkpoint: &Path,
        weights: &mut Weights,
        other_resident: usize,
    ) -> io::Result<()> {
        check_cancel(self.cancel)?;
        if let Some(projector) = &self.projector {
            let limit = self.resident_limit().saturating_sub(other_resident);
            let before = weights.bytes();
            if let Err(err) =
                projector.stage_flow(checkpoint, weights, limit, || check_cancel(self.cancel))
            {
                check_cancel(self.cancel)?;
                eprintln!("TRELLIS staging {} fell back: {err}", checkpoint.display());
            }
            if weights.bytes() > before {
                eprintln!(
                    "TRELLIS staged {} checkpoint bytes for {} ({} total resident, {} for compute)",
                    weights.bytes() - before,
                    checkpoint.display(),
                    other_resident + weights.bytes(),
                    self.bytes,
                );
            }
        }
        Ok(())
    }

    fn sample_project(
        &self,
        weights: &mut Weights,
        kv_bytes: usize,
        matrix: &Matrix<'_>,
        x: &[f32],
    ) -> io::Result<Vec<f32>> {
        check_cancel(self.cancel)?;
        // Timestep projections in the pinned flow have one row and borrow
        // temporary checkpoint buffers. Never cache them by address.
        if let Some(projector) = self
            .projector
            .as_ref()
            .filter(|_| x.len() > matrix.inputs())
        {
            match projector.project(
                matrix,
                x,
                weights,
                self.bytes.saturating_sub(kv_bytes),
                self.resident_limit().saturating_sub(kv_bytes),
                || check_cancel(self.cancel),
            ) {
                Ok(output) => return Ok(output),
                Err(err) => {
                    check_cancel(self.cancel)?;
                    weights.report_fallback(&err);
                }
            }
        }
        self.project_with_budget(
            matrix,
            x,
            self.bytes.saturating_sub(weights.bytes() + kv_bytes),
        )
    }

    fn sample_flow(
        &self,
        flow: &mut Flow,
        stage: Stage,
        latent: &mut [f32],
        coords: &[[i32; 3]],
        features: &[f32],
        weights: Weights,
        next_stage_bytes: usize,
        report_structure_percent: Option<&dyn Fn(u8)>,
    ) -> io::Result<()> {
        let weights = RefCell::new(weights);
        let kv = RefCell::new(KvCache::default());
        let attention = self.projector.as_ref().and_then(|p| {
            Attention::new(p.device())
                .map_err(|err| {
                    eprintln!("TRELLIS resident attention unavailable: {err}");
                })
                .ok()
        });
        let budget = self.bytes.saturating_sub(next_stage_bytes);
        let resident_limit = self.resident_limit().saturating_sub(next_stage_bytes);
        let peak_resident = Cell::new(weights.borrow().bytes() + next_stage_bytes);
        let mut attention_error = false;
        let total = report_structure_percent.map_or(0, |_| structure_attention_total(self.steps));
        let mut completed = 0;
        let mut percent = 0;
        let profile = std::env::var_os("TRELLIS_PROFILE").is_some();
        let started = Instant::now();
        let projection_time = Cell::new(Duration::ZERO);
        let mut self_attention_time = Duration::ZERO;
        let mut cross_attention_time = Duration::ZERO;
        let result = flow.sample(
            latent,
            coords,
            features,
            &stage.sampler(self.steps),
            |m, x| {
                let start = profile.then(Instant::now);
                let mut weights = weights.borrow_mut();
                let kv_bytes = kv.borrow().bytes();
                let output = self.sample_project(&mut weights, kv_bytes + next_stage_bytes, m, x);
                if let Some(start) = start {
                    projection_time.set(projection_time.get() + start.elapsed());
                }
                peak_resident.set(peak_resident.get().max(weights.bytes() + kv_bytes + next_stage_bytes));
                output
            },
            |shape, q, k, v| {
                let start = profile.then(Instant::now);
                let cross = shape.query_tokens != shape.key_tokens;
                let result = (|| {
                    check_cancel(self.cancel)?;
                    let mut kv = kv.borrow_mut();
                    let weights = weights.borrow().bytes();
                    // Unequal lengths imply cross-attention in the pinned flow.
                    // Its immutable K/V allocations live through all sampling steps.
                    if let Some((attention, p)) = attention
                        .as_ref()
                        .zip(self.projector.as_ref())
                        .filter(|_| cross)
                    {
                        let key = (k.as_ptr() as usize, v.as_ptr() as usize);
                        match attention.run(
                            p.device(), p.queue(), &mut kv, Some(key), shape, q, k, v,
                            budget, resident_limit.saturating_sub(weights), weights,
                        ) {
                            Ok(value) => {
                                peak_resident.set(peak_resident.get().max(weights + kv.bytes() + next_stage_bytes));
                                return Ok(value);
                            }
                            Err(err) if !attention_error => {
                                attention_error = true;
                                eprintln!("TRELLIS resident attention fell back: {err}");
                            }
                            Err(_) => {}
                        }
                    }
                    self.attention_with_budget(
                        budget.saturating_sub(weights + kv.bytes()), shape, q, k, v,
                    )
                })();
                if let Some(start) = start {
                    if cross {
                        cross_attention_time += start.elapsed();
                    } else {
                        self_attention_time += start.elapsed();
                    }
                }
                if let (Some(report), true) = (report_structure_percent, result.is_ok()) {
                    completed += 1;
                    let next = structure_percent(completed, total);
                    if next > percent {
                        percent = next;
                        if profile {
                            let wall = started.elapsed();
                            let projection = projection_time.get();
                            let host = wall.saturating_sub(
                                projection + self_attention_time + cross_attention_time,
                            );
                            eprintln!(
                                "TRELLIS structure {percent}%: wall {wall:.2?}, projection {projection:.2?}, self-attention {self_attention_time:.2?}, cross-attention {cross_attention_time:.2?}, other {host:.2?}",
                            );
                        }
                        report(percent);
                    }
                }
                result
            },
        );
        let label = match stage {
            Stage::Structure => "structure",
            Stage::Shape => "shape",
        };
        weights.borrow().report(label);
        eprintln!(
            "TRELLIS {label}: peak {} resident bytes (including {} staged for next flow, budget {})",
            peak_resident.get(),
            next_stage_bytes,
            self.bytes,
        );
        result
    }

    fn project(&self, matrix: &Matrix<'_>, x: &[f32]) -> io::Result<Vec<f32>> {
        self.project_with_budget(matrix, x, self.bytes)
    }

    fn project_with_budget(
        &self,
        matrix: &Matrix<'_>,
        x: &[f32],
        bytes: usize,
    ) -> io::Result<Vec<f32>> {
        check_cancel(self.cancel)?;
        let batch = matrix.batch_size(x)?;
        let rows = projection_rows(bytes, matrix).min(batch);
        if let Some(gpu) = self.gpu.as_ref().filter(|_| rows != 0) {
            if rows == batch {
                return gpu.project(matrix, x).or_else(|_| matrix.project(x));
            }
            let mut output = Vec::new();
            for chunk in x.chunks(rows * matrix.inputs()) {
                check_cancel(self.cancel)?;
                output.extend(
                    gpu.project(matrix, chunk)
                        .or_else(|_| matrix.project(chunk))?,
                );
            }
            return Ok(output);
        }

        // Also chunk the CPU fallback so cancellation is checked on large batches.
        let mut output = Vec::new();
        for chunk in x.chunks(16 * matrix.inputs()) {
            check_cancel(self.cancel)?;
            output.extend(matrix.project(chunk)?);
        }
        Ok(output)
    }

    fn attention_with_budget(
        &self,
        budget: usize,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        check_cancel(self.cancel)?;
        batched_attention(budget, shape, q, k, v, |bytes, shape, q, k, v| {
            check_cancel(self.cancel)?;
            if let Some(gpu) = self.gpu.as_ref().filter(|_| bytes <= budget) {
                return gpu
                    .attention(shape, q, k, v)
                    .or_else(|_| attention::reference(shape, q, k, v));
            }
            attention::reference(shape, q, k, v)
        })
    }
}

// Every query sees the full set of keys and values for its head, so
// splitting by head or query does not change the attention window.
fn batched_attention(
    budget: usize,
    shape: AttentionShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    mut dispatch: impl FnMut(usize, AttentionShape, &[f32], &[f32], &[f32]) -> io::Result<Vec<f32>>,
) -> io::Result<Vec<f32>> {
    let bytes = attention_bytes(q.len(), k.len(), v.len());
    let q_head = shape.query_tokens.saturating_mul(shape.channels);
    let kv_head = shape.key_tokens.saturating_mul(shape.channels);
    if bytes <= budget
        || q_head == 0
        || kv_head == 0
        || shape.heads == 0
        || q_head.checked_mul(shape.heads) != Some(q.len())
        || kv_head.checked_mul(shape.heads) != Some(k.len())
        || k.len() != v.len()
    {
        return dispatch(bytes, shape, q, k, v);
    }
    let mut result = Vec::with_capacity(q.len());
    let head_bytes = attention_bytes(q_head, kv_head, kv_head) - PARAM_BYTES;
    let heads_per_dispatch = budget.saturating_sub(PARAM_BYTES) / head_bytes;
    if heads_per_dispatch > 0 {
        for first in (0..shape.heads).step_by(heads_per_dispatch) {
            let end = first.saturating_add(heads_per_dispatch).min(shape.heads);
            let q = &q[first * q_head..end * q_head];
            let k = &k[first * kv_head..end * kv_head];
            let v = &v[first * kv_head..end * kv_head];
            let subshape = AttentionShape {
                heads: end - first,
                ..shape
            };
            result.extend(dispatch(
                attention_bytes(q.len(), k.len(), v.len()),
                subshape,
                q,
                k,
                v,
            )?);
        }
    } else {
        let per_query = attention_bytes(shape.channels, 0, 0) - PARAM_BYTES;
        let rows = budget.saturating_sub(attention_bytes(0, kv_head, kv_head)) / per_query;
        // If even one query exceeds the limit, dispatch short chunks to CPU.
        let rows = if rows == 0 { 16 } else { rows };
        for (head, q) in q.chunks_exact(q_head).enumerate() {
            let k = &k[head * kv_head..(head + 1) * kv_head];
            let v = &v[head * kv_head..(head + 1) * kv_head];
            for q in q.chunks(rows.min(shape.query_tokens) * shape.channels) {
                let subshape = AttentionShape {
                    heads: 1,
                    query_tokens: q.len() / shape.channels,
                    ..shape
                };
                result.extend(dispatch(
                    attention_bytes(q.len(), k.len(), v.len()),
                    subshape,
                    q,
                    k,
                    v,
                )?);
            }
        }
    }
    Ok(result)
}

fn image_features(
    models: &Path,
    image: &image::RgbImage,
    side: u32,
    compute: &Compute<'_>,
    other_resident: usize,
) -> io::Result<Vec<f32>> {
    let image = input::normalize(image, side).map_err(io::Error::other)?;
    let budget = compute.bytes.saturating_sub(other_resident);
    let features = DinoEncoder::load(models.join(MODELS[0]))
        .map_err(io::Error::other)?
        .forward(
            &image,
            |m, x| compute.project_with_budget(m, x, budget),
            |q, k, v, heads, tokens, channels| {
                let shape = AttentionShape {
                    heads,
                    query_tokens: tokens,
                    key_tokens: tokens,
                    channels,
                };
                compute.attention_with_budget(budget, shape, q, k, v)
            },
        )
        .map_err(io::Error::other)?
        .flatten_all()
        .and_then(|tensor| tensor.to_vec1::<f32>())
        .map_err(io::Error::other)?;
    if !features.iter().all(|x| x.is_finite()) {
        return Err(io::Error::other(
            "TRELLIS.2 produced a non-finite image embedding.",
        ));
    }
    Ok(features)
}

#[allow(clippy::too_many_arguments)]
fn sample_shape(
    checkpoint: PathBuf,
    coords: &[[i32; 3]],
    features: &[f32],
    seed: u32,
    compute: &Compute<'_>,
    weights: Weights,
    next_stage_bytes: usize,
) -> io::Result<Vec<f32>> {
    let mut latent = crate::seeded_shape_noise(seed, coords.len() * Stage::Shape.channels());
    let resident = compute.projector.as_ref().is_some_and(|projector| {
        let start = std::time::Instant::now();
        match structure::sample(
            projector,
            &weights,
            &checkpoint,
            compute.bytes.saturating_sub(next_stage_bytes),
            Stage::Shape.channels(),
            &mut latent,
            coords,
            features,
            &Stage::Shape.sampler(compute.steps),
            || check_cancel(compute.cancel),
            || {},
        ) {
            Ok(()) => {
                eprintln!(
                    "TRELLIS resident shape sample in {:.2}s",
                    start.elapsed().as_secs_f64()
                );
                true
            }
            Err(err) => {
                eprintln!("TRELLIS resident shape sampler fell back: {err}");
                false
            }
        }
    });
    if !resident {
        check_cancel(compute.cancel)?;
        let mut flow = Flow::load(checkpoint, Stage::Shape)?;
        compute.sample_flow(
            &mut flow,
            Stage::Shape,
            &mut latent,
            coords,
            features,
            weights,
            next_stage_bytes,
            None,
        )?;
    }
    denormalize_shape(&mut latent)?;
    Ok(latent)
}

fn cascade_grid(
    coords: &[[i32; 3]],
    target: u32,
    token_limit: usize,
    cancel: &AtomicBool,
) -> io::Result<(u32, Vec<[i32; 3]>)> {
    // Upstream uses each subdivided voxel's center and quantizes it to the
    // target latent grid (one latent cell per 16 output voxels).
    let steps = target
        .checked_sub(1024)
        .ok_or_else(|| io::Error::other("Invalid TRELLIS.2 cascade resolution."))?
        / 128;
    for step in (0..=steps).rev() {
        let side = 1024 + step * 128;
        check_cancel(cancel)?;
        let cells = (side / 16) as i32;
        let mut unique: Vec<_> = coords
            .iter()
            .map(|coord| coord.map(|axis| ((2 * axis + 1) * cells) / 1024))
            .collect();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() < token_limit || side == 1024 {
            if unique.len() > MAX_ATTENTION_TOKENS {
                return Err(io::Error::other(format!(
                    "TRELLIS.2 found {} shape cells at 1024, above the attention limit of {MAX_ATTENTION_TOKENS}. Try the 512 preset or a simpler reference.",
                    unique.len()
                )));
            }
            return Ok((side, unique));
        }
    }
    Err(io::Error::other("Invalid TRELLIS.2 cascade resolution."))
}
/// Generate geometry from an RGBA reference whose background is already masked.
pub fn generate(
    models: &Path,
    image: &image::RgbaImage,
    options: Options<'_>,
    cancel: &AtomicBool,
    progress: impl FnMut(Phase, &str, Option<u8>),
) -> io::Result<Generated> {
    check_cancel(cancel)?;
    let image = input::crop_masked(image)?;
    generate_cropped(models, &image, options, cancel, progress)
}

/// Generate geometry from an already cropped RGB reference.
pub fn generate_cropped(
    models: &Path,
    image: &image::RgbImage,
    options: Options<'_>,
    cancel: &AtomicBool,
    mut progress: impl FnMut(Phase, &str, Option<u8>),
) -> io::Result<Generated> {
    let Options {
        resolution,
        seed,
        steps,
        gpu,
        vram_bytes,
    } = options;
    if steps == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "TRELLIS.2 requires at least one sampling step",
        ));
    }
    check_cancel(cancel)?;
    let gpu = gpu.filter(|_| vram_bytes > 0);
    let compute = Compute {
        gpu,
        projector: trellis_gpu_weights::open(gpu),
        bytes: compute_budget(if gpu.is_some() { vram_bytes } else { 0 }),
        steps,
        cancel,
    };
    let progress = RefCell::new(&mut progress);
    let stage = |phase, name: &str| {
        check_cancel(cancel)?;
        (progress.borrow_mut())(phase, name, None);
        Ok::<_, io::Error>(())
    };
    stage(Phase::EncodeCoarse, "Encoding image at 512")?;
    let features = image_features(models, &image, 512, &compute, 0)?;

    stage(Phase::SampleStructure, "Preparing structure sampler")?;
    let structure_checkpoint = models.join(MODELS[1]);
    let coarse_checkpoint = models.join(MODELS[3]);
    let fine_checkpoint = models.join(MODELS[5]);
    // Preloading doesn't overlap compute, and 512 never uses the fine checkpoint.
    let structure_weights = compute.stage_structure(&structure_checkpoint)?;
    let coords = {
        let coords = structure_coords();
        let mut latent = crate::seeded_noise(seed, coords.len() * Stage::Structure.channels());
        let report = |percent| {
            (progress.borrow_mut())(Phase::SampleStructure, "Sampling structure", Some(percent))
        };
        report(0);
        let mut percent = 0;
        let resident = compute.projector.as_ref().is_some_and(|projector| {
            let mut trial = latent.clone();
            let mut completed = 0;
            match structure::sample(
                projector,
                &structure_weights,
                &structure_checkpoint,
                compute.bytes,
                Stage::Structure.channels(),
                &mut trial,
                &coords,
                &features,
                &Stage::Structure.sampler(steps),
                || check_cancel(cancel),
                || {
                    completed += 2;
                    let next = structure_percent(completed, structure_attention_total(steps));
                    if next > percent {
                        percent = next;
                        report(percent);
                    }
                },
            ) {
                Ok(()) => {
                    latent = trial;
                    true
                }
                Err(err) => {
                    eprintln!("TRELLIS resident structure fell back: {err}");
                    false
                }
            }
        });
        if !resident {
            check_cancel(cancel)?;
            let mut flow = Flow::load(structure_checkpoint, Stage::Structure)?;
            compute.sample_flow(
                &mut flow,
                Stage::Structure,
                &mut latent,
                &coords,
                &features,
                structure_weights,
                0,
                Some(&|next| {
                    if next > percent {
                        report(next);
                    }
                }),
            )?;
        } else {
            drop(structure_weights);
        }
        report(100);
        stage(Phase::DecodeStructure, "Decoding structure")?;
        let checkpoint = models.join(MODELS[2]);
        let decoded = compute.projector.as_ref().and_then(|gpu| {
            let start = std::time::Instant::now();
            match super::trellis_structure_decoder::logits(
                &checkpoint,
                &latent,
                gpu,
                compute.bytes,
                &|| check_cancel(cancel),
            ) {
                Ok(logits) => {
                    eprintln!(
                        "TRELLIS Vulkan structure decode in {:.2}s",
                        start.elapsed().as_secs_f64()
                    );
                    Some(logits)
                }
                Err(err) => {
                    eprintln!("TRELLIS Vulkan structure decoder fell back: {err}");
                    None
                }
            }
        });
        if let Some(logits) = decoded {
            crate::ss_decoder::active_coords(&logits)?
        } else {
            check_cancel(cancel)?;
            SparseStructureDecoder::load(checkpoint)?.decode(&latent)?
        }
    };
    if coords.is_empty() {
        return Err(io::Error::other("TRELLIS.2 produced an empty structure."));
    }

    stage(Phase::SampleCoarse, "Sampling shape at 512")?;
    let mut coarse_weights = Weights::default();
    compute.stage_flow(&coarse_checkpoint, &mut coarse_weights, 0)?;
    let latent = sample_shape(
        coarse_checkpoint,
        &coords,
        &features,
        seed,
        &compute,
        coarse_weights,
        0,
    )?;
    drop(features);
    let mut decoder = ShapeDecoder::load(models.join(MODELS[4]))?;
    let cancel_decode = || check_cancel(cancel);
    let decode_device = |budget| ConvDevice {
        gpu: compute.projector.as_ref(),
        budget,
        cancel: &cancel_decode,
    };
    let (side, coords, latent) = if resolution.cascade() {
        stage(Phase::Subdivide, "Subdividing the coarse shape")?;
        let budget = compute.bytes;
        let fine = decoder.upsample(&latent, &coords, &decode_device(budget), |m, x| {
            compute.project_with_budget(m, x, budget)
        })?;
        drop(latent);
        let (side, coords) = cascade_grid(&fine, resolution.side(), CASCADE_TOKEN_LIMIT, cancel)?;
        drop(fine);
        stage(Phase::EncodeFine, "Encoding image at 1024")?;
        let features = image_features(models, &image, 1024, &compute, 0)?;
        let requested = resolution.side();
        let message = if side == requested {
            format!("Sampling shape at {side}")
        } else {
            format!("Sampling shape at {side} (reduced from {requested} to fit the token budget)")
        };
        stage(Phase::SampleFine, &message)?;
        let mut fine_weights = Weights::default();
        compute.stage_flow(&fine_checkpoint, &mut fine_weights, 0)?;
        let latent = sample_shape(
            fine_checkpoint,
            &coords,
            &features,
            seed.wrapping_add(1),
            &compute,
            fine_weights,
            0,
        )?;
        (side, coords, latent)
    } else {
        (512, coords, latent)
    };
    stage(Phase::DecodeShape, &format!("Decoding shape at {side}"))?;
    let decoded = decoder.decode(
        &latent,
        &coords,
        side,
        &decode_device(compute.bytes),
        |m, x| compute.project(m, x),
    )?;
    drop(compute);

    stage(Phase::Mesh, "Building the mesh and closing small holes")?;
    let mut mesh = mesh::dual_grid_to_mesh(&decoded.coords, &decoded.feats7, side)?;
    drop(decoded);
    crate::generation_mesh::close_pinholes(&mut mesh.vertices, &mut mesh.triangles);
    check_cancel(cancel)?;
    Ok(Generated {
        mesh,
        resolution: side,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const STEPS: usize = 12;

    #[test]
    fn workspace_scales_down_without_a_residency_cliff() {
        let mut previous = 0;
        for mib in 0usize..=64 * 1024 {
            let cap = mib << 20;
            let compute = compute_budget(cap);
            let resident = flow_resident_limit(compute);
            assert!(resident >= previous);
            assert!(resident <= compute);
            previous = resident;
        }
        let one_gib = compute_budget(1 << 30);
        assert_eq!(one_gib - flow_resident_limit(one_gib), 48 << 20);
        let sixteen_gib = compute_budget(16 << 30);
        assert_eq!(
            sixteen_gib - flow_resident_limit(sixteen_gib),
            MAX_FLOW_WORKSPACE
        );
    }

    #[test]
    fn cascade_quantizes_voxel_centers_and_sorts_unique_latent_cells() {
        let cancel = AtomicBool::new(false);
        let coords = [[511, 511, 511], [0, 5, 8], [0, 0, 0], [0, 0, 0]];
        assert_eq!(
            cascade_grid(&coords, 1536, 10, &cancel).unwrap(),
            (1536, vec![[0, 0, 0], [0, 1, 1], [95, 95, 95]])
        );
        assert_eq!(
            cascade_grid(&coords, 1024, 10, &cancel).unwrap(),
            (1024, vec![[0, 0, 0], [0, 0, 1], [63, 63, 63]])
        );
    }

    #[test]
    fn cascade_steps_down_under_token_pressure_and_keeps_its_floor() {
        let cancel = AtomicBool::new(false);
        let coords = [[0, 0, 0], [5, 0, 0]];
        assert_eq!(
            cascade_grid(&coords, 1536, 2, &cancel).unwrap(),
            (1408, vec![[0, 0, 0]])
        );
        assert_eq!(
            cascade_grid(&coords, 1536, 1, &cancel).unwrap(),
            (1024, vec![[0, 0, 0]])
        );
        cancel.store(true, Ordering::Relaxed);
        assert!(cascade_grid(&coords, 1536, 2, &cancel).is_err());
    }

    #[test]
    fn cascade_rejects_more_cells_than_attention_can_address_at_1024() {
        let coords: Vec<_> = (0..65_536)
            .map(|i| [i % 64 * 8, i / 64 % 64 * 8, i / (64 * 64) * 8])
            .collect();
        let err =
            cascade_grid(&coords, 1024, CASCADE_TOKEN_LIMIT, &AtomicBool::new(false)).unwrap_err();
        assert!(err.to_string().contains("attention limit"));
    }

    #[test]
    fn cascade_2048_uses_the_full_latent_grid() {
        let resolution = Resolution::R2048;
        assert!(resolution.cascade());
        let coords = [[511; 3], [0, 3, 4], [0; 3], [0; 3]];
        assert_eq!(
            cascade_grid(
                &coords,
                resolution.side(),
                CASCADE_TOKEN_LIMIT,
                &AtomicBool::new(false),
            )
            .unwrap(),
            (2048, vec![[0; 3], [0, 0, 1], [127; 3]])
        );
    }

    #[test]
    fn cascade_2048_falls_back_at_the_soft_token_limit() {
        let coords: Vec<_> = (0..CASCADE_TOKEN_LIMIT as i32)
            .map(|i| [i % 128 * 4, i / 128 % 128 * 4, i / (128 * 128) * 4])
            .collect();
        let target = Resolution::R2048.side();
        let cancel = AtomicBool::new(false);
        let (side, cells) = cascade_grid(
            &coords[..coords.len() - 1],
            target,
            CASCADE_TOKEN_LIMIT,
            &cancel,
        )
        .unwrap();
        assert_eq!(side, 2048);
        assert_eq!(cells.len(), CASCADE_TOKEN_LIMIT - 1);
        let (side, cells) = cascade_grid(&coords, target, CASCADE_TOKEN_LIMIT, &cancel).unwrap();
        assert_eq!(side, 1920);
        assert!(cells.len() < CASCADE_TOKEN_LIMIT);
    }

    #[test]
    fn cascade_2048_floor_preserves_cells_up_to_the_hard_attention_limit() {
        let coords: Vec<_> = (0..=MAX_ATTENTION_TOKENS as i32)
            .map(|i| [i % 64 * 8, i / 64 % 64 * 8, i / (64 * 64) * 8])
            .collect();
        let target = Resolution::R2048.side();
        let cancel = AtomicBool::new(false);
        let (side, cells) = cascade_grid(
            &coords[..MAX_ATTENTION_TOKENS],
            target,
            CASCADE_TOKEN_LIMIT,
            &cancel,
        )
        .unwrap();
        assert_eq!(side, 1024);
        assert_eq!(cells.len(), MAX_ATTENTION_TOKENS);
        let err = cascade_grid(&coords, target, CASCADE_TOKEN_LIMIT, &cancel).unwrap_err();
        assert!(err.to_string().contains("attention limit"));
    }

    #[test]
    fn projection_budget_counts_padding_parameters_and_readback() {
        let weight = [0; 18];
        let matrix = Matrix::new(&weight, 32, 1).unwrap();
        assert_eq!(projection_rows(171, &matrix), 0);
        assert_eq!(projection_rows(172, &matrix), 1);
        assert_eq!(projection_rows(308, &matrix), 2);
    }

    #[test]
    fn attention_budget_counts_all_buffers() {
        assert_eq!(attention_bytes(128, 64, 64), 2064);
        assert_eq!(attention_bytes(usize::MAX, 1, 1), usize::MAX);
    }

    #[test]
    fn attention_batches_preserve_full_context_and_order() {
        let shape = AttentionShape {
            heads: 3,
            query_tokens: 5,
            key_tokens: 3,
            channels: 4,
        };
        let data: Vec<_> = (0..60).map(|i| (i as f32 / 14.0).sin()).collect();
        let (q, k, v) = (&data[..], &data[..36], &data[17..53]);
        let reference = attention::reference(shape, q, k, v).unwrap();
        let mut calls = 0;
        for budget in [attention_bytes(40, 24, 24), attention_bytes(8, 12, 12)] {
            let result = batched_attention(budget, shape, q, k, v, |bytes, s, q, k, v| {
                calls += 1;
                assert!(bytes <= budget);
                attention::reference(s, q, k, v)
            })
            .unwrap();
            assert_eq!(result, reference);
        }
        assert_eq!(calls, 11);
    }

    #[test]
    fn structure_progress_counts_guided_passes_and_reserves_completion() {
        let work = structure_attention_total(STEPS);
        assert!(work > STEPS * STRUCTURE_ATTENTION_PER_PASS);
        assert!(work <= 2 * STEPS * STRUCTURE_ATTENTION_PER_PASS);
        assert_eq!(work % STRUCTURE_ATTENTION_PER_PASS, 0);
        assert_eq!(structure_percent(0, work), 0);
        assert_eq!(structure_percent(work / 2, work), 50);
        assert_eq!(structure_percent(work, work), 99);
        assert_eq!(structure_percent(work + 1, work), 99);
    }

    #[test]
    fn cpu_budget_preserves_projection_and_honors_cancellation() {
        let weights = [0; 18];
        let matrix = Matrix::new(&weights, 32, 1).unwrap();
        let input = vec![1.0; 32 * 19];
        let cancel = AtomicBool::new(false);
        let compute = Compute {
            gpu: None,
            steps: STEPS,
            projector: None,
            bytes: 0,
            cancel: &cancel,
        };
        assert_eq!(
            compute.project(&matrix, &input).unwrap(),
            matrix.project(&input).unwrap()
        );
        cancel.store(true, Ordering::Relaxed);
        assert!(compute.project(&matrix, &input).is_err());
    }
    #[test]
    #[ignore = "requires local TRELLIS checkpoints and hardware Vulkan"]
    fn structure_staging_fits_without_future_checkpoints() {
        let models = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("set the checkpoint directory"),
        );
        let checkpoint = models.join(MODELS[1]);
        for gib in [8, 16] {
            let gpu = Vulkan::open(None, false).unwrap();
            let compute = Compute {
                projector: trellis_gpu_weights::open(Some(&gpu)),
                gpu: Some(&gpu),
                steps: STEPS,
                bytes: compute_budget(gib << 30),
                cancel: &AtomicBool::new(false),
            };
            let total = compute.stage_structure(&checkpoint).unwrap().bytes();
            assert!(total > 0);
            assert!(total <= compute.resident_limit());
            let ceiling = compute
                .resident_limit()
                .min(compute.bytes - structure::reserve());
            assert!(total <= ceiling);
            eprintln!("{gib} GiB cap: {total} structure checkpoint bytes staged");
        }
    }

    #[test]
    fn structure_workspace_is_reserved_before_staging() {
        for cap in [1, 2, 8, 14, 16] {
            let compute = compute_budget(cap << 30);
            let resident = flow_resident_limit(compute);
            let reserved = structure::reserve().saturating_sub(compute - resident);
            assert!(resident.saturating_sub(reserved) + structure::reserve() <= compute);
        }
    }

    #[test]
    #[ignore = "requires local TRELLIS checkpoint and hardware Vulkan"]
    fn resident_structure_matches_reference() {
        let models = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("local checkpoint path"),
        );
        let gpu = Vulkan::open(None, false).unwrap();
        let p = trellis_gpu_weights::open(Some(&gpu)).expect("Vulkan projector");
        let coords: Vec<_> = structure_coords()
            .into_iter()
            .step_by(251)
            .take(16)
            .collect();
        let features = crate::seeded_noise(19, 5 * 1024);
        for (stage, name) in [(Stage::Structure, MODELS[1]), (Stage::Shape, MODELS[3])] {
            let checkpoint = models.join(name);
            let mut reference = crate::seeded_noise(23, coords.len() * stage.channels());
            let mut actual = reference.clone();
            let sampler = stage.sampler(1);
            Flow::load(&checkpoint, stage)
                .unwrap()
                .sample(
                    &mut reference,
                    &coords,
                    &features,
                    &sampler,
                    |m, x| m.project(x),
                    attention::reference,
                )
                .unwrap();
            structure::sample(
                &p,
                &Weights::default(),
                &checkpoint,
                structure::reserve(),
                stage.channels(),
                &mut actual,
                &coords,
                &features,
                &sampler,
                || Ok(()),
                || {},
            )
            .unwrap();
            assert!(actual.iter().all(|x| x.is_finite()));
            let rms = (actual
                .iter()
                .zip(&reference)
                .map(|(x, y)| f64::from(x - y).powi(2))
                .sum::<f64>()
                / reference.len() as f64)
                .sqrt();
            let max = actual
                .iter()
                .zip(&reference)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            eprintln!("{name}: resident vs CPU reference: RMS {rms:.6}, max {max:.6}");
            assert!(rms < 0.03 && max < 0.12);
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn constrained_vulkan_matches_auto_and_cpu() {
        let cancel = AtomicBool::new(false);
        let gpu = Vulkan::open(None, false).unwrap();
        let mut compute = Compute {
            projector: None,
            gpu: Some(&gpu),
            steps: STEPS,
            bytes: usize::MAX,
            cancel: &cancel,
        };
        let mut weights = [0x98; 18 * 8];
        for block in weights.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&[0, 0x3c]); // FP16 scale of one
        }
        let matrix = Matrix::new(&weights, 32, 8).unwrap();
        let data: Vec<_> = (0..1024).map(|i| (i as f32).sin()).collect();
        let shape = AttentionShape {
            heads: 2,
            query_tokens: 16,
            key_tokens: 8,
            channels: 8,
        };
        let (q, k, v) = (&data[..256], &data[256..384], &data[384..512]);
        let gpu = compute.gpu.as_ref().unwrap();
        let expected_projection = gpu.project(&matrix, &data).unwrap();
        let expected_attention = gpu.attention(shape, q, k, v).unwrap();
        let budget = attention_bytes(16, 64, 64);
        assert!(projection_rows(budget, &matrix) < 32);
        for bytes in [budget, 0] {
            compute.bytes = bytes;
            let projected = compute.project(&matrix, &data).unwrap();
            let attended = compute
                .attention_with_budget(compute.bytes, shape, q, k, v)
                .unwrap();
            for (actual, expected) in projected
                .iter()
                .zip(&expected_projection)
                .chain(attended.iter().zip(&expected_attention))
            {
                assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
            }
        }
    }
}
