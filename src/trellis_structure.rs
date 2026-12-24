//! Vulkan forward for the pinned TRELLIS.2 structure DiT. The reference Euler
//! sampler still owns guidance and the small eight-channel latent.

use super::{Projector, Resident, Weights};
use crate::{
    generation::MAX_ATTENTION_TOKENS,
    gguf::{Gguf, Kind},
    q4::Matrix,
    sampler::{Conditioning, FlowEulerGuidanceIntervalSampler},
    timestep,
};
use pollster::block_on;
use std::{io, path::Path, sync::mpsc, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};

const WIDTH: usize = 1536;
const HEAD: usize = 128;
const HEADS: usize = WIDTH / HEAD;
const CONTEXT: usize = 1024;
const MLP: usize = 8192;
const MAX_CHANNELS: usize = 32;
const BLOCKS: usize = 30;
const STRUCTURE_TOKENS: usize = 4096;
const STRUCTURE_IMAGE_TOKENS: usize = 2048;

// In addition to fixed activation buffers, reserve space for all immutable
// coefficients, uniforms and one streamed block (not one per submission).
const OVERHEAD: usize = 16 << 20;
const STREAM: usize =
    (3 * WIDTH * WIDTH + 3 * WIDTH * WIDTH + 2 * WIDTH * CONTEXT + 2 * MLP * WIDTH) / 32 * 18;

pub(crate) fn workspace(tokens: usize, image: usize) -> usize {
    let row = tokens * WIDTH;
    let context = image * WIDTH;
    // Hidden, normalized and Q; K/V; fused projection; rotary table,
    // image embeddings, latent upload and velocity (including readback).
    4 * (3 * row
        + 2 * row.max(context)
        + (tokens * MLP).max(2 * context)
        + tokens * HEAD
        + image * CONTEXT
        + 3 * tokens * MAX_CHANNELS)
        + OVERHEAD
        + STREAM
}

pub(crate) fn reserve() -> usize {
    workspace(STRUCTURE_TOKENS, STRUCTURE_IMAGE_TOKENS)
}

fn validate_dimensions(
    tokens: usize,
    channels: usize,
    latent_len: usize,
    feature_len: usize,
) -> io::Result<usize> {
    let image_tokens = feature_len / CONTEXT;
    let (max_tokens, max_image_tokens) = match channels {
        // The structure caller reserves a fixed workspace before image encoding.
        8 => (STRUCTURE_TOKENS, STRUCTURE_IMAGE_TOKENS),
        // Shape uses the actual workspace and the adapter limits checked below.
        32 => (MAX_ATTENTION_TOKENS, MAX_ATTENTION_TOKENS),
        _ => (0, 0),
    };
    if !(1..=max_tokens).contains(&tokens)
        || latent_len != tokens * channels
        || !(1..=max_image_tokens).contains(&image_tokens)
        || feature_len != image_tokens * CONTEXT
    {
        return Err(invalid(format!(
            "unsupported resident structure dimensions: {tokens} latent tokens × {channels} channels ({latent_len} elements), {image_tokens} image tokens ({feature_len} elements)"
        )));
    }
    Ok(image_tokens)
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn init(device: &wgpu::Device, bytes: &[u8], usage: Usage) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("TRELLIS structure data"),
        contents: bytes,
        usage,
    })
}

fn floats(model: &mut Gguf, name: &str, dimensions: &[u64]) -> io::Result<Vec<f32>> {
    let tensor = model
        .tensors()
        .get(name)
        .filter(|t| t.dims == dimensions)
        .ok_or_else(|| invalid(format!("invalid structure tensor {name}")))?;
    let kind = tensor.kind;
    let bytes = model.read_tensor(name)?;
    match kind {
        Kind::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| half::f16::from_le_bytes(x).to_f32())
            .collect()),
        Kind::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect()),
        Kind::Q4_0 => Ok(bytes
            .as_chunks::<18>()
            .0
            .iter()
            .flat_map(|block| {
                let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                [0, 4].into_iter().flat_map(move |shift| {
                    block[2..]
                        .iter()
                        .map(move |byte| (f32::from((byte >> shift) & 15) - 8.0) * scale)
                })
            })
            .collect()),
        _ => Err(invalid(format!("expected structure float tensor {name}"))),
    }
}

fn append(data: &mut Vec<f32>, values: Vec<f32>) -> u32 {
    let offset = data.len() as u32;
    data.extend(values);
    offset
}

struct Linear<'a> {
    input: usize,
    output: usize,
    bias: u32,
    weight: Weight<'a>,
}

enum Weight<'a> {
    Resident(&'a Resident),
    Stream(Vec<u8>),
    Dense(Buffer),
}

impl<'a> Linear<'a> {
    fn load(
        model: &mut Gguf,
        name: &str,
        input: usize,
        output: usize,
        data: &mut Vec<f32>,
        weights: &'a Weights,
        device: &wgpu::Device,
    ) -> io::Result<Self> {
        let dimensions = [input as u64, output as u64];
        let key = format!("{name}.weight");
        let tensor = model
            .tensors()
            .get(&key)
            .filter(|t| t.dims == dimensions)
            .ok_or_else(|| invalid(format!("invalid structure linear {key}")))?;
        let weight = if tensor.kind == Kind::Q4_0 {
            if let Some(entry) = weights.staged.iter().find(|e| e.name == key) {
                Weight::Resident(&entry.resident)
            } else {
                let bytes = model.read_tensor(&key)?;
                Matrix::new(&bytes, input, output)?;
                Weight::Stream(bytes)
            }
        } else if name == "input_layer" || name == "out_layer" {
            let dense = floats(model, &key, &dimensions)?;
            Weight::Dense(init(device, bytemuck::cast_slice(&dense), Usage::STORAGE))
        } else {
            return Err(invalid(format!("expected structure Q4_0 tensor {key}")));
        };
        let bias = append(
            data,
            floats(model, &format!("{name}.bias"), &[output as u64])?,
        );
        Ok(Self {
            input,
            output,
            bias,
            weight,
        })
    }
}

struct Block<'a> {
    qkv: Linear<'a>,
    self_out: Linear<'a>,
    cross_q: Linear<'a>,
    cross_kv: Linear<'a>,
    cross_out: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    coefficients: Buffer,
    modulation: u32,
    self_q_gamma: u32,
    self_k_gamma: u32,
    cross_q_gamma: u32,
    cross_k_gamma: u32,
    cross_bias: u32,
    cross_scale: u32,
}

impl<'a> Block<'a> {
    fn load(
        model: &mut Gguf,
        index: usize,
        weights: &'a Weights,
        device: &wgpu::Device,
    ) -> io::Result<Self> {
        let prefix = format!("blocks.{index}");
        let mut data = Vec::new();
        let mut linear = |name, input, output| {
            Linear::load(
                model,
                &format!("{prefix}.{name}"),
                input,
                output,
                &mut data,
                weights,
                device,
            )
        };
        let qkv = linear("self_attn.to_qkv", WIDTH, 3 * WIDTH)?;
        let self_out = linear("self_attn.to_out", WIDTH, WIDTH)?;
        let cross_q = linear("cross_attn.to_q", WIDTH, WIDTH)?;
        let cross_kv = linear("cross_attn.to_kv", CONTEXT, 2 * WIDTH)?;
        let cross_out = linear("cross_attn.to_out", WIDTH, WIDTH)?;
        let up = linear("mlp.mlp.0", WIDTH, MLP)?;
        let down = linear("mlp.mlp.2", MLP, WIDTH)?;
        let mut read = |name, dims: &[u64]| {
            Ok::<_, io::Error>(append(
                &mut data,
                floats(model, &format!("{prefix}.{name}"), dims)?,
            ))
        };
        let modulation = read("modulation", &[(6 * WIDTH) as u64])?;
        let gamma = [HEAD as u64, HEADS as u64];
        let self_q_gamma = read("self_attn.q_rms_norm.gamma", &gamma)?;
        let self_k_gamma = read("self_attn.k_rms_norm.gamma", &gamma)?;
        let cross_q_gamma = read("cross_attn.q_rms_norm.gamma", &gamma)?;
        let cross_k_gamma = read("cross_attn.k_rms_norm.gamma", &gamma)?;
        let cross_bias = read("norm2.bias", &[WIDTH as u64])?;
        let cross_scale = read("norm2.weight", &[WIDTH as u64])?;
        Ok(Self {
            qkv,
            self_out,
            cross_q,
            cross_kv,
            cross_out,
            up,
            down,
            coefficients: init(device, bytemuck::cast_slice(&data), Usage::STORAGE),
            modulation,
            self_q_gamma,
            self_k_gamma,
            cross_q_gamma,
            cross_k_gamma,
            cross_bias,
            cross_scale,
        })
    }
}

struct Kernels {
    norm: ComputePipeline,
    heads: ComputePipeline,
    residual: ComputePipeline,
    gelu: ComputePipeline,
    bias: ComputePipeline,
    dense: ComputePipeline,
    attention: ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let module = |source: &'static str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("TRELLIS structure"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let structure = module(include_str!("trellis_structure.wgsl"));
        let attention = module(include_str!("trellis_gpu_attention.wgsl"));
        let pipeline = |module, name, constants| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        Self {
            norm: pipeline(&structure, "norm", &[]),
            heads: pipeline(&structure, "heads", &[]),
            residual: pipeline(&structure, "residual", &[]),
            gelu: pipeline(&structure, "gelu", &[]),
            bias: pipeline(&structure, "bias", &[]),
            dense: pipeline(&structure, "dense", &[]),
            attention: pipeline(&attention, "attend128", &[("ROW_OUTPUT", 1.0)]),
        }
    }
}

struct Scratch {
    hidden: Buffer,
    normalized: Buffer,
    raw: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    rope: Buffer,
    modulation: Buffer,
    latent: Buffer,
    velocity: Buffer,
    readback: Buffer,
}

impl Scratch {
    fn new(projector: &Projector, coords: &[[i32; 3]], image_tokens: usize) -> io::Result<Self> {
        let tokens = coords.len();
        let row = WIDTH * tokens;
        let kv = row.max(WIDTH * image_tokens);
        let raw = (MLP * tokens).max(2 * WIDTH * image_tokens);
        if raw * 4 > projector.binding_limit()
            || tokens.max(image_tokens)
                > projector
                    .device
                    .limits()
                    .max_compute_workgroups_per_dimension as usize
        {
            return Err(io::Error::other(format!(
                "structure workspace exceeds Vulkan limits for {tokens} latent tokens and {image_tokens} image tokens: requires a {}-byte binding and {} workgroups per dimension (limits: {} bytes and {})",
                raw * 4,
                tokens.max(image_tokens),
                projector.binding_limit(),
                projector
                    .device
                    .limits()
                    .max_compute_workgroups_per_dimension,
            )));
        }
        let buffer = |elements: usize, usage| {
            projector.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("TRELLIS structure workspace"),
                size: (elements * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        const PAIRS: usize = HEAD / 2;
        const PER_AXIS: usize = PAIRS / 3;
        let freqs: [f32; PER_AXIS] =
            std::array::from_fn(|i| 1.0 / 10_000.0_f32.powf(i as f32 / PER_AXIS as f32));
        let mut rope = Vec::with_capacity(tokens * PAIRS);
        for coord in coords {
            for &value in coord {
                for &frequency in &freqs {
                    let (s, c) = (value as f32 * frequency).sin_cos();
                    rope.push([c, s]);
                }
            }
            rope.push([1.0, 0.0]);
        }
        Ok(Self {
            hidden: buffer(row, Usage::STORAGE),
            normalized: buffer(row, Usage::STORAGE),
            raw: buffer(raw, Usage::STORAGE),
            q: buffer(row, Usage::STORAGE),
            k: buffer(kv, Usage::STORAGE),
            v: buffer(kv, Usage::STORAGE),
            rope: init(
                &projector.device,
                bytemuck::cast_slice(&rope),
                Usage::STORAGE,
            ),
            modulation: buffer(6 * WIDTH, Usage::STORAGE | Usage::COPY_DST),
            latent: buffer(tokens * MAX_CHANNELS, Usage::STORAGE | Usage::COPY_DST),
            velocity: buffer(tokens * MAX_CHANNELS, Usage::STORAGE | Usage::COPY_SRC),
            readback: buffer(tokens * MAX_CHANNELS, Usage::MAP_READ | Usage::COPY_DST),
        })
    }
}

struct Record<'a> {
    projector: &'a Projector,
    kernels: &'a Kernels,
    scratch: &'a Scratch,
    encoder: wgpu::CommandEncoder,
}

impl<'a> Record<'a> {
    fn new(projector: &'a Projector, kernels: &'a Kernels, scratch: &'a Scratch) -> Self {
        Self {
            projector,
            kernels,
            scratch,
            encoder: projector.device.create_command_encoder(&Default::default()),
        }
    }

    fn dispatch(
        &mut self,
        pipeline: &ComputePipeline,
        buffers: &[(u32, &Buffer)],
        params: &[u32],
        x: usize,
        y: usize,
    ) {
        let params = init(
            &self.projector.device,
            bytemuck::cast_slice(params),
            Usage::UNIFORM,
        );
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .chain(std::iter::once(wgpu::BindGroupEntry {
                binding: if pipeline == &self.kernels.attention {
                    4
                } else if params.size() == 16 {
                    3
                } else {
                    5
                },
                resource: params.as_entire_binding(),
            }))
            .collect();
        let group = self
            .projector
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x as u32, y as u32, 1);
    }

    fn linear(&mut self, layer: &Linear<'_>, src: &Buffer, dst: &Buffer, tokens: usize) {
        let streamed;
        let resident = match &layer.weight {
            Weight::Resident(resident) => *resident,
            Weight::Stream(bytes) => {
                streamed = Resident {
                    buffer: init(&self.projector.device, bytes, Usage::STORAGE),
                    expanded: false,
                };
                &streamed
            }
            Weight::Dense(weights) => {
                self.dispatch(
                    &self.kernels.dense,
                    &[(0, src), (1, dst), (2, weights)],
                    &[layer.output as u32, layer.input as u32, 0, 0, 0, 0, 0, 0],
                    layer.output.div_ceil(128),
                    tokens,
                );
                return;
            }
        };
        let (pipeline, rows, cols) = if let Some(matrix) = &self.projector.cooperative {
            (matrix.projection(resident.expanded, layer.output), 16, 16)
        } else if resident.expanded {
            (&self.projector.expanded_pipeline, 32, 32)
        } else {
            (&self.projector.packed_tiled, 16, 32)
        };
        self.dispatch(
            pipeline,
            &[(0, &resident.buffer), (1, src), (2, dst)],
            &[
                (layer.input / 32) as u32,
                layer.output as u32,
                tokens as u32,
                0,
            ],
            layer.output.div_ceil(cols),
            tokens.div_ceil(rows),
        );
    }

    fn norm(
        &mut self,
        coefficients: &Buffer,
        mode: u32,
        local: u32,
        bias: u32,
        scale: u32,
        tokens: usize,
    ) {
        let s = self.scratch;
        self.dispatch(
            &self.kernels.norm,
            &[
                (0, &s.hidden),
                (1, &s.normalized),
                (2, coefficients),
                (3, &s.modulation),
            ],
            &[WIDTH as u32, 0, mode, local, bias, scale, 0, 0],
            tokens,
            1,
        );
    }

    fn heads(
        &mut self,
        dst: &Buffer,
        coefficients: &Buffer,
        tokens: usize,
        bias: u32,
        gamma: Option<u32>,
        rotate: bool,
        parts: u32,
        part: u32,
    ) {
        self.dispatch(
            &self.kernels.heads,
            &[
                (0, &self.scratch.raw),
                (1, dst),
                (2, coefficients),
                (4, &self.scratch.rope),
            ],
            &[
                WIDTH as u32,
                HEAD as u32,
                tokens as u32,
                u32::from(gamma.is_some()) | (u32::from(rotate) << 1),
                bias,
                gamma.unwrap_or(0),
                parts,
                part,
            ],
            tokens,
            HEADS,
        );
    }

    fn attention(&mut self, tokens: usize, keys: usize) {
        use crate::trellis_gpu_attention::{TILED_CHANNELS, TILED_QUERIES};
        const { assert!(HEAD == TILED_CHANNELS) };
        let s = self.scratch;
        self.dispatch(
            &self.kernels.attention,
            &[(0, &s.q), (1, &s.k), (2, &s.v), (3, &s.normalized)],
            &[
                tokens as u32,
                keys as u32,
                HEAD as u32,
                (1.0 / (HEAD as f32).sqrt()).to_bits(),
            ],
            tokens.div_ceil(TILED_QUERIES),
            HEADS,
        );
    }

    fn residual(
        &mut self,
        block: &Block<'_>,
        bias: u32,
        gate: Option<u32>,
        tokens: usize,
        broadcast: bool,
    ) {
        let s = self.scratch;
        self.dispatch(
            &self.kernels.residual,
            &[
                (0, &s.raw),
                (1, &s.hidden),
                (2, &block.coefficients),
                (3, &s.modulation),
            ],
            &[
                WIDTH as u32,
                u32::from(broadcast),
                u32::from(gate.is_some()),
                block.modulation,
                bias,
                gate.unwrap_or(0),
                0,
                0,
            ],
            WIDTH.div_ceil(128),
            tokens,
        );
    }

    fn bias(&mut self, dst: &Buffer, coefficients: &Buffer, linear: &Linear<'_>, tokens: usize) {
        self.dispatch(
            &self.kernels.bias,
            &[(1, dst), (2, coefficients)],
            &[linear.output as u32, 0, 0, 0, linear.bias, 0, 0, 0],
            linear.output.div_ceil(128),
            tokens,
        );
    }

    fn block(&mut self, b: &Block<'_>, image: &Buffer, tokens: usize, keys: usize) {
        let s = self.scratch;
        let width = WIDTH as u32;
        let c = &b.coefficients;
        self.norm(c, 1, b.modulation, 0, width, tokens);
        self.linear(&b.qkv, &s.normalized, &s.raw, tokens);
        self.heads(
            &s.q,
            c,
            tokens,
            b.qkv.bias,
            Some(b.self_q_gamma),
            true,
            3,
            0,
        );
        self.heads(
            &s.k,
            c,
            tokens,
            b.qkv.bias,
            Some(b.self_k_gamma),
            true,
            3,
            1,
        );
        self.heads(&s.v, c, tokens, b.qkv.bias, None, false, 3, 2);
        self.attention(tokens, tokens);
        self.linear(&b.self_out, &s.normalized, &s.raw, tokens);
        self.residual(b, b.self_out.bias, Some(2 * width), tokens, false);

        if keys == 1 {
            // A one-element softmax always returns its sole value. For one
            // token, the heads layout is also a contiguous projection row.
            self.linear(&b.cross_kv, image, &s.raw, 1);
            self.heads(&s.v, c, 1, b.cross_kv.bias, None, false, 2, 1);
            self.linear(&b.cross_out, &s.v, &s.raw, 1);
            self.residual(b, b.cross_out.bias, None, tokens, true);
        } else {
            self.norm(c, 0, 0, b.cross_bias, b.cross_scale, tokens);
            self.linear(&b.cross_q, &s.normalized, &s.raw, tokens);
            self.heads(
                &s.q,
                c,
                tokens,
                b.cross_q.bias,
                Some(b.cross_q_gamma),
                false,
                1,
                0,
            );
            self.linear(&b.cross_kv, image, &s.raw, keys);
            self.heads(
                &s.k,
                c,
                keys,
                b.cross_kv.bias,
                Some(b.cross_k_gamma),
                false,
                2,
                0,
            );
            self.heads(&s.v, c, keys, b.cross_kv.bias, None, false, 2, 1);
            self.attention(tokens, keys);
            self.linear(&b.cross_out, &s.normalized, &s.raw, tokens);
            self.residual(b, b.cross_out.bias, None, tokens, false);
        }

        self.norm(c, 1, b.modulation, 3 * width, 4 * width, tokens);
        self.linear(&b.up, &s.normalized, &s.raw, tokens);
        self.dispatch(
            &self.kernels.gelu,
            &[(1, &s.raw), (2, c)],
            &[MLP as u32, 0, 0, 0, b.up.bias, 0, 0, 0],
            MLP.div_ceil(128),
            tokens,
        );
        // The first WIDTH elements of each MLP-down output row are the full row.
        self.linear(&b.down, &s.raw, &s.normalized, tokens);
        self.dispatch(
            &self.kernels.residual,
            &[
                (0, &s.normalized),
                (1, &s.hidden),
                (2, c),
                (3, &s.modulation),
            ],
            &[width, 0, 1, b.modulation, b.down.bias, 5 * width, 0, 0],
            WIDTH.div_ceil(128),
            tokens,
        );
    }

    fn submit(self) -> wgpu::SubmissionIndex {
        self.projector.queue.submit([self.encoder.finish()])
    }
}

fn wait(device: &wgpu::Device, submission_index: wgpu::SubmissionIndex) -> io::Result<()> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: None,
        })
        .map(|_| ())
        .map_err(io::Error::other)
}

pub(crate) fn sample(
    projector: &Projector,
    weights: &Weights,
    checkpoint: &Path,
    budget: usize,
    channels: usize,
    latent: &mut [f32],
    coords: &[[i32; 3]],
    features: &[f32],
    sampler: &FlowEulerGuidanceIntervalSampler,
    cancel: impl Fn() -> io::Result<()>,
    mut block_finished: impl FnMut(),
) -> io::Result<()> {
    let tokens = coords.len();
    let image_tokens = validate_dimensions(tokens, channels, latent.len(), features.len())?;
    let required = workspace(tokens, image_tokens);
    let available = budget.saturating_sub(weights.bytes());
    if required > available {
        return Err(io::Error::other(format!(
            "not enough VRAM for resident structure workspace: {tokens} latent tokens and {image_tokens} image tokens need {required} bytes, {available} available"
        )));
    }
    let device = &projector.device;
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut result = (|| {
        let kernels = Kernels::new(device);
        let s = Scratch::new(projector, coords, image_tokens)?;
        let positive = init(device, bytemuck::cast_slice(features), Usage::STORAGE);
        let negative = init(device, &[0; CONTEXT * 4], Usage::STORAGE);
        let mut model = Gguf::open(checkpoint)?;
        let mut coeff = Vec::new();
        let input = Linear::load(
            &mut model,
            "input_layer",
            channels,
            WIDTH,
            &mut coeff,
            weights,
            device,
        )?;
        let output = Linear::load(
            &mut model,
            "out_layer",
            WIDTH,
            channels,
            &mut coeff,
            weights,
            device,
        )?;
        let coeff = init(device, bytemuck::cast_slice(&coeff), Usage::STORAGE);
        let blocks = (0..BLOCKS)
            .map(|i| {
                cancel()?;
                Block::load(&mut model, i, weights, device)
            })
            .collect::<io::Result<Vec<_>>>()?;
        // Catch shader/pipeline validation before accessing their bind layouts.
        Ok((
            kernels, s, positive, negative, model, input, output, coeff, blocks,
        ))
    })();
    let (validation, oom) = (validation.pop(), oom.pop());
    if let Some(err) = block_on(validation).or(block_on(oom)) {
        result = Err(io::Error::other(err));
    }
    let (kernels, s, positive, negative, mut model, input, output, coeff, blocks) = result?;
    eprintln!(
        "TRELLIS resident structure forward: workspace ≤ {required} bytes, {} checkpoint bytes",
        weights.bytes()
    );
    let mut cached_time = None;
    let started = Instant::now();
    let mut working = latent.to_vec();
    let bytes = (tokens * channels * 4) as u64;
    let result = sampler.sample(&mut working, |x, t, branch, velocity| {
        cancel()?;
        let (image, keys) = match branch {
            Conditioning::Positive => (&positive, image_tokens),
            Conditioning::Negative => (&negative, 1),
        };
        if cached_time != Some(t) {
            let step = timestep::condition(&mut model, t, |m, x| m.project(x))
                .map_err(io::Error::other)?;
            projector
                .queue
                .write_buffer(&s.modulation, 0, bytemuck::cast_slice(&step.modulation));
            cached_time = Some(t);
        }
        projector
            .queue
            .write_buffer(&s.latent, 0, bytemuck::cast_slice(x));
        let mut rec = Record::new(projector, &kernels, &s);
        rec.linear(&input, &s.latent, &s.hidden, tokens);
        rec.bias(&s.hidden, &coeff, &input, tokens);
        for block in &blocks {
            cancel()?;
            rec.block(block, image, tokens, keys);
            wait(device, rec.submit())?;
            block_finished();
            rec = Record::new(projector, &kernels, &s);
        }
        rec.norm(&coeff, 2, 0, 0, 0, tokens);
        rec.linear(&output, &s.normalized, &s.velocity, tokens);
        rec.bias(&s.velocity, &coeff, &output, tokens);
        rec.encoder
            .copy_buffer_to_buffer(&s.velocity, 0, &s.readback, 0, Some(bytes));
        let submission = rec.submit();
        let slice = s.readback.slice(..bytes);
        let (send, receive) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        wait(device, submission)?;
        receive
            .recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        {
            let data = slice.get_mapped_range().map_err(io::Error::other)?;
            velocity.copy_from_slice(bytemuck::cast_slice(&data));
        }
        s.readback.unmap();
        Ok::<_, io::Error>(())
    });
    eprintln!(
        "TRELLIS resident structure sample {:.2}s",
        started.elapsed().as_secs_f64()
    );
    if result.is_ok() {
        latent.copy_from_slice(&working);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_shape_accepts_cascade_dimensions() {
        // 1024px conditioning: 64×64 DINO patches, CLS and four register tokens.
        let image_tokens = 64 * 64 + 5;
        for tokens in [4096, 4097, 49_152, MAX_ATTENTION_TOKENS] {
            assert_eq!(
                validate_dimensions(tokens, 32, tokens * 32, image_tokens * CONTEXT).unwrap(),
                image_tokens,
            );
        }
        assert!(
            validate_dimensions(
                MAX_ATTENTION_TOKENS + 1,
                32,
                (MAX_ATTENTION_TOKENS + 1) * 32,
                image_tokens * CONTEXT,
            )
            .is_err()
        );
        assert!(validate_dimensions(4097, 32, 4097 * 32 - 1, image_tokens * CONTEXT).is_err());
        assert!(validate_dimensions(4097, 32, 4097 * 32, image_tokens * CONTEXT + 1).is_err());
    }

    #[test]
    fn resident_structure_stays_within_its_fixed_reservation() {
        let tokens = STRUCTURE_TOKENS;
        let image = STRUCTURE_IMAGE_TOKENS;
        assert_eq!(
            validate_dimensions(tokens, 8, tokens * 8, image * CONTEXT).unwrap(),
            image,
        );
        assert!(validate_dimensions(tokens + 1, 8, (tokens + 1) * 8, image * CONTEXT).is_err());
        assert!(validate_dimensions(tokens, 8, tokens * 8, (image + 1) * CONTEXT).is_err());
    }
}
