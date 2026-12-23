//! Unmasked scaled dot-product attention over packed F32 tensors.

use std::{borrow::Cow, io, mem::size_of, sync::mpsc};

use wgpu::util::DeviceExt;

const LANES: u32 = 64;
const MAX_CHANNELS: usize = 256;
const MAX_AXIS: usize = 65_535;
// The shader caches one query row, one block of scores, and three scalars.
const WORKGROUP_BYTES: u32 = (MAX_CHANNELS as u32 + LANES + 3) * size_of::<f32>() as u32;

/// All tensors are contiguous in `[head, token, channel]` order. K and V have
/// the same shape; output has the shape of Q. No mask or causal rule is applied.
/// Counts of heads and tokens are limited to 65,535, and channels to 256.
/// Device limits may further constrain the GPU path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    pub heads: usize,
    pub query_tokens: usize,
    pub key_tokens: usize,
    pub channels: usize,
}

impl AttentionShape {
    fn validate(self, q: &[f32], k: &[f32], v: &[f32]) -> io::Result<()> {
        for (name, value, max) in [
            ("heads", self.heads, MAX_AXIS),
            ("query tokens", self.query_tokens, MAX_AXIS),
            ("key tokens", self.key_tokens, MAX_AXIS),
            ("channels", self.channels, MAX_CHANNELS),
        ] {
            if !(1..=max).contains(&value) {
                return Err(invalid(format!(
                    "attention {name} must be in 1..={max}, got {value}"
                )));
            }
        }
        for (name, tokens, len) in [
            ("Q", self.query_tokens, q.len()),
            ("K", self.key_tokens, k.len()),
            ("V", self.key_tokens, v.len()),
        ] {
            let elements = (self.heads as u64) * (tokens as u64) * (self.channels as u64);
            if elements > u64::from(u32::MAX) {
                return Err(invalid(format!(
                    "attention {name} exceeds 32-bit shader indexing"
                )));
            }
            if len as u64 != elements {
                return Err(invalid(format!(
                    "attention {name} requires {elements} elements, got {len}"
                )));
            }
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Reusable standard compute pipeline, with no optional features required.
pub struct Attention {
    pipeline: wgpu::ComputePipeline,
}

impl Attention {
    pub fn new(device: &wgpu::Device) -> io::Result<Self> {
        let limits = device.limits();
        if limits.max_compute_invocations_per_workgroup < LANES
            || limits.max_compute_workgroup_size_x < LANES
            || limits.max_compute_workgroup_storage_size < WORKGROUP_BYTES
        {
            return Err(io::Error::other(
                "attention exceeds device workgroup limits",
            ));
        }
        if limits.max_bind_groups < 1
            || limits.max_bindings_per_bind_group < 5
            || limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_uniform_buffers_per_shader_stage < 1
            || limits.max_uniform_buffer_binding_size < 16
            || limits.max_buffer_size < 16
        {
            return Err(io::Error::other("attention exceeds device binding limits"));
        }

        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scaled dot-product attention"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("attention.wgsl"))),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scaled dot-product attention"),
            layout: None,
            module: &shader,
            entry_point: Some("attention"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(validation.pop()) {
            return Err(io::Error::other(err));
        }
        Ok(Self { pipeline })
    }

    /// Runs on the device that created this pipeline and its associated queue.
    /// Inputs and F32 dot-product intermediates must be finite. The result is
    /// copied to one readback buffer and then directly into the returned vector.
    pub fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        shape.validate(q, k, v)?;
        let limits = device.limits();
        let dispatch_limit = limits.max_compute_workgroups_per_dimension as usize;
        if shape.heads > dispatch_limit || shape.query_tokens > dispatch_limit {
            return Err(invalid(format!(
                "attention heads and query tokens must fit the device dispatch limit of {dispatch_limit} per axis"
            )));
        }
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let bytes = |len| (len as u64) * size_of::<f32>() as u64;
        for (name, len) in [("Q/output", q.len()), ("K/V", k.len())] {
            let size = bytes(len);
            if size > binding_limit {
                return Err(invalid(format!(
                    "attention {name} requires {size} bytes per buffer, exceeding the device storage buffer limit of {binding_limit}"
                )));
            }
        }

        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let storage = wgpu::BufferUsages::STORAGE;
        let input = |label, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let q = input("attention Q", bytemuck::cast_slice(q), storage);
        let k = input("attention K", bytemuck::cast_slice(k), storage);
        let v = input("attention V", bytemuck::cast_slice(v), storage);
        let params = [
            shape.query_tokens as u32,
            shape.key_tokens as u32,
            shape.channels as u32,
            (1.0 / (shape.channels as f32).sqrt()).to_bits(),
        ];
        let params = input(
            "attention shape and scale",
            bytemuck::cast_slice(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let output_bytes = q.size();
        let output_buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: output_bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let result = output_buffer("attention result", storage | wgpu::BufferUsages::COPY_SRC);
        let readback = output_buffer(
            "attention readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let buffers = [&q, &k, &v, &result, &params];
        let entries: [wgpu::BindGroupEntry<'_>; 5] =
            std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("attention buffers"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(shape.query_tokens as u32, shape.heads as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, Some(output_bytes));
        let submission = queue.submit([encoder.finish()]);
        let validation = validation.pop();
        let oom = oom.pop();
        if let Some(err) = pollster::block_on(validation).or_else(|| pollster::block_on(oom)) {
            return Err(io::Error::other(err));
        }
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(io::Error::other)?;
        rx.recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let mapped = slice.get_mapped_range().map_err(io::Error::other)?;
        let mut output = Vec::new();
        let values = bytemuck::cast_slice(&mapped);
        output
            .try_reserve_exact(values.len())
            .map_err(io::Error::other)?;
        output.extend_from_slice(values);
        Ok(output)
    }
}

/// CPU reference with F64 arithmetic and independent, two-pass row softmax.
/// It reuses a single row of scores rather than materializing a score matrix.
pub fn reference(shape: AttentionShape, q: &[f32], k: &[f32], v: &[f32]) -> io::Result<Vec<f32>> {
    shape.validate(q, k, v)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(q.len())
        .map_err(io::Error::other)?;
    let mut scores = vec![0.0_f64; shape.key_tokens];
    let mut row = [0.0_f64; MAX_CHANNELS];
    let d = shape.channels;
    let scale = 1.0 / (d as f64).sqrt();
    let query_head_size = shape.query_tokens * d;
    let key_head_size = shape.key_tokens * d;
    for head in 0..shape.heads {
        let q = &q[head * query_head_size..][..query_head_size];
        let k = &k[head * key_head_size..][..key_head_size];
        let v = &v[head * key_head_size..][..key_head_size];
        for query in q.chunks_exact(d) {
            let mut max = f64::NEG_INFINITY;
            for (key, score) in k.chunks_exact(d).zip(&mut scores) {
                *score = scale
                    * query
                        .iter()
                        .zip(key)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>();
                max = max.max(*score);
            }
            row[..d].fill(0.0);
            let mut norm = 0.0;
            for (&score, value) in scores.iter().zip(v.chunks_exact(d)) {
                let weight = (score - max).exp();
                norm += weight;
                for (acc, &x) in row.iter_mut().zip(value) {
                    *acc += weight * f64::from(x);
                }
            }
            output.extend(row[..d].iter().map(|&acc| (acc / norm) as f32));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(result: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(result.len(), expected.len());
        for (i, (&actual, &expected)) in result.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
                "output[{i}] = {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn reference_scales_logits_and_preserves_layout() {
        let shape = AttentionShape {
            heads: 2,
            query_tokens: 3,
            key_tokens: 2,
            channels: 4,
        };
        let q: Vec<f32> = [1.0, 0.0, -1.0, 0.0, -1.0, 1.0]
            .into_iter()
            .flat_map(|x| [x, 0.0, 0.0, 0.0])
            .collect();
        let k = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0].repeat(2);
        let v: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let p = 1.0 / (1.0 + (-1.0_f32).exp());
        let expected: Vec<f32> = [
            4.0 * p,
            2.0,
            4.0 * (1.0 - p),
            10.0,
            12.0 - 4.0 * p,
            8.0 + 4.0 * p,
        ]
        .into_iter()
        .flat_map(|x| [x, x + 1.0, x + 2.0, x + 3.0])
        .collect();
        assert_close(&reference(shape, &q, &k, &v).unwrap(), &expected, 1e-6);
    }

    #[test]
    fn rejects_invalid_shapes_and_lengths() {
        let shape = AttentionShape {
            heads: 1,
            query_tokens: 1,
            key_tokens: 1,
            channels: 1,
        };
        for (bad_shape, field) in [
            (AttentionShape { heads: 0, ..shape }, "heads"),
            (
                AttentionShape {
                    query_tokens: MAX_AXIS + 1,
                    ..shape
                },
                "query tokens",
            ),
            (
                AttentionShape {
                    key_tokens: 0,
                    ..shape
                },
                "key tokens",
            ),
            (
                AttentionShape {
                    channels: MAX_CHANNELS + 1,
                    ..shape
                },
                "channels",
            ),
            (
                AttentionShape {
                    heads: MAX_AXIS,
                    query_tokens: MAX_AXIS,
                    channels: 2,
                    ..shape
                },
                "indexing",
            ),
        ] {
            let error = reference(bad_shape, &[], &[], &[]).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains(field));
        }
        let error = reference(shape, &[1.0], &[1.0], &[]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("V requires 1 elements"));
    }

    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly"]
    fn vulkan_matches_reference() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters.first().expect("no Vulkan adapter");
        eprintln!("attention adapter: {:?}", adapter.get_info());
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let attention = Attention::new(&device).unwrap();

        for (heads, queries, keys, channels) in [(1, 1, 1, 1), (2, 3, 64, 65), (3, 5, 137, 256)] {
            let shape = AttentionShape {
                heads,
                query_tokens: queries,
                key_tokens: keys,
                channels,
            };
            let data = |tokens, bias| {
                (0..heads * tokens * channels)
                    .map(|i| (((i * 47 + bias) % 97) as f32 - 48.0) / 41.0)
                    .collect::<Vec<_>>()
            };
            let (q, k, v) = (data(queries, 0), data(keys, 11), data(keys, 22));
            let expected = reference(shape, &q, &k, &v).unwrap();
            let actual = attention.run(&device, &queue, shape, &q, &k, &v).unwrap();
            assert_close(&actual, &expected, 2e-5);
        }

        // A new maximum in the last partial block rescales the previous rows.
        // All positive logits overflow an unstabilized exponential.
        let shape = AttentionShape {
            heads: 1,
            query_tokens: 2,
            key_tokens: 65,
            channels: 1,
        };
        let q = [1.0, -1.0];
        let mut k = vec![1000.0; 65];
        k[64] += 1.0;
        let mut v = vec![0.0; 65];
        v[64] = 7.0;
        let expected = reference(shape, &q, &k, &v).unwrap();
        let actual = attention.run(&device, &queue, shape, &q, &k, &v).unwrap();
        assert_close(&actual, &expected, 1e-6);
    }
}
