//! Unmasked scaled dot-product attention with flow-local GPU K/V residency.
use std::{collections::HashMap, io, mem::size_of, sync::mpsc};

use crate::attention::AttentionShape;
use pollster::block_on;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

const MAX_CHANNELS: usize = 256;
const PARAM_BYTES: usize = size_of::<[u32; 4]>();
pub(super) const TILED_CHANNELS: usize = 128;
// Must match QUERIES_128 in trellis_gpu_attention.wgsl.
pub(super) const TILED_QUERIES: usize = 4;

pub(super) struct Attention {
    pipeline: wgpu::ComputePipeline,
    tiled: wgpu::ComputePipeline,
}

/// The caller assigns one key per immutable K/V pair, with no reuse for
/// different contents until the cache is cleared. Never key mutable scratch
/// slices by their addresses; use `None` for those calls.
pub(super) type KvKey = (usize, usize);

/// Scoped to a single flow sample (and to the device that populated it).
#[derive(Default)]
pub(super) struct KvCache {
    entries: HashMap<KvKey, Kv>,
    bytes: usize,
}

struct Kv {
    dimensions: [usize; 3],
    k: Buffer,
    v: Buffer,
}

impl Kv {
    fn bytes(&self) -> usize {
        (self.k.size() + self.v.size()) as usize
    }
}

impl KvCache {
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    fn keep_only(&mut self, key: Option<KvKey>) {
        self.entries.retain(|candidate, _| Some(*candidate) == key);
        self.bytes = self.entries.values().map(Kv::bytes).sum();
    }
}

fn bytes(dimensions: [usize; 3], actual: usize) -> io::Result<usize> {
    let elements = dimensions
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n == actual && n <= u32::MAX as usize)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid attention tensor length",
            )
        })?;
    elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "attention tensor too large"))
}

fn peak_bytes(q_bytes: usize, additional_kv_bytes: usize) -> Option<usize> {
    // Q, output, readback, and uniform. K/V are additional only on a cache miss.
    q_bytes
        .checked_mul(3)?
        .checked_add(PARAM_BYTES)?
        .checked_add(additional_kv_bytes)
}

impl Attention {
    pub(super) fn new(device: &wgpu::Device) -> io::Result<Self> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TRELLIS tiled attention"),
            source: wgpu::ShaderSource::Wgsl(include_str!("trellis_gpu_attention.wgsl").into()),
        });
        let compile = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("TRELLIS tiled attention"),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipeline = compile("attend");
        let tiled = compile("attend128");
        if let Some(error) = block_on(scope.pop()) {
            return Err(io::Error::other(error));
        }
        Ok(Self { pipeline, tiled })
    }

    /// Inputs/output are contiguous `[head, token, channel]`. `budget` covers
    /// all GPU buffer bytes under management, including `other_resident_bytes`;
    /// `resident_limit` is an additional cap on this cache alone. Temporary
    /// buffers are released before returning. Cache entries may be evicted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &mut KvCache,
        key: Option<KvKey>,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        budget: usize,
        resident_limit: usize,
        other_resident_bytes: usize,
    ) -> io::Result<Vec<f32>> {
        let AttentionShape {
            heads,
            query_tokens,
            key_tokens,
            channels,
        } = shape;
        let limits = device.limits();
        let dispatch_limit = limits.max_compute_workgroups_per_dimension as usize;
        if !(1..=dispatch_limit).contains(&heads)
            || !(1..=dispatch_limit).contains(&query_tokens)
            || key_tokens == 0
            || !(1..=MAX_CHANNELS).contains(&channels)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "attention dimensions exceed shader or Vulkan limits",
            ));
        }

        let kv_dims = [heads, key_tokens, channels];
        let q_bytes = bytes([heads, query_tokens, channels], q.len())?;
        let k_bytes = bytes(kv_dims, k.len())?;
        let v_bytes = bytes(kv_dims, v.len())?;
        let kv_bytes = k_bytes.checked_add(v_bytes).ok_or_else(out_of_budget)?;
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if q_bytes.max(k_bytes) as u64 > binding_limit
            || PARAM_BYTES as u64 > limits.max_buffer_size
        {
            return Err(io::Error::other(
                "attention buffer exceeds Vulkan binding limits",
            ));
        }

        let available = budget
            .checked_sub(other_resident_bytes)
            .ok_or_else(out_of_budget)?;
        let minimum_peak = peak_bytes(q_bytes, kv_bytes).ok_or_else(out_of_budget)?;
        if minimum_peak > available {
            return Err(out_of_budget());
        }
        let cached = key.and_then(|key| cache.entries.get(&key));
        if cached.is_some_and(|kv| kv.dimensions != kv_dims) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "attention K/V cache key reused for a different shape",
            ));
        }
        let cached_bytes = cached.map_or(0, Kv::bytes);
        if cache.bytes() > resident_limit || cache.bytes() - cached_bytes > available - minimum_peak
        {
            cache.keep_only(key.filter(|_| cached_bytes <= resident_limit));
        }

        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let upload = |data: &[f32], label| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: Usage::STORAGE,
            })
        };
        let cached = key.and_then(|key| cache.entries.get(&key));
        let fresh = cached.is_none().then(|| Kv {
            dimensions: kv_dims,
            k: upload(k, "TRELLIS attention K"),
            v: upload(v, "TRELLIS attention V"),
        });
        let kv = cached.or(fresh.as_ref()).unwrap();
        let result = (|| {
            let q = upload(q, "TRELLIS attention Q");
            let params = [
                query_tokens as u32,
                key_tokens as u32,
                channels as u32,
                (channels as f32).sqrt().recip().to_bits(),
            ];
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("TRELLIS attention parameters"),
                contents: bytemuck::cast_slice(&params),
                usage: Usage::UNIFORM,
            });
            let alloc = |label, usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: q_bytes as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let out = alloc("TRELLIS attention output", Usage::STORAGE | Usage::COPY_SRC);
            let readback = alloc(
                "TRELLIS attention readback",
                Usage::MAP_READ | Usage::COPY_DST,
            );
            let buffers = [&q, &kv.k, &kv.v, &out, &uniform];
            let entries = std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
            let (pipeline, groups) = if channels == TILED_CHANNELS && key_tokens > 1 {
                (&self.tiled, query_tokens.div_ceil(TILED_QUERIES))
            } else {
                (&self.pipeline, query_tokens)
            };
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("TRELLIS attention bindings"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups as u32, heads as u32, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, Some(q_bytes as u64));
            let submission = queue.submit([encoder.finish()]);
            let slice = readback.slice(..);
            let (send, receive) = mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |status| {
                let _ = send.send(status);
            });
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .map_err(io::Error::other)?;
            receive
                .recv()
                .map_err(io::Error::other)?
                .map_err(io::Error::other)?;
            let data = slice.get_mapped_range().map_err(io::Error::other)?;
            Ok(bytemuck::cast_slice(&data).to_vec())
        })();
        let validation = validation.pop();
        let oom = oom.pop();
        let errors = (block_on(validation), block_on(oom));
        if let Some(error) = errors.0.or(errors.1) {
            return Err(io::Error::other(error));
        }

        if result.is_ok() && kv_bytes <= resident_limit.saturating_sub(cache.bytes()) {
            if let (Some(key), Some(fresh)) = (key, fresh) {
                cache.bytes += fresh.bytes();
                cache.entries.insert(key, fresh);
            }
        }
        result
    }
}

fn out_of_budget() -> io::Error {
    io::Error::other("TRELLIS attention exceeds Vulkan memory budget")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trellis_gpu_weights::Projector;
    use crate::{attention, gpu::Vulkan};

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn resident_attention_matches_cpu_across_cache_hits_and_budget_limits() {
        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        let device = projector.device();
        let queue = projector.queue();
        let kernel = Attention::new(device).unwrap();
        let shape = AttentionShape {
            heads: 2,
            query_tokens: 7,
            key_tokens: 55,
            channels: 65,
        };
        let values = |len, stride| {
            (0..len)
                .map(|i| ((i * stride % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>()
        };
        let q = values(2 * 7 * 65, 5);
        let next_q = values(q.len(), 13);
        let k = values(2 * 55 * 65, 7);
        let v = values(k.len(), 11);
        let resident = (k.len() + v.len()) * 4;
        let budget = resident + 3 * q.len() * 4 + 16;
        let mut cache = KvCache::default();
        for (q, cap) in [(&q, resident - 1), (&q, resident), (&next_q, resident)] {
            let actual = kernel
                .run(
                    device,
                    queue,
                    &mut cache,
                    Some((1, 2)),
                    shape,
                    q,
                    &k,
                    &v,
                    budget,
                    cap,
                    0,
                )
                .unwrap();
            let expected = attention::reference(shape, q, &k, &v).unwrap();
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 0.0002)
            );
            assert_eq!(cache.bytes(), if cap == resident { resident } else { 0 });
        }
        assert!(
            kernel
                .run(
                    device,
                    queue,
                    &mut cache,
                    Some((1, 2)),
                    shape,
                    &q,
                    &k,
                    &v,
                    budget - 1,
                    resident,
                    0
                )
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn tiled_attention_matches_cpu_for_partial_and_large_tiles() {
        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        let device = projector.device();
        let queue = projector.queue();
        let kernel = Attention::new(device).unwrap();
        let values = |len, stride, scale| {
            (0..len)
                .map(|i| ((i * stride % 127) as f32 - 63.0) * scale)
                .collect::<Vec<_>>()
        };
        for (queries, keys) in [(1, 3), (7, 17), (9, 1031)] {
            let shape = AttentionShape {
                heads: 2,
                query_tokens: queries,
                key_tokens: keys,
                channels: TILED_CHANNELS,
            };
            // Large logits exercise running-max changes across tile boundaries.
            let q = values(shape.heads * queries * TILED_CHANNELS, 5, 1.0 / 8.0);
            let k = values(shape.heads * keys * TILED_CHANNELS, 7, 1.0 / 8.0);
            let v = values(k.len(), 11, 1.0 / 64.0);
            let actual = kernel
                .run(
                    device,
                    queue,
                    &mut KvCache::default(),
                    None,
                    shape,
                    &q,
                    &k,
                    &v,
                    (k.len() + v.len() + 3 * q.len()) * size_of::<f32>() + PARAM_BYTES,
                    0,
                    0,
                )
                .unwrap();
            let expected = attention::reference(shape, &q, &k, &v).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() < 0.0002,
                    "{queries}x{keys}: element {index} differs ({actual} vs {expected})"
                );
            }
        }
    }
}
