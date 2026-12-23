//! Vulkan compute only. Uses core shaders, with no FP16 or subgroup requirement.

use std::{borrow::Cow, io, sync::mpsc};

use wgpu::util::DeviceExt;

use crate::attention::{Attention, AttentionShape};
use crate::q4::{BLOCK_WIDTH, Matrix};

// Match the output tile of project_tiled in q4.wgsl.
const Q4_TILE_COLS: usize = 32;
const Q4_TILE_ROWS: usize = 16;
const Q4_TILED_MIN_BATCH: usize = 8;

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

fn adapters() -> Vec<wgpu::Adapter> {
    let mut adapters = pollster::block_on(instance().enumerate_adapters(wgpu::Backends::VULKAN));
    adapters.sort_by_key(|adapter| {
        let info = adapter.get_info();
        let priority = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        (priority, info.vendor, info.device, info.name)
    });
    adapters
}

pub fn enumerate() -> Vec<wgpu::AdapterInfo> {
    adapters().iter().map(wgpu::Adapter::get_info).collect()
}

pub struct Vulkan {
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    q4: wgpu::ComputePipeline,
    q4_tiled: wgpu::ComputePipeline,
    attention: Attention,
}

impl Vulkan {
    /// When no index is specified, prefers a discrete GPU, then an integrated GPU.
    /// Software Vulkan must be explicitly enabled by the caller.
    pub fn open(index: Option<usize>, allow_software: bool) -> io::Result<Self> {
        let adapters = adapters();
        let adapter = index
            .map(|i| adapters.get(i))
            .unwrap_or_else(|| {
                adapters
                    .iter()
                    .find(|a| allow_software || a.get_info().device_type != wgpu::DeviceType::Cpu)
            })
            .ok_or_else(|| io::Error::other("no matching Vulkan GPU adapter"))?;
        let info = adapter.get_info();
        if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
            return Err(io::Error::other("selected adapter is software Vulkan"));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("TRELLIS.2 Vulkan"),
            ..Default::default()
        }))
        .map_err(io::Error::other)?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Q4_0 projection"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("q4.wgsl"))),
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let q4 = pipeline("project");
        let q4_tiled = pipeline("project_tiled");
        if let Some(err) = pollster::block_on(validation.pop()) {
            return Err(io::Error::other(err));
        }
        let attention = Attention::new(&device)?;
        Ok(Self {
            info,
            device,
            queue,
            q4,
            q4_tiled,
            attention,
        })
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn attention(
        &self,
        shape: AttentionShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> io::Result<Vec<f32>> {
        self.attention
            .run(&self.device, &self.queue, shape, q, k, v)
    }

    /// Input and output are batch-major. Weights are uploaded packed and never
    /// expanded outside the workgroup.
    pub fn project(&self, matrix: &Matrix<'_>, x: &[f32]) -> io::Result<Vec<f32>> {
        let batch = matrix.batch_size(x)?;
        let limits = self.device.limits();
        let dispatch_limit = limits.max_compute_workgroups_per_dimension as usize;
        let (pipeline, cols, rows) =
            if batch >= Q4_TILED_MIN_BATCH || matrix.outputs() > dispatch_limit {
                (
                    &self.q4_tiled,
                    matrix.outputs().div_ceil(Q4_TILE_COLS),
                    batch.div_ceil(Q4_TILE_ROWS),
                )
            } else {
                (&self.q4, matrix.outputs(), batch)
            };
        if rows > dispatch_limit || cols > dispatch_limit {
            return Err(io::Error::other(
                "Q4_0 projection exceeds Vulkan dispatch limits",
            ));
        }
        let output_bytes = (batch as u64) * (matrix.outputs() as u64) * 4;
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        for size in [
            matrix.bytes().len() as u64,
            (x.len() as u64).saturating_mul(4),
            output_bytes,
        ] {
            if size > binding_limit {
                return Err(io::Error::other(
                    "Q4_0 projection exceeds Vulkan storage buffer limits",
                ));
            }
        }
        let storage = wgpu::BufferUsages::STORAGE;
        let input = |label, contents, usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let weights = input("Q4_0 packed weights", matrix.bytes(), storage);
        let activations = input("projection input", bytemuck::cast_slice(x), storage);
        let shape = [
            (matrix.inputs() / BLOCK_WIDTH) as u32,
            matrix.outputs() as u32,
            batch as u32,
        ];
        let params = input(
            "projection shape",
            bytemuck::cast_slice(&shape),
            wgpu::BufferUsages::UNIFORM,
        );
        let buffer = |label, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: output_bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let result = buffer("projection result", storage | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(
            "projection readback",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("projection buffers"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[&weights, &activations, &result, &params].map_with_index(),
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cols as u32, rows as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, Some(output_bytes));
        let submission = self.queue.submit([encoder.finish()]);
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
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(io::Error::other)?;
        rx.recv()
            .map_err(io::Error::other)?
            .map_err(io::Error::other)?;
        let mapped = slice.get_mapped_range().map_err(io::Error::other)?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

trait EnumerateBindings<'a, const N: usize> {
    fn map_with_index(self) -> [wgpu::BindGroupEntry<'a>; N];
}

impl<'a, const N: usize> EnumerateBindings<'a, N> for [&'a wgpu::Buffer; N] {
    fn map_with_index(self) -> [wgpu::BindGroupEntry<'a>; N] {
        std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: self[i].as_entire_binding(),
        })
    }
}
