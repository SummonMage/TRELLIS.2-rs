//! Vulkan projection with job-local, budgeted Q4 weight residency.
use std::{collections::HashMap, io, path::Path, sync::mpsc};

use crate::{
    gguf::{Gguf, Kind},
    gpu::Vulkan,
    q4::Matrix,
};
use pollster::block_on;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

#[path = "trellis_sparse_conv.rs"]
pub(super) mod sparse_conv;
#[path = "trellis_structure.rs"]
pub(super) mod structure;

pub(super) struct Projector {
    device: wgpu::Device,
    queue: wgpu::Queue,
    packed_scalar: wgpu::ComputePipeline,
    packed_tiled: wgpu::ComputePipeline,
    expanded_pipeline: wgpu::ComputePipeline,
    expand: wgpu::ComputePipeline,
    sparse_conv: sparse_conv::Pipelines,
    cooperative: Option<Cooperative>,
}

struct Cooperative {
    packed: wgpu::ComputePipeline,
    expanded: wgpu::ComputePipeline,
    aligned: Option<wgpu::ComputePipeline>,
    expand: wgpu::ComputePipeline,
    convolution: wgpu::ComputePipeline,
}

impl Cooperative {
    fn projection(&self, expanded: bool, outputs: usize) -> &wgpu::ComputePipeline {
        if !expanded {
            &self.packed
        } else if outputs.is_multiple_of(16) {
            self.aligned.as_ref().unwrap_or(&self.expanded)
        } else {
            &self.expanded
        }
    }
}

#[derive(Default)]
pub(super) struct Weights {
    buffers: HashMap<(usize, usize), Resident>,
    staged: Vec<Staged>,
    bytes: usize,
    reported_fallback: bool,
}

struct Staged {
    name: String,
    inputs: usize,
    outputs: usize,
    packed: Vec<u8>,
    resident: Resident,
}

struct Resident {
    buffer: Buffer,
    expanded: bool,
}

const EXPANDED_BUDGET: usize = 4 << 30;

#[derive(Clone, Copy)]
struct LayerSize {
    packed: usize,
    dense: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Storage {
    Missing,
    Packed,
    Expanded,
}

// Keep as many distinct weights as possible before upgrading their format.
// An upgrade needs the packed source, dense destination and uniform to
// coexist until the expansion dispatch has finished.
fn fill_layers(layers: &[LayerSize], storage: &mut [Storage], mut free: usize) {
    for (layer, storage) in layers.iter().zip(&mut *storage) {
        if *storage == Storage::Missing && layer.packed <= free {
            *storage = Storage::Packed;
            free -= layer.packed;
        }
    }
    for (layer, storage) in layers.iter().zip(storage) {
        if let Some(dense) = layer.dense {
            if *storage == Storage::Packed && dense + 16 <= free {
                *storage = Storage::Expanded;
                free -= dense - layer.packed;
            }
        }
    }
}

impl Projector {
    pub(super) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(super) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub(super) fn open(selected: &wgpu::AdapterInfo) -> io::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .find(|adapter| adapter.get_info() == *selected)
            .ok_or_else(|| io::Error::other("TRELLIS Vulkan adapter disappeared"))?;
        let supported = adapter.limits();
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
        limits.max_buffer_size = supported.max_buffer_size;
        let features = wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX | wgpu::Features::SHADER_F16;
        // RADV's default subgroup size is 64 on RDNA 3. Don't request
        // varying subgroup sizes: every workgroup is one full wave.
        let want_matrix = adapter.get_info().vendor == 0x1002
            && adapter.get_info().driver == "radv"
            && adapter.get_info().subgroup_max_size == 64
            && adapter.features().contains(features)
            && adapter.cooperative_matrix_properties().iter().any(|p| {
                use wgpu::CooperativeScalarType::{F16, F32};
                (
                    p.m_size,
                    p.n_size,
                    p.k_size,
                    p.ab_type,
                    p.cr_type,
                    p.saturating_accumulation,
                ) == (16, 16, 16, F16, F32, false)
            });
        let request = |enable| {
            block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("TRELLIS resident projections"),
                required_limits: limits.clone(),
                required_features: if enable {
                    features
                } else {
                    wgpu::Features::empty()
                },
                // SAFETY: only the checked 16×16×16 F16/F32 Vulkan matrix configuration
                // is used, with one full subgroup and uniform matrix operations.
                experimental_features: if enable {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    Default::default()
                },
                ..Default::default()
            }))
        };
        let ((device, queue), matrix_enabled) = match request(want_matrix) {
            Ok(pair) => (pair, want_matrix),
            Err(_) if want_matrix => (request(false).map_err(io::Error::other)?, false),
            Err(err) => return Err(io::Error::other(err)),
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TRELLIS tiled Q4 projection"),
            source: wgpu::ShaderSource::Wgsl(include_str!("trellis_resident_q4.wgsl").into()),
        });
        let packed_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TRELLIS packed Q4 projection"),
            source: wgpu::ShaderSource::Wgsl(include_str!("trellis_resident_packed.wgsl").into()),
        });
        let pipeline =
            |module: &wgpu::ShaderModule, entry_point: &str, constants: &[(&str, f64)]| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    layout: None,
                    module,
                    entry_point: Some(entry_point),
                    label: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            };
        let packed_scalar = pipeline(&packed_shader, "project", &[]);
        let packed_tiled = pipeline(&packed_shader, "project_tiled", &[]);
        let expanded_pipeline = pipeline(&shader, "project", &[("expanded", 1.0)]);
        let expand = pipeline(&shader, "expand", &[]);
        let sparse_conv = sparse_conv::Pipelines::new(&device);
        if let Some(err) = block_on(scope.pop()) {
            return Err(io::Error::other(err));
        }
        let cooperative = matrix_enabled
            .then(|| {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("TRELLIS Radeon matrix kernels"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("trellis_cooperative.wgsl").into(),
                    ),
                });
                let mut kernels = Cooperative {
                    packed: pipeline(&shader, "project", &[]),
                    expanded: pipeline(&shader, "project", &[("expanded", 1.0)]),
                    aligned: None,
                    expand: pipeline(&shader, "expand_half", &[]),
                    convolution: pipeline(&shader, "convolution", &[]),
                };
                if let Some(err) = block_on(scope.pop()) {
                    eprintln!("TRELLIS cooperative matrix unavailable: {err}");
                    None
                } else {
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let aligned = pipeline(&shader, "project_aligned", &[]);
                    if let Some(err) = block_on(scope.pop()) {
                        eprintln!("TRELLIS direct FP16 matrix loads unavailable: {err}");
                    } else {
                        kernels.aligned = Some(aligned);
                    }
                    eprintln!("TRELLIS Vulkan cooperative matrix enabled");
                    Some(kernels)
                }
            })
            .flatten();
        Ok(Self {
            device,
            queue,
            packed_scalar,
            packed_tiled,
            expanded_pipeline,
            expand,
            sparse_conv,
            cooperative,
        })
    }

    fn binding_limit(&self) -> usize {
        let limits = self.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size) as usize
    }

    fn rows(&self, budget: usize, matrix: &Matrix<'_>, fixed: usize) -> usize {
        let binding = self.binding_limit();
        let dispatch = self.device.limits().max_compute_workgroups_per_dimension as usize;
        if fixed > binding || matrix.outputs().div_ceil(32) > dispatch {
            return 0;
        }
        let (input, output) = (matrix.inputs() * 4, matrix.outputs() * 4);
        (budget.saturating_sub(fixed + 16) / (input + 2 * output))
            .min(binding / input.max(output))
            .min(dispatch * 16)
    }

    fn expansion(&self, inputs: usize, outputs: usize) -> Option<(usize, [usize; 2])> {
        // Cooperative multiplication already rounds each weight to FP16.
        // Pad odd output rows to a whole u32 so each expansion lane owns its word.
        let (row_bytes, groups) = if self.cooperative.is_some() {
            (
                outputs.div_ceil(2).checked_mul(4)?,
                [outputs.div_ceil(128), inputs],
            )
        } else {
            (outputs.checked_mul(4)?, [inputs.div_ceil(64), outputs])
        };
        let size = inputs.checked_mul(row_bytes)?;
        let dispatch = self.device.limits().max_compute_workgroups_per_dimension as usize;
        (size <= self.binding_limit() && groups.iter().all(|&n| n <= dispatch))
            .then_some((size, groups))
    }

    fn expand(&self, matrix: &Matrix<'_>, packed: &Buffer, size: usize) -> Buffer {
        let (_, groups) = self
            .expansion(matrix.inputs(), matrix.outputs())
            .expect("planned expansion");
        let (pipeline, output_binding) = self
            .cooperative
            .as_ref()
            .map_or((&self.expand, 2), |cooperative| (&cooperative.expand, 5));
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TRELLIS expanded weights"),
            size: size as u64,
            usage: Usage::STORAGE,
            mapped_at_creation: false,
        });
        let dims = [(matrix.inputs() / 32) as u32, matrix.outputs() as u32, 0, 0];
        let params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&dims),
                usage: Usage::UNIFORM,
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: packed.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: output_binding,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups[0] as u32, groups[1] as u32, 1);
        }
        self.queue.submit([encoder.finish()]);
        output
    }

    fn run(&self, matrix: &Matrix<'_>, x: &[f32], weights: &Resident) -> io::Result<Vec<f32>> {
        let batch = matrix.batch_size(x)?;
        let init = |contents, usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage,
                })
        };
        let input = init(bytemuck::cast_slice(x), Usage::STORAGE);
        let dims = [
            (matrix.inputs() / 32) as u32,
            matrix.outputs() as u32,
            batch as u32,
            0,
        ];
        let params = init(bytemuck::cast_slice(&dims), Usage::UNIFORM);
        let size = (batch * matrix.outputs() * 4) as u64;
        let alloc = |usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = alloc(Usage::STORAGE | Usage::COPY_SRC);
        let readback = alloc(Usage::MAP_READ | Usage::COPY_DST);
        let entries = [&weights.buffer, &input, &output, &params];
        let entries = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: entries[i].as_entire_binding(),
        });
        let dispatch = self.device.limits().max_compute_workgroups_per_dimension as usize;
        let (pipeline, cols, rows) = if let Some(matrix_pipeline) = self
            .cooperative
            .as_ref()
            .filter(|_| batch >= 16 || weights.expanded)
        {
            let kernel = matrix_pipeline.projection(weights.expanded, matrix.outputs());
            (kernel, matrix.outputs().div_ceil(16), batch.div_ceil(16))
        } else if weights.expanded {
            (
                &self.expanded_pipeline,
                matrix.outputs().div_ceil(32),
                batch.div_ceil(32),
            )
        } else if batch >= 8 || matrix.outputs() > dispatch {
            (
                &self.packed_tiled,
                matrix.outputs().div_ceil(32),
                batch.div_ceil(16),
            )
        } else {
            (&self.packed_scalar, matrix.outputs(), batch)
        };
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cols as u32, rows as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, Some(size));
        let submission = self.queue.submit([encoder.finish()]);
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
        Ok(bytemuck::cast_slice(&slice.get_mapped_range().map_err(io::Error::other)?).to_vec())
    }

    fn upload(&self, matrix: &Matrix<'_>, expand: bool, size: usize) -> Resident {
        let packed = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("TRELLIS Q4 weights"),
                contents: matrix.bytes(),
                usage: Usage::STORAGE,
            });
        Resident {
            buffer: if expand {
                self.expand(matrix, &packed, size)
            } else {
                packed
            },
            expanded: expand,
        }
    }

    pub(super) fn stage_flow(
        &self,
        checkpoint: &Path,
        weights: &mut Weights,
        limit: usize,
        check_cancel: impl Fn() -> io::Result<()>,
    ) -> io::Result<()> {
        if limit <= weights.bytes {
            return Ok(());
        }
        let mut gguf = Gguf::open(checkpoint)?;
        // Flow borrows these immutable linear weights from its own checkpoint
        // allocations. Exclude temporary timestep weights and non-linear tensors.
        let binding = self.binding_limit();
        let mut layers: Vec<_> = gguf
            .tensors()
            .iter()
            .filter_map(|(name, tensor)| {
                let [inputs, outputs] = tensor.dims.as_slice() else {
                    return None;
                };
                if !matches!(tensor.kind, Kind::Q4_0)
                    || !name.ends_with(".weight")
                    || !(name.starts_with("blocks.")
                        || name == "input_layer.weight"
                        || name == "out_layer.weight")
                {
                    return None;
                }
                let (inputs, outputs) = (
                    usize::try_from(*inputs).ok()?,
                    usize::try_from(*outputs).ok()?,
                );
                let packed = (inputs.checked_mul(outputs)? / 32 * 18).next_multiple_of(4);
                (packed != 0 && packed <= binding).then(|| {
                    let dense = self.expansion(inputs, outputs).map(|(size, _)| size);
                    (name.clone(), inputs, outputs, LayerSize { packed, dense })
                })
            })
            .collect();
        layers.sort_by_key(|(_, _, _, size)| std::cmp::Reverse(size.packed));
        let before: Vec<_> = layers
            .iter()
            .map(|(name, _, _, _)| weights.staged.iter().position(|entry| entry.name == *name))
            .collect();
        let mut plan: Vec<_> = before
            .iter()
            .map(|index| match index {
                None => Storage::Missing,
                Some(i) if weights.staged[*i].resident.expanded => Storage::Expanded,
                Some(_) => Storage::Packed,
            })
            .collect();
        let sizes: Vec<_> = layers.iter().map(|(_, _, _, size)| *size).collect();
        fill_layers(&sizes, &mut plan, limit - weights.bytes);

        // Follow the same two passes as the planner to honor its peak bound.
        let mut indices = before;
        for (i, (name, inputs, outputs, size)) in layers.into_iter().enumerate() {
            if plan[i] != Storage::Missing && indices[i].is_none() {
                check_cancel()?;
                let packed = gguf.read_tensor(&name)?;
                let matrix = Matrix::new(&packed, inputs, outputs)?;
                let resident =
                    self.stage_upload(|| self.upload(&matrix, false, size.packed), false)?;
                indices[i] = Some(weights.staged.len());
                weights.staged.push(Staged {
                    name,
                    inputs,
                    outputs,
                    packed,
                    resident,
                });
                weights.bytes += size.packed;
            }
        }
        for (i, index) in indices.into_iter().enumerate() {
            if plan[i] == Storage::Expanded {
                let entry = &mut weights.staged[index.expect("planned packed source")];
                if !entry.resident.expanded {
                    check_cancel()?;
                    let matrix = Matrix::new(&entry.packed, entry.inputs, entry.outputs)?;
                    let size = sizes[i].dense.expect("planned expanded size");
                    let resident = self.stage_upload(
                        || Resident {
                            buffer: self.expand(&matrix, &entry.resident.buffer, size),
                            expanded: true,
                        },
                        true,
                    )?;
                    weights.bytes += size - sizes[i].packed;
                    entry.resident = resident;
                }
            }
        }
        Ok(())
    }

    fn stage_upload(&self, upload: impl FnOnce() -> Resident, wait: bool) -> io::Result<Resident> {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let resident = upload();
        let result = if wait {
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(io::Error::other)
        } else {
            Ok(wgpu::PollStatus::QueueEmpty)
        };
        let (validation, oom) = (validation.pop(), oom.pop());
        if let Some(err) = block_on(validation).or(block_on(oom)) {
            return Err(io::Error::other(err));
        }
        result?;
        Ok(resident)
    }

    pub(super) fn project(
        &self,
        matrix: &Matrix<'_>,
        x: &[f32],
        weights: &mut Weights,
        budget: usize,
        resident_limit: usize,
        check_cancel: impl Fn() -> io::Result<()>,
    ) -> io::Result<Vec<f32>> {
        let data = matrix.bytes();
        let key = (data.as_ptr() as usize, data.len());
        weights.adopt(key, matrix);
        let packed_size = data.len().next_multiple_of(4);
        let cached = weights.buffers.get(&key);
        let other = weights.bytes - cached.map_or(0, |entry| entry.buffer.size() as usize);
        let expanded_size = self
            .expansion(matrix.inputs(), matrix.outputs())
            .map(|(size, _)| size)
            .filter(|&size| {
                cached.is_none()
                    && budget >= EXPANDED_BUDGET
                    && other + size <= resident_limit
                    && self.rows(
                        budget.saturating_sub(other + packed_size + 16),
                        matrix,
                        size,
                    ) != 0
            });
        let expand = expanded_size.is_some();
        let size = cached.map_or(expanded_size.unwrap_or(packed_size), |entry| {
            entry.buffer.size() as usize
        });
        let batch = matrix.batch_size(x)?;
        let workspace = budget.saturating_sub(other + if expand { packed_size + 16 } else { 0 });
        let rows = self.rows(workspace, matrix, size).min(batch);
        if rows == 0 {
            return Err(io::Error::other(
                "TRELLIS projection exceeds Vulkan budget or limits",
            ));
        }
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let uploaded = cached.is_none().then(|| self.upload(matrix, expand, size));
        let buffer = cached.or(uploaded.as_ref()).unwrap();
        let result = (|| {
            if rows == batch {
                check_cancel()?;
                return self.run(matrix, x, buffer);
            }
            let mut output = Vec::with_capacity(batch * matrix.outputs());
            for chunk in x.chunks(rows * matrix.inputs()) {
                check_cancel()?;
                output.extend(self.run(matrix, chunk, buffer)?);
            }
            Ok(output)
        })();
        let validation = validation.pop();
        let oom = oom.pop();
        let errors = (block_on(validation), block_on(oom));
        if let Some(err) = errors.0.or(errors.1) {
            return Err(io::Error::other(err));
        }
        if result.is_ok() && weights.bytes + size <= resident_limit {
            if let Some(buffer) = uploaded {
                weights.buffers.insert(key, buffer);
                weights.bytes += size;
            }
        }
        result
    }
}

impl Weights {
    fn adopt(&mut self, key: (usize, usize), matrix: &Matrix<'_>) {
        if !self.buffers.contains_key(&key) {
            // Compare exactly once per matrix, not by a potentially colliding
            // fingerprint. Subsequent calls use the flow-local pointer key.
            if let Some(index) = self.staged.iter().position(|entry| {
                entry.inputs == matrix.inputs()
                    && entry.outputs == matrix.outputs()
                    && entry.packed == matrix.bytes()
            }) {
                self.buffers
                    .insert(key, self.staged.swap_remove(index).resident);
            }
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn report(&self, stage: &str) {
        if self.bytes > 0 {
            let expanded = self.buffers.values().filter(|entry| entry.expanded).count();
            eprintln!(
                "TRELLIS {stage}: {:.1} MiB of resident Vulkan weights ({} expanded, {} packed, {} unused staged)",
                self.bytes as f64 / (1 << 20) as f64,
                expanded,
                self.buffers.len() - expanded,
                self.staged.len(),
            );
        }
    }

    pub(super) fn report_fallback(&mut self, err: &io::Error) {
        if !self.reported_fallback {
            eprintln!("TRELLIS resident projection fell back: {err}");
            self.reported_fallback = true;
        }
    }
}

pub(super) fn open(gpu: Option<&Vulkan>) -> Option<Projector> {
    gpu.and_then(|gpu| match Projector::open(gpu.info()) {
        Ok(projector) => Some(projector),
        Err(err) => {
            eprintln!("TRELLIS resident Vulkan projections unavailable: {err}");
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residency_planner_counts_peak_and_keeps_packed_coverage() {
        let sizes = [
            LayerSize {
                packed: 36,
                dense: Some(256),
            },
            LayerSize {
                packed: 18,
                dense: Some(128),
            },
            LayerSize {
                packed: 8,
                dense: None,
            },
        ];
        for budget in 0..=512 {
            let mut plan = [Storage::Missing; 3];
            fill_layers(&sizes, &mut plan, budget);
            let mut bytes = sizes
                .iter()
                .zip(plan)
                .filter_map(|(size, storage)| (storage != Storage::Missing).then_some(size.packed))
                .sum::<usize>();
            assert!(bytes <= budget);
            if budget >= 62 {
                assert!(!plan.contains(&Storage::Missing));
            }
            for (size, storage) in sizes.iter().zip(plan) {
                if storage == Storage::Expanded {
                    let dense = size.dense.unwrap();
                    assert!(bytes + dense + 16 <= budget);
                    bytes += dense - size.packed;
                }
            }
        }
        let mut plan = [Storage::Packed, Storage::Expanded, Storage::Packed];
        fill_layers(&sizes, &mut plan, 271);
        assert_eq!(plan, [Storage::Packed, Storage::Expanded, Storage::Packed]);
        fill_layers(&sizes, &mut plan, 272);
        assert_eq!(
            plan,
            [Storage::Expanded, Storage::Expanded, Storage::Packed]
        );
    }

    #[test]
    #[ignore = "requires hardware Vulkan and all three local TRELLIS denoisers"]
    fn staged_projection_fills_multiple_real_checkpoint_budgets() {
        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        let models = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("set the checkpoint directory"),
        );
        for gib in [2, 5, 9, 13, 15] {
            let limit = gib << 30;
            let mut total = 0;
            let mut flows = Vec::new();
            for name in [
                "ss_flow.gguf",
                "shape_flow_512.gguf",
                "shape_flow_1024.gguf",
            ] {
                let mut weights = Weights::default();
                projector
                    .stage_flow(&models.join(name), &mut weights, limit - total, || Ok(()))
                    .unwrap();
                total += weights.bytes();
                flows.push(weights);
            }
            assert!(total <= limit);
            // Large budgets need not fill: all three checkpoints can already be
            // resident, and cooperative projections use half the expanded storage.
            let saturation_floor = if projector.cooperative.is_some() {
                7 << 30
            } else {
                14 << 30
            };
            assert!(
                total >= (limit - (64 << 20)).min(saturation_floor),
                "{gib} GiB: {total} bytes"
            );
            eprintln!("{gib} GiB resident limit: {total} actual checkpoint bytes");
            let before = flows[1].bytes();
            // Reuse what was staged; reclaim space from the completed flow.
            drop(flows.remove(0));
            let fine = flows[1].bytes();
            projector
                .stage_flow(
                    &models.join("shape_flow_512.gguf"),
                    &mut flows[0],
                    limit - fine,
                    || Ok(()),
                )
                .unwrap();
            assert!(flows[0].bytes() >= before);
            assert!(flows[0].bytes() + fine <= limit);
        }
    }

    #[test]
    #[ignore = "requires hardware Vulkan and local TRELLIS checkpoints"]
    fn staged_projection_reuses_actual_checkpoint_weight() {
        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        let checkpoint = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("set the checkpoint directory"),
        )
        .join("shape_flow_512.gguf");
        let limit = 7 << 30;
        let mut weights = Weights::default();
        projector
            .stage_flow(&checkpoint, &mut weights, limit, || Ok(()))
            .unwrap();
        let bytes = weights.bytes();
        let minimum = if projector.cooperative.is_some() {
            2
        } else {
            4
        } << 30;
        assert!((minimum..=limit).contains(&bytes), "{bytes}");
        let staged = weights.staged.len();
        let layer = &weights.staged[0];
        let (inputs, outputs) = (layer.inputs, layer.outputs);
        let data = layer.packed.clone();
        let matrix = Matrix::new(&data, inputs, outputs).unwrap();
        let x: Vec<_> = (0..inputs * 2).map(|i| (i % 19) as f32 / 32.0).collect();
        let expected = matrix.project(&x).unwrap();
        let mut different = data.clone();
        *different.last_mut().unwrap() ^= 1;
        let mismatch = Matrix::new(&different, inputs, outputs).unwrap();
        weights.adopt((different.as_ptr() as usize, different.len()), &mismatch);
        assert_eq!(weights.staged.len(), staged);
        for _ in 0..2 {
            let actual = projector
                .project(&matrix, &x, &mut weights, 8 << 30, limit, || Ok(()))
                .unwrap();
            assert_eq!(weights.staged.len(), staged - 1);
            assert_eq!(weights.buffers.len(), 1);
            assert_eq!(weights.bytes(), bytes);
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| (a - b).abs() <= 0.002 * (1.0 + b.abs()))
            );
        }
        eprintln!("staged {bytes} actual checkpoint bytes in {staged} buffers");
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn resident_projection_matches_cpu_and_reuses_weights() {
        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        // Exercise odd output strides as well as direct FP16 loads with
        // aligned columns and a partial final tile of activation rows.
        for outputs in [33, 48] {
            check_resident_projection(&projector, outputs);
        }
    }

    fn check_resident_projection(projector: &Projector, outputs: usize) {
        let (inputs, rows) = (96, 35);
        let mut data = Vec::new();
        for block in 0..inputs / 32 * outputs {
            data.extend_from_slice(&[0, 0x30 + (block % 6) as u8]);
            data.extend((0..16).map(|i| ((block * 17 + i * 27) % 256) as u8));
        }
        let matrix = Matrix::new(&data, inputs, outputs).unwrap();
        let x: Vec<_> = (0..inputs * rows)
            .map(|i| ((i * 13 % 47) as f32 - 23.0) / 32.0)
            .collect();
        let expected = matrix.project(&x).unwrap();
        let size = data.len().next_multiple_of(4);
        let low = size + 16 + 2 * (inputs + 2 * outputs) * 4;
        let high = 1 << 20;
        assert_eq!(projector.rows(low, &matrix, size), 2);
        assert!(projector.rows(high, &matrix, size) >= rows);
        for (budget, bytes) in [
            (low, 0),
            (high, size),
            (
                EXPANDED_BUDGET,
                if projector.cooperative.is_some() {
                    inputs * outputs.div_ceil(2) * 4
                } else {
                    inputs * outputs * 4
                },
            ),
        ] {
            let mut weights = Weights::default();
            for _ in 0..2 {
                let actual = projector
                    .project(&matrix, &x, &mut weights, budget, budget / 2, || Ok(()))
                    .unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() < 0.0002)
                );
                assert_eq!(weights.bytes(), bytes);
                assert_eq!(weights.buffers.len(), usize::from(bytes != 0));
            }
        }
    }

    #[test]
    #[ignore = "projection benchmark; requires hardware Vulkan"]
    fn benchmark_resident_projection() {
        use std::{hint::black_box, time::Instant};

        let gpu = Vulkan::open(None, false).unwrap();
        let projector = Projector::open(gpu.info()).unwrap();
        let (inputs, outputs, rows) = (1536, 6144, 4096);
        let mut data = vec![0x98; inputs * outputs / 32 * 18];
        for block in data.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&[0, 0x30]);
        }
        let matrix = Matrix::new(&data, inputs, outputs).unwrap();
        let x = vec![0.25; inputs * rows];
        let mut packed = Weights::default();
        let mut expanded = Weights::default();
        let packed_budget = EXPANDED_BUDGET / 2;
        drop(gpu.project(&matrix, &x).unwrap());
        drop(
            projector
                .project(
                    &matrix,
                    &x,
                    &mut packed,
                    packed_budget,
                    packed_budget / 2,
                    || Ok(()),
                )
                .unwrap(),
        );
        drop(
            projector
                .project(
                    &matrix,
                    &x,
                    &mut expanded,
                    EXPANDED_BUDGET,
                    EXPANDED_BUDGET / 2,
                    || Ok(()),
                )
                .unwrap(),
        );
        for _ in 0..3 {
            let start = Instant::now();
            black_box(gpu.project(&matrix, &x).unwrap());
            let original = start.elapsed();
            let measure = |weights: &mut Weights, budget| {
                let start = Instant::now();
                let actual = projector
                    .project(&matrix, &x, weights, budget, budget / 2, || Ok(()))
                    .unwrap();
                let elapsed = start.elapsed();
                assert!(actual.iter().all(|&value| value == 24.0));
                elapsed
            };
            let packed_time = measure(&mut packed, packed_budget);
            let expanded_time = measure(&mut expanded, EXPANDED_BUDGET);
            eprintln!(
                "{}, Q4 projection {rows}×{inputs}→{outputs}: original {original:?}, packed {packed_time:?}, expanded {expanded_time:?}; {} / {} bytes cached",
                gpu.info().name,
                packed.bytes(),
                expanded.bytes(),
            );
        }
    }
}
