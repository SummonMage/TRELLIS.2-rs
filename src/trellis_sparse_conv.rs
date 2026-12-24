//! Tiled shape-decoder convolution. Only one kernel and a bounded output
//! stripe are resident; implicit patch gathering avoids an N × 27C buffer.
use pollster::block_on;

use super::{Projector, Usage, mpsc};
use crate::sparse::{NeighborTable, SUBM_TAPS};
use std::io;
use wgpu::{Buffer, util::DeviceExt};

#[derive(Clone, Copy)]
pub(crate) enum Grid<'a> {
    Sparse(&'a NeighborTable),
    Dense(usize),
}

impl Grid<'_> {
    fn rows(self) -> usize {
        match self {
            Self::Sparse(table) => table.rows(),
            Self::Dense(side) => side.pow(3),
        }
    }

    fn neighbor(self, row: usize, tap: usize) -> u32 {
        match self {
            Self::Sparse(table) => {
                let s = table.indices()[tap * table.rows() + row];
                if s == table.sentinel() {
                    u32::MAX
                } else {
                    s as u32
                }
            }
            Self::Dense(side) => {
                let offset =
                    |x: usize, delta: usize| (x + delta).checked_sub(1).filter(|&x| x < side);
                match (
                    offset(row / (side * side), tap / 9),
                    offset(row / side % side, tap / 3 % 3),
                    offset(row % side, tap % 3),
                ) {
                    (Some(x), Some(y), Some(z)) => ((x * side + y) * side + z) as u32,
                    _ => u32::MAX,
                }
            }
        }
    }
}

pub(super) struct Pipelines {
    expand: wgpu::ComputePipeline,
    project: wgpu::ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TRELLIS sparse convolution"),
            source: wgpu::ShaderSource::Wgsl(include_str!("trellis_sparse_conv.wgsl").into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                layout: None,
                module: &module,
                entry_point: Some(entry),
                label: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            expand: pipeline("expand_conv"),
            project: pipeline("project_conv"),
        }
    }
}

fn stripe_rows(budget: usize, binding: usize, fixed: usize, co: usize) -> usize {
    let neighbors = SUBM_TAPS * 4;
    let output = co * 4;
    (budget.saturating_sub(fixed) / (2 * (neighbors + output)))
        .min(binding / neighbors.max(output))
        .min(1024)
}

pub(in super::super) fn transposed_size(ci: usize, co: usize) -> usize {
    ci * SUBM_TAPS * co.div_ceil(2) * 4
}

impl Projector {
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn sparse_conv(
        &self,
        budget: usize,
        packed: &[u8],
        x: &[f32],
        grid: Grid<'_>,
        ci: usize,
        co: usize,
        check_cancel: impl Fn() -> io::Result<()>,
        mut consume: impl FnMut(usize, &[f32]),
    ) -> io::Result<()> {
        let depth = ci * SUBM_TAPS;
        let transposed_size = transposed_size(ci, co);
        let input_size = x.len() * 2;
        let binding = self.binding_limit();
        let dispatch = self.device.limits().max_compute_workgroups_per_dimension as usize;
        // Include possible upload staging for both inputs and the packed kernel.
        let fixed = transposed_size + 2 * (input_size + packed.len() + 16);
        let rows = stripe_rows(budget, binding, fixed, co);
        if ci == 0
            || co == 0
            || grid.rows() == 0
            || packed.len() != depth * co * 2
            || x.len() != grid.rows() * ci
            || !ci.is_multiple_of(2)
            || transposed_size.max(input_size).max(packed.len()) > binding
            || depth.div_ceil(16).max(co.div_ceil(16)) > dispatch
            || rows == 0
        {
            return Err(io::Error::other(
                "shape convolution exceeds Vulkan budget or limits",
            ));
        }
        let init = |data: &[u8], usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: data,
                    usage,
                })
        };
        let alloc = |size, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let group = |pipeline: &wgpu::ComputePipeline, bindings: &[(u32, &Buffer)]| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|&(binding, buf)| wgpu::BindGroupEntry {
                    binding,
                    resource: buf.as_entire_binding(),
                })
                .collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let run = |encoder: &mut wgpu::CommandEncoder,
                   pipeline: &wgpu::ComputePipeline,
                   group: &wgpu::BindGroup,
                   cols,
                   rows| {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(cols, rows, 1);
        };
        check_cancel()?;
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            // Match the CPU reference's rounding, independent of the GPU's
            // pack2x16float behavior.
            let input = {
                let rounded: Vec<_> = x
                    .chunks_exact(2)
                    .map(|pair| {
                        u32::from(half::f16::from_f32(pair[0]).to_bits())
                            | (u32::from(half::f16::from_f32(pair[1]).to_bits()) << 16)
                    })
                    .collect();
                init(bytemuck::cast_slice(&rounded), Usage::STORAGE)
            };
            let transposed = alloc(transposed_size as u64, Usage::STORAGE);
            let output = alloc((rows * co * 4) as u64, Usage::STORAGE | Usage::COPY_SRC);
            let readback = alloc(output.size(), Usage::MAP_READ | Usage::COPY_DST);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let packed = init(packed, Usage::STORAGE);
                let params = [
                    ci as u32,
                    co as u32,
                    0,
                    u32::from(matches!(grid, Grid::Dense(_))),
                ];
                let params = init(bytemuck::cast_slice(&params), Usage::UNIFORM);
                let pipeline = &self.sparse_conv.expand;
                let group = group(pipeline, &[(0, &packed), (3, &params), (5, &transposed)]);
                run(
                    &mut encoder,
                    pipeline,
                    &group,
                    depth.div_ceil(16) as u32,
                    co.div_ceil(16) as u32,
                );
            }
            let mut indices = Vec::with_capacity(rows * SUBM_TAPS);
            for start in (0..grid.rows()).step_by(rows) {
                check_cancel()?;
                let count = rows.min(grid.rows() - start);
                indices.clear();
                for r in start..start + count {
                    for tap in 0..SUBM_TAPS {
                        indices.push(grid.neighbor(r, tap));
                    }
                }
                let neighbors = init(bytemuck::cast_slice(&indices), Usage::STORAGE);
                let params = [ci as u32, co as u32, count as u32, 0];
                let params = init(bytemuck::cast_slice(&params), Usage::UNIFORM);
                let (pipeline, tile) = self
                    .cooperative
                    .as_ref()
                    .filter(|_| co >= 16)
                    .map_or((&self.sparse_conv.project, 32), |m| (&m.convolution, 16));
                let group = group(
                    pipeline,
                    &[
                        (0, &transposed),
                        (1, &input),
                        (2, &output),
                        (3, &params),
                        (4, &neighbors),
                    ],
                );
                run(
                    &mut encoder,
                    pipeline,
                    &group,
                    co.div_ceil(tile) as u32,
                    count.div_ceil(tile) as u32,
                );
                let bytes = (count * co * 4) as u64;
                encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, Some(bytes));
                let submission = self.queue.submit([encoder.finish()]);
                let slice = readback.slice(..bytes);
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
                consume(
                    start,
                    bytemuck::cast_slice(&slice.get_mapped_range().map_err(io::Error::other)?),
                );
                readback.unmap();
                encoder = self.device.create_command_encoder(&Default::default());
            }
            Ok(())
        })();
        let (validation, oom) = (validation.pop(), oom.pop());
        if let Some(err) = block_on(validation).or(block_on(oom)) {
            return Err(io::Error::other(err));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stripes_fit_both_upload_and_readback() {
        let fixed = 768 << 20;
        let per_row = 2 * (SUBM_TAPS + 4096) * 4;
        assert_eq!(stripe_rows(fixed + per_row - 1, usize::MAX, fixed, 4096), 0);
        assert_eq!(
            stripe_rows(fixed + 17 * per_row, usize::MAX, fixed, 4096),
            17
        );
        assert_eq!(stripe_rows(8 << 30, 4096 * 4 * 5, fixed, 4096), 5);
    }
}
