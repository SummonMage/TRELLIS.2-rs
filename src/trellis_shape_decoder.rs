//! Sparse TRELLIS.2 geometry and guided texture decoder.
//!
//! Adapted from `src/shape_decoder.rs` in
//! <https://github.com/SummonMage/TRELLIS.2-rs/tree/ed6df6553e1d4ab1503d6088ec49a17c9ec2545e>.

use std::{io, path::Path};

use super::trellis_gpu_weights::{Projector, sparse_conv::Grid};
use crate::{
    gguf::{Gguf, Kind},
    q4::Matrix,
    sparse::{Coord, NeighborTable, SUBM_TAPS, Subdivision},
};
use candle_core::{Device, Tensor};
use half::f16;

pub struct ShapeOutput {
    pub coords: Vec<Coord>,
    /// Seven raw output channels for each coordinate, in dual-grid order.
    pub feats7: Vec<f32>,
}

pub struct ShapeDecoder(Gguf);

type Project<'a> = dyn FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>> + 'a;

pub(super) struct ConvDevice<'a> {
    pub gpu: Option<&'a Projector>,
    pub budget: usize,
    pub cancel: &'a dyn Fn() -> io::Result<()>,
}

const STAGES: [(usize, usize, usize); 4] =
    [(1024, 4, 512), (512, 16, 256), (256, 8, 128), (128, 4, 64)];
const LATENT_SCALE: u32 = 1 << STAGES.len();
const LOW_RESOLUTION: u32 = 512;

enum DecodeMode<'a> {
    Shape,
    Coordinates,
    Texture(&'a mut dyn FnMut(usize, &[Coord]) -> io::Result<Subdivision>),
}

impl ShapeDecoder {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self(Gguf::open(path)?))
    }

    pub fn decode(
        &mut self,
        latent: &[f32],
        coords: &[Coord],
        resolution: u32,
        device: &ConvDevice<'_>,
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<ShapeOutput> {
        validate_latent(latent, coords, resolution)?;
        let (coords, feats7) =
            self.decode_stages(latent, coords, DecodeMode::Shape, device, &mut project)?;
        Ok(ShapeOutput { coords, feats7 })
    }

    /// Predict coordinates on the 512³ grid from a low-resolution shape latent.
    pub fn upsample(
        &mut self,
        latent: &[f32],
        coords: &[Coord],
        device: &ConvDevice<'_>,
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<Vec<Coord>> {
        validate_latent(latent, coords, LOW_RESOLUTION)?;
        let (coords, _) = self.decode_stages(
            latent,
            coords,
            DecodeMode::Coordinates,
            device,
            &mut project,
        )?;
        Ok(coords)
    }

    /// The texture VAE shares the same sparse backbone, but uses the mesh's
    /// encoder subdivisions rather than predicting occupancy.
    pub(crate) fn decode_guided(
        &mut self,
        latent: &[f32],
        coords: &[Coord],
        device: &ConvDevice<'_>,
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        mut guide: impl FnMut(usize, &[Coord]) -> io::Result<Subdivision>,
    ) -> io::Result<(Vec<Coord>, Vec<f32>)> {
        self.decode_stages(
            latent,
            coords,
            DecodeMode::Texture(&mut guide),
            device,
            &mut project,
        )
    }

    fn decode_stages(
        &mut self,
        latent: &[f32],
        coords: &[Coord],
        mut mode: DecodeMode<'_>,
        device: &ConvDevice<'_>,
        project: &mut Project,
    ) -> io::Result<(Vec<Coord>, Vec<f32>)> {
        let (kind, channels) = match mode {
            DecodeMode::Texture(_) => ("texture", 6),
            _ => ("shape", 7),
        };
        let mut coords = coords.to_vec();
        let mut h = self.linear("from_latent", latent, 32, 1024, project)?;
        (device.cancel)()?;
        let mut neighbors = NeighborTable::build(&coords)?;
        for (stage, (width, count, out)) in STAGES.into_iter().enumerate() {
            (device.cancel)()?;
            let start = std::time::Instant::now();
            eprintln!(
                "TRELLIS {kind} decoder stage {}: {} voxels",
                stage + 1,
                coords.len()
            );
            for block in 0..count {
                let name = format!("blocks.{stage}.{block}");
                let mut x = self
                    .load_conv(&format!("{name}.conv"), width, width)?
                    .run(&h, &neighbors, device, None)?;
                self.affine_norm(&format!("{name}.norm"), &mut x, width)?;
                // MLP expansion is fourfold; process in chunks to bound host and device memory.
                let first = self.load_linear(&format!("{name}.mlp.0"), width, width * 4)?;
                let second = self.load_linear(&format!("{name}.mlp.2"), width * 4, width)?;
                for (src, dst) in x.chunks(1024 * width).zip(h.chunks_mut(1024 * width)) {
                    let mut expanded = first.run(src, project)?;
                    silu(&mut expanded);
                    let y = second.run(&expanded, project)?;
                    for (d, v) in dst.iter_mut().zip(y) {
                        *d += v;
                    }
                }
            }
            let name = format!("blocks.{stage}.{count}");
            let children = match &mut mode {
                DecodeMode::Texture(guide) => guide(stage, &coords)?,
                _ => {
                    let logits =
                        self.linear(&format!("{name}.to_subdiv"), &h, width, 8, project)?;
                    if logits.iter().any(|x| !x.is_finite()) {
                        return Err(io::Error::other("non-finite shape subdivision logits"));
                    }
                    Subdivision::from_logits(&coords, &logits)?
                }
            };
            if children.coords().is_empty() {
                return Err(io::Error::other(format!(
                    "no {kind} voxels survived subdivision stage {stage}"
                )));
            }
            // Microsoft's upsample(..., upsample_times=4) returns the coordinates
            // after four subdivisions. The last block's feature ops can't change them.
            if matches!(mode, DecodeMode::Coordinates) && stage + 1 == STAGES.len() {
                return Ok((children.coords().to_vec(), Vec::new()));
            }
            let mut normalized = h.clone();
            self.affine_norm(&format!("{name}.norm1"), &mut normalized, width)?;
            silu(&mut normalized);
            // Only materialize the selected child rows; the packed expansion can
            // be much larger than the live feature table.
            let mut active = self
                .load_conv(&format!("{name}.conv1"), width, out * 8)?
                .run(&normalized, &neighbors, device, Some(&children))?;
            drop(normalized);
            norm(&mut active, out, 1e-6);
            silu(&mut active);
            coords = children.coords().to_vec();
            neighbors = NeighborTable::build(&coords)?;
            let mut decoded = self
                .load_conv(&format!("{name}.conv2"), out, out)?
                .run(&active, &neighbors, device, None)?;
            let skip_width = width / 8;
            let repeat = out / skip_width;
            for (&slot, row) in children
                .gather_indices()
                .iter()
                .zip(decoded.chunks_exact_mut(out))
            {
                let skip = &h[slot * skip_width..(slot + 1) * skip_width];
                for (channel, x) in row.iter_mut().enumerate() {
                    *x += skip[channel / repeat];
                }
            }
            h = decoded;
            eprintln!(
                "TRELLIS {kind} decoder stage {} finished in {:.2}s",
                stage + 1,
                start.elapsed().as_secs_f64()
            );
        }
        norm(&mut h, 64, 1e-5);
        let output = self.linear("output_layer", &h, 64, channels, project)?;
        Ok((coords, output))
    }

    fn read(&mut self, name: &str, dims: &[u64], kind: Kind) -> io::Result<Vec<u8>> {
        match self.0.tensors().get(name) {
            Some(t) if t.dims == dims && t.kind == kind => self.0.read_tensor(name),
            _ => Err(io::Error::other(format!(
                "unexpected or absent shape tensor {name}"
            ))),
        }
    }

    fn vector(&mut self, name: &str, width: usize) -> io::Result<Vec<f32>> {
        Ok(self
            .read(name, &[width as u64], Kind::F32)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect())
    }

    fn affine_norm(&mut self, name: &str, x: &mut [f32], width: usize) -> io::Result<()> {
        let weight = self.vector(&format!("{name}.weight"), width)?;
        let bias = self.vector(&format!("{name}.bias"), width)?;
        norm(x, width, 1e-6);
        for ((v, w), b) in x
            .iter_mut()
            .zip(weight.iter().cycle())
            .zip(bias.iter().cycle())
        {
            *v = *v * w + b;
        }
        Ok(())
    }

    fn load_linear(&mut self, name: &str, ci: usize, co: usize) -> io::Result<Linear> {
        let packed = self.read(
            &format!("{name}.weight"),
            &[ci as u64, co as u64],
            Kind::Q4_0,
        )?;
        Matrix::new(&packed, ci, co)?;
        let bias = self.vector(&format!("{name}.bias"), co)?;
        Ok(Linear { packed, ci, bias })
    }

    fn linear(
        &mut self,
        name: &str,
        x: &[f32],
        ci: usize,
        co: usize,
        project: &mut Project,
    ) -> io::Result<Vec<f32>> {
        let layer = self.load_linear(name, ci, co)?;
        let mut out = Vec::with_capacity(x.len() / ci * co);
        for rows in x.chunks(2048 * ci) {
            out.extend(layer.run(rows, project)?);
        }
        Ok(out)
    }

    fn load_conv(&mut self, name: &str, ci: usize, co: usize) -> io::Result<Conv> {
        let weights = self.read(
            &format!("{name}.weight"),
            &[ci as u64, SUBM_TAPS as u64, co as u64],
            Kind::F16,
        )?;
        let bias = self.vector(&format!("{name}.bias"), co)?;
        Ok(Conv { weights, bias, ci })
    }
}

fn validate_latent(latent: &[f32], coords: &[Coord], resolution: u32) -> io::Result<()> {
    if resolution == 0 || !resolution.is_multiple_of(LATENT_SCALE) || resolution > i32::MAX as u32 {
        return Err(io::Error::other(format!(
            "invalid shape resolution {resolution}"
        )));
    }
    // Four subdivisions map [0, grid) to [0, resolution), without clipping.
    let grid = (resolution / LATENT_SCALE) as i32;
    if coords.is_empty()
        || coords.len().checked_mul(32) != Some(latent.len())
        || coords.iter().flatten().any(|v| !(0..grid).contains(v))
    {
        return Err(io::Error::other(format!("invalid {grid}³ shape latent")));
    }
    Ok(())
}

const CONV_ROWS: usize = 128;

pub(crate) struct Conv {
    pub(crate) weights: Vec<u8>,
    pub(crate) bias: Vec<f32>,
    pub(crate) ci: usize,
}

impl Conv {
    fn cpu_weights(&self) -> io::Result<Tensor> {
        let data: Vec<_> = self
            .weights
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| f16::from_le_bytes(x).to_f32())
            .collect();
        Tensor::from_vec(data, (self.bias.len(), SUBM_TAPS * self.ci), &Device::Cpu)
            .and_then(|v| v.t())
            .map_err(io::Error::other)
    }

    pub(crate) fn run(
        &self,
        x: &[f32],
        table: &NeighborTable,
        device: &ConvDevice<'_>,
        children: Option<&Subdivision>,
    ) -> io::Result<Vec<f32>> {
        let co = self.bias.len();
        let mut out =
            Vec::with_capacity(children.map_or(table.rows() * co, |c| c.coords().len() * (co / 8)));
        let mut attempt = |gpu: &Projector| {
            gpu.sparse_conv(
                device.budget,
                &self.weights,
                x,
                Grid::Sparse(table),
                self.ci,
                co,
                device.cancel,
                |start, values| self.append(&mut out, start, values, children),
            )
        };
        if let Some(gpu) = device.gpu {
            match attempt(gpu) {
                Ok(()) => return Ok(out),
                Err(err) => {
                    (device.cancel)()?;
                    eprintln!(
                        "TRELLIS shape convolution {}/{} fell back to CPU: {err}",
                        self.ci, co
                    );
                    out.clear();
                }
            }
        }
        let weights = self.cpu_weights()?;
        for start in (0..table.rows()).step_by(CONV_ROWS) {
            (device.cancel)()?;
            let end = (start + CONV_ROWS).min(table.rows());
            if children.is_some_and(|c| c.parent_offsets()[start] == c.parent_offsets()[end]) {
                continue;
            }
            let rows = self.rows(&weights, x, table, start, end)?;
            self.append(&mut out, start, &rows, children);
        }
        Ok(out)
    }

    fn append(
        &self,
        out: &mut Vec<f32>,
        start: usize,
        rows: &[f32],
        children: Option<&Subdivision>,
    ) {
        let co = self.bias.len();
        if let Some(children) = children {
            let child_width = co / 8;
            let end = start + rows.len() / co;
            let range = children.parent_offsets()[start]..children.parent_offsets()[end];
            for &slot in &children.gather_indices()[range] {
                let local = slot * child_width - start * co;
                let bias = (slot % 8) * child_width;
                out.extend(
                    rows[local..local + child_width]
                        .iter()
                        .zip(&self.bias[bias..])
                        .map(|(x, b)| x + b),
                );
            }
        } else {
            out.extend(
                rows.iter()
                    .zip(self.bias.iter().cycle())
                    .map(|(x, b)| x + b),
            );
        }
    }

    fn rows(
        &self,
        weights: &Tensor,
        x: &[f32],
        table: &NeighborTable,
        start: usize,
        end: usize,
    ) -> io::Result<Vec<f32>> {
        let depth = SUBM_TAPS * self.ci;
        let mut gather = vec![0.; (end - start) * depth];
        for (row, patch) in (start..end).zip(gather.chunks_exact_mut(depth)) {
            for (tap, dst) in patch.chunks_exact_mut(self.ci).enumerate() {
                let source = table.indices()[tap * table.rows() + row];
                if source != table.sentinel() {
                    let source = source as usize * self.ci;
                    for (d, &s) in dst.iter_mut().zip(&x[source..source + self.ci]) {
                        *d = f16::from_f32(s).to_f32();
                    }
                }
            }
        }
        Tensor::from_vec(gather, (end - start, depth), &Device::Cpu)
            .and_then(|v| v.matmul(weights)?.flatten_all()?.to_vec1::<f32>())
            .map_err(io::Error::other)
    }
}

struct Linear {
    packed: Vec<u8>,
    ci: usize,
    bias: Vec<f32>,
}

impl Linear {
    fn run(&self, x: &[f32], project: &mut Project) -> io::Result<Vec<f32>> {
        let co = self.bias.len();
        let mut out = project(&Matrix::new(&self.packed, self.ci, co)?, x)?;
        if out.len() != x.len() / self.ci * co {
            return Err(io::Error::other("invalid shape projection length"));
        }
        for (v, b) in out.iter_mut().zip(self.bias.iter().cycle()) {
            *v += b;
        }
        Ok(out)
    }
}

pub(crate) fn norm(x: &mut [f32], width: usize, epsilon: f32) {
    for row in x.chunks_exact_mut(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / width as f32;
        let scale = (var + epsilon).sqrt().recip();
        for x in row {
            *x = (*x - mean) * scale;
        }
    }
}

pub(crate) fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v /= 1. + (-*v).exp());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_coordinates_fit_the_requested_output_grid() {
        let latent = [0.; 32];
        assert!(validate_latent(&latent, &[[31; 3]], 512).is_ok());
        assert!(validate_latent(&latent, &[[32; 3]], 512).is_err());
        assert!(validate_latent(&latent, &[[63; 3]], 1024).is_ok());
        assert!(validate_latent(&latent, &[[64; 3]], 1024).is_err());
        assert!(validate_latent(&latent, &[[127; 3]], 2048).is_ok());
        assert!(validate_latent(&latent, &[[128; 3]], 2048).is_err());
        assert!(validate_latent(&latent, &[[-1, 0, 0]], 1024).is_err());
        assert!(validate_latent(&latent, &[[0; 3]], 0).is_err());
        assert!(validate_latent(&latent, &[[0; 3]], 513).is_err());
        assert!(validate_latent(&latent[..31], &[[0; 3]], 512).is_err());
    }

    #[test]
    fn packed_patches_match_scalar_conv_with_asymmetric_weights() -> io::Result<()> {
        let table = NeighborTable::build(&[[0, 0, 0], [1, 0, 0], [1, 1, -1]])?;
        let x = [1., -2., 3., 4., -5., 6.];
        let w = (0..3 * SUBM_TAPS * 2)
            .map(|i| (i as f32 - 33.) / 16.)
            .collect::<Vec<_>>();
        let bias = vec![5., 1., -2.];
        let expected = crate::sparse::submanifold_conv3d(&table, &x, 2, &w, &bias)?;
        let conv = Conv {
            weights: w
                .iter()
                .flat_map(|&x| f16::from_f32(x).to_le_bytes())
                .collect(),
            bias,
            ci: 2,
        };
        let cpu = ConvDevice {
            gpu: None,
            budget: 0,
            cancel: &|| Ok(()),
        };
        assert_eq!(conv.run(&x, &table, &cpu, None)?, expected);
        Ok(())
    }

    #[test]
    #[ignore = "requires hardware Vulkan"]
    fn sparse_conv_matches_cpu_across_tiles() -> io::Result<()> {
        let gpu = crate::gpu::Vulkan::open(None, false)?;
        let gpu = Projector::open(gpu.info())?;
        let (ci, co) = (64, 41);
        let coords: Vec<_> = (0..78).map(|r| [r / 13, r % 13, r % 3]).collect();
        let table = NeighborTable::build(&coords)?;
        let weights: Vec<_> = (0..co * ci * SUBM_TAPS)
            .flat_map(|i| f16::from_f32(((i * 71 % 127) as f32 - 63.) / 337.).to_le_bytes())
            .collect();
        let x: Vec<_> = (0..coords.len() * ci)
            .map(|i| ((i * 13 % 43) as f32 - 21.) / 19.)
            .collect();
        let fixed = super::super::trellis_gpu_weights::sparse_conv::transposed_size(ci, co)
            + 2 * (2 * x.len() + weights.len() + 16);
        let mut actual = Vec::new();
        let mut starts = Vec::new();
        gpu.sparse_conv(
            fixed + 2 * 4 * (co + SUBM_TAPS) * 37,
            &weights,
            &x,
            Grid::Sparse(&table),
            ci,
            co,
            || Ok(()),
            |start, values| {
                starts.push(start);
                actual.extend_from_slice(values);
            },
        )?;
        assert_eq!(starts, [0, 37, 74]);
        let conv = Conv {
            weights,
            bias: vec![0.; co],
            ci,
        };
        let cpu = ConvDevice {
            gpu: None,
            budget: 0,
            cancel: &|| Ok(()),
        };
        let expected = conv.run(&x, &table, &cpu, None)?;
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().all(|x| x.is_finite()));
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("Sparse Vulkan vs CPU: maximum error {max_error:.8}");
        assert!(max_error < 0.0001);
        Ok(())
    }
}
