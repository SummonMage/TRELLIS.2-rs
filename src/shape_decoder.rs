//! Native geometry decoder for the 512³ shape SLAT.

use std::{io, path::Path};

use candle_core::{Device, Tensor};
use half::f16;

use crate::{
    gguf::{Gguf, Kind},
    q4::Matrix,
    sparse::{Coord, NeighborTable, SUBM_TAPS, Subdivision},
};

pub struct ShapeOutput {
    pub coords: Vec<Coord>,
    /// Seven raw output channels for each coordinate, in dual-grid order.
    pub feats7: Vec<f32>,
}

pub struct ShapeDecoder(Gguf);

type Project<'a> = dyn FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>> + 'a;

impl ShapeDecoder {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self(Gguf::open(path)?))
    }

    pub fn decode(
        &mut self,
        latent: &[f32],
        coords: &[Coord],
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<ShapeOutput> {
        if coords.is_empty()
            || coords.len().checked_mul(32) != Some(latent.len())
            || coords.iter().flatten().any(|v| !(0..32).contains(v))
        {
            return Err(io::Error::other("invalid 32³ shape latent"));
        }
        let mut coords = coords.to_vec();
        let mut h = self.linear("from_latent", latent, 32, 1024, &mut project)?;
        for (stage, (width, count, out)) in
            [(1024, 4, 512), (512, 16, 256), (256, 8, 128), (128, 4, 64)]
                .into_iter()
                .enumerate()
        {
            let neighbors = NeighborTable::build(&coords)?;
            for block in 0..count {
                let name = format!("blocks.{stage}.{block}");
                let mut x = self.conv(&format!("{name}.conv"), &h, &neighbors, width, width)?;
                self.affine_norm(&format!("{name}.norm"), &mut x, width)?;
                // MLP expansion is fourfold; process in chunks to bound host and device memory.
                let first = self.load_linear(&format!("{name}.mlp.0"), width, width * 4)?;
                let second = self.load_linear(&format!("{name}.mlp.2"), width * 4, width)?;
                for (src, dst) in x.chunks(1024 * width).zip(h.chunks_mut(1024 * width)) {
                    let mut expanded = first.run(src, &mut project)?;
                    silu(&mut expanded);
                    let y = second.run(&expanded, &mut project)?;
                    for (d, v) in dst.iter_mut().zip(y) {
                        *d += v;
                    }
                }
            }
            let name = format!("blocks.{stage}.{count}");
            let logits = self.linear(&format!("{name}.to_subdiv"), &h, width, 8, &mut project)?;
            if logits.iter().any(|x| !x.is_finite()) {
                return Err(io::Error::other("non-finite shape subdivision logits"));
            }
            let children = Subdivision::from_logits(&coords, &logits)?;
            if children.coords().is_empty() {
                return Err(io::Error::other(format!(
                    "no shape voxels survived subdivision stage {stage}"
                )));
            }
            let mut normalized = h.clone();
            self.affine_norm(&format!("{name}.norm1"), &mut normalized, width)?;
            silu(&mut normalized);
            let expand = self.load_conv(&format!("{name}.conv1"), width, out * 8)?;
            let mut active = Vec::with_capacity(children.coords().len() * out);
            // Only materialize the selected child rows; the packed expansion can
            // be much larger than the live feature table.
            for start in (0..coords.len()).step_by(CONV_ROWS) {
                let end = (start + CONV_ROWS).min(coords.len());
                let range = children.parent_offsets()[start]..children.parent_offsets()[end];
                if range.is_empty() {
                    continue;
                }
                let expanded = expand.rows(&normalized, &neighbors, start, end)?;
                for &slot in &children.gather_indices()[range] {
                    let local = (slot - start * 8) * out;
                    active.extend_from_slice(&expanded[local..local + out]);
                }
            }
            drop(normalized);
            norm(&mut active, out, 1e-6);
            silu(&mut active);
            coords = children.coords().to_vec();
            let child_neighbors = NeighborTable::build(&coords)?;
            let mut decoded = self.conv(
                &format!("{name}.conv2"),
                &active,
                &child_neighbors,
                out,
                out,
            )?;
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
        }
        norm(&mut h, 64, 1e-5);
        let feats7 = self.linear("output_layer", &h, 64, 7, &mut project)?;
        Ok(ShapeOutput { coords, feats7 })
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
        let weights = weights
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| f16::from_le_bytes(x).to_f32())
            .collect::<Vec<_>>();
        let weights = Tensor::from_vec(weights, (co, SUBM_TAPS * ci), &Device::Cpu)
            .and_then(|x| x.t())
            .map_err(io::Error::other)?;
        let bias = self.vector(&format!("{name}.bias"), co)?;
        Ok(Conv { weights, bias, ci })
    }

    fn conv(
        &mut self,
        name: &str,
        x: &[f32],
        table: &NeighborTable,
        ci: usize,
        co: usize,
    ) -> io::Result<Vec<f32>> {
        let conv = self.load_conv(name, ci, co)?;
        let mut out = Vec::with_capacity(table.rows() * co);
        for start in (0..table.rows()).step_by(CONV_ROWS) {
            out.extend(conv.rows(x, table, start, (start + CONV_ROWS).min(table.rows()))?);
        }
        Ok(out)
    }
}

const CONV_ROWS: usize = 128;

struct Conv {
    weights: Tensor,
    bias: Vec<f32>,
    ci: usize,
}

impl Conv {
    fn rows(
        &self,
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
        let mut output = Tensor::from_vec(gather, (end - start, depth), &Device::Cpu)
            .and_then(|v| v.matmul(&self.weights)?.flatten_all()?.to_vec1::<f32>())
            .map_err(io::Error::other)?;
        for (x, b) in output.iter_mut().zip(self.bias.iter().cycle()) {
            *x += b;
        }
        Ok(output)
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

fn norm(x: &mut [f32], width: usize, epsilon: f32) {
    for row in x.chunks_exact_mut(width) {
        let mean = row.iter().sum::<f32>() / width as f32;
        let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / width as f32;
        let scale = (var + epsilon).sqrt().recip();
        for x in row {
            *x = (*x - mean) * scale;
        }
    }
}

fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v /= 1. + (-*v).exp());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_patches_match_scalar_conv_with_asymmetric_weights() -> io::Result<()> {
        let table = NeighborTable::build(&[[0, 0, 0], [1, 0, 0], [1, 1, -1]])?;
        let x = [1., -2., 3., 4., -5., 6.];
        let w = (0..3 * SUBM_TAPS * 2)
            .map(|i| (i as f32 - 33.) / 16.)
            .collect::<Vec<_>>();
        let bias = vec![5., 1., -2.];
        let weights = Tensor::from_vec(w.clone(), (3, SUBM_TAPS * 2), &Device::Cpu)
            .and_then(|v| v.t())
            .map_err(io::Error::other)?;
        let expected = crate::sparse::submanifold_conv3d(&table, &x, 2, &w, &bias)?;
        let conv = Conv {
            weights,
            bias,
            ci: 2,
        };
        assert_eq!(conv.rows(&x, &table, 0, 3)?, expected);
        assert_eq!(conv.rows(&x, &table, 1, 2)?, expected[3..6]);
        Ok(())
    }
}
