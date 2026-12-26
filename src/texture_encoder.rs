//! Deterministic FDG shape posterior for TRELLIS.2 mesh texturing.

use std::{error::Error, fs, io, path::Path};

use candle_core::{DType, Device, Tensor, safetensors::BufferedSafetensors};

use crate::{
    sparse::{Coord, NeighborTable},
    texture_grid::Grid,
    trellis_shape_decoder::{Conv, ConvDevice, norm, silu},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const STAGES: [(usize, usize); 5] = [(64, 0), (128, 4), (256, 8), (512, 16), (1024, 4)];

struct Encoder(BufferedSafetensors);

impl Encoder {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let value = self.0.load(name, &Device::Cpu)?;
        if value.dims() != shape {
            return Err(format!("unexpected shape for {name}: {:?}", value.dims()).into());
        }
        Ok(value.to_dtype(DType::F32)?)
    }

    fn vector(&self, name: &str, width: usize) -> Result<Vec<f32>> {
        Ok(self.tensor(name, &[width])?.to_vec1()?)
    }

    fn conv(&self, name: &str, ci: usize, co: usize) -> Result<Conv> {
        // FlexGEMM stores [out, tap, in] in the decoder's native tap order.
        let view = self.0.get(&format!("{name}.weight"))?;
        if view.shape() != [co, 3, 3, 3, ci] || DType::try_from(view.dtype())? != DType::F16 {
            return Err(format!("expected fp16 shape encoder kernel {name}").into());
        }
        Ok(Conv {
            weights: view.data().to_vec(),
            bias: self.vector(&format!("{name}.bias"), co)?,
            ci,
        })
    }

    fn linear(&self, name: &str, ci: usize, co: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.tensor(&format!("{name}.weight"), &[co, ci])?.t()?,
            bias: self.tensor(&format!("{name}.bias"), &[co])?,
        })
    }

    fn affine_norm(&self, name: &str, x: &mut [f32], width: usize) -> Result<()> {
        let scale = self.vector(&format!("{name}.weight"), width)?;
        let bias = self.vector(&format!("{name}.bias"), width)?;
        norm(x, width, 1e-6);
        for row in x.chunks_exact_mut(width) {
            for i in 0..width {
                row[i] = row[i] * scale[i] + bias[i];
            }
        }
        Ok(())
    }
}

struct Linear {
    weight: Tensor,
    bias: Tensor,
}

impl Linear {
    fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        let ci = self.weight.dim(0)?;
        let x = Tensor::from_slice(x, (x.len() / ci, ci), &Device::Cpu)?;
        Ok(x.matmul(&self.weight)?
            .broadcast_add(&self.bias)?
            .flatten_all()?
            .to_vec1()?)
    }
}

/// Spatial-to-channel packing and skip pooling share the decoder's x-fastest
/// child order. Missing octants leave zero-filled channel groups.
fn downsample(
    children: &[Coord],
    parents: &[Coord],
    conv: &[f32],
    skip: &[f32],
    width: usize,
) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let stride = width / 8;
    let mut packed = vec![0.; parents.len() * width];
    let mut pooled = vec![0.; packed.len()];
    for (i, &[x, y, z]) in children.iter().enumerate() {
        let parent = parents
            .binary_search(&[x >> 1, y >> 1, z >> 1])
            .map_err(|_| io::Error::other("missing shape encoder parent"))?;
        let slot = ((x & 1) | (y & 1) << 1 | (z & 1) << 2) as usize;
        let dst = (parent * 8 + slot) * stride;
        packed[dst..dst + stride].copy_from_slice(&conv[i * stride..(i + 1) * stride]);
        // Each stage doubles width: eight child vectors become one parent
        // vector by averaging consecutive groups of four input channels.
        let start = i * width / 2;
        for (j, group) in skip[start..start + width / 2].chunks_exact(4).enumerate() {
            pooled[dst + j] = group.iter().sum::<f32>() * 0.25;
        }
    }
    Ok((packed, pooled))
}

/// Return the unnormalized posterior mean in `grid.levels[4]` order.
pub(crate) fn encode(weights: &Path, grid: &Grid, device: &ConvDevice<'_>) -> Result<Vec<f32>> {
    if grid.levels[0].is_empty() || grid.features.len() != grid.levels[0].len() * 6 {
        return Err("invalid FDG shape encoder input".into());
    }
    (device.cancel)()?;
    let path = weights.join("shape_enc_next_dc_f16c32_fp16.safetensors");
    let encoder = Encoder(BufferedSafetensors::new(fs::read(path)?)?);
    let mut h = encoder.linear("input_layer", 6, 64)?.run(&grid.features)?;
    let mut table = NeighborTable::build(&grid.levels[0])?;
    for (stage, (width, count)) in STAGES.into_iter().enumerate() {
        (device.cancel)()?;
        let coords = &grid.levels[stage];
        eprintln!(
            "TRELLIS shape encoder stage {}: {} voxels",
            stage + 1,
            coords.len()
        );
        for block in 0..count {
            let name = format!("blocks.{stage}.{block}");
            let mut x = encoder
                .conv(&format!("{name}.conv"), width, width)?
                .run(&h, &table, device, None)?;
            encoder.affine_norm(&format!("{name}.norm"), &mut x, width)?;
            let first = encoder.linear(&format!("{name}.mlp.0"), width, width * 4)?;
            let second = encoder.linear(&format!("{name}.mlp.2"), width * 4, width)?;
            for (src, dst) in x.chunks(1024 * width).zip(h.chunks_mut(1024 * width)) {
                (device.cancel)()?;
                let mut expanded = first.run(src)?;
                silu(&mut expanded);
                for (d, v) in dst.iter_mut().zip(second.run(&expanded)?) {
                    *d += v;
                }
            }
        }
        let Some(parents) = grid.levels.get(stage + 1) else {
            break;
        };
        let name = format!("blocks.{stage}.{count}");
        let out = width * 2;
        let mut x = h.clone();
        encoder.affine_norm(&format!("{name}.norm1"), &mut x, width)?;
        silu(&mut x);
        let reduced = encoder
            .conv(&format!("{name}.conv1"), width, out / 8)?
            .run(&x, &table, device, None)?;
        drop(x);
        let (mut packed, skip) = downsample(coords, parents, &reduced, &h, out)?;
        drop(h);
        drop(reduced);
        table = NeighborTable::build(parents)?;
        norm(&mut packed, out, 1e-6);
        silu(&mut packed);
        h = encoder
            .conv(&format!("{name}.conv2"), out, out)?
            .run(&packed, &table, device, None)?;
        for (v, residual) in h.iter_mut().zip(skip) {
            *v += residual;
        }
    }
    norm(&mut h, 1024, 1e-5);
    let posterior = encoder.linear("to_latent", 1024, 64)?.run(&h)?;
    Ok(posterior
        .chunks_exact(64)
        .flat_map(|row| row[..32].iter().copied())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_to_channel_uses_parent_order_and_x_fastest_slots() {
        let children = [[2, 1, 0], [1, 0, 1], [0, 0, 0]];
        let parents = [[0, 0, 0], [1, 0, 0]];
        let skip: Vec<_> = (0..12).map(|n| n as f32).collect();
        let (packed, pooled) = downsample(&children, &parents, &[1., 2., 3.], &skip, 8).unwrap();
        assert_eq!((packed[10], packed[5], packed[0]), (1., 2., 3.));
        assert_eq!((pooled[10], pooled[5], pooled[0]), (1.5, 5.5, 9.5));
        assert_eq!(pooled.iter().filter(|&&x| x != 0.).count(), 3);
    }

    #[test]
    #[ignore = "requires local TRELLIS shape encoder checkpoint"]
    fn encode_tiny_surface() -> Result<()> {
        let weights =
            std::env::var_os("TRELLIS_TEST_MODELS").expect("set the checkpoint directory");
        let cpu = ConvDevice {
            gpu: None,
            budget: 0,
            cancel: &|| Ok(()),
        };
        let mut grid = crate::texture_grid::voxelize(
            &[[0., 0., 0.], [1., 0., 0.], [1., 0.002, 0.]],
            &[[0, 1, 2]],
        )?;
        grid.levels = std::array::from_fn(|level| vec![[0; 3], [16 >> level, 0, 0]]);
        grid.features = vec![0.5; 12];
        grid.features[0] = -0.5;
        let means = encode(Path::new(&weights), &grid, &cpu)?;
        assert_eq!(means.len(), 64);
        assert!(means.iter().all(|v| v.is_finite()));
        assert_ne!(means[..32], means[32..]);
        Ok(())
    }
}
