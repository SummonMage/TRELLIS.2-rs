//! DINOv3 ViT-L/16 encoder with checkpoint projections and attention delegated to a backend.

use std::{io, path::Path};

use candle_core::{Device, Result, Tensor, bail};

use crate::{
    dino::DinoPatchEmbed,
    gguf::{Gguf, Kind},
    q4::Matrix,
};

pub const BLOCKS: usize = 24;
const WIDTH: usize = 1024;
const MLP_WIDTH: usize = 4096;
const HEADS: usize = 16;
const HEAD_DIM: usize = WIDTH / HEADS;
const PATCH_SIZE: usize = 16;
const PREFIX_TOKENS: usize = 5;
const NORM_EPSILON: f64 = 1e-5;

/// Holds the patch stem in memory and streams one packed matrix at a time from the checkpoint.
pub struct DinoEncoder {
    patch_embed: DinoPatchEmbed,
    model: Gguf,
}

impl DinoEncoder {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Ok(Self {
            patch_embed: DinoPatchEmbed::load(path, &Device::Cpu)?,
            model: Gguf::open(path)?,
        })
    }

    /// Encode one ImageNet-normalized F32 RGB image of shape `[1, 3, H, W]`.
    ///
    /// H and W must be positive multiples of 16. Returns a CPU tensor `[1, tokens, 1024]`
    /// including the class token, four register tokens, then row-major patch tokens.
    ///
    /// `project` receives a packed Q4_0 matrix and contiguous `[tokens, inputs]` activations;
    /// it returns `[tokens, outputs]` without bias. `attend(q, k, v, heads, tokens, head_dim)`
    /// receives and returns contiguous `[heads, tokens, head_dim]` data. It computes unmasked
    /// scaled dot-product attention with scale `1 / sqrt(head_dim)`; Q and K already have RoPE.
    pub fn forward(
        &mut self,
        normalized_rgb: &Tensor,
        project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        attend: impl FnMut(&[f32], &[f32], &[f32], usize, usize, usize) -> io::Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.forward_prefix(normalized_rgb, BLOCKS, project, attend)
    }

    /// Like [`Self::forward`], but runs only the specified number of leading blocks.
    /// The final non-affine normalization still runs, including for zero blocks.
    pub fn forward_prefix(
        &mut self,
        normalized_rgb: &Tensor,
        blocks: usize,
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        mut attend: impl FnMut(&[f32], &[f32], &[f32], usize, usize, usize) -> io::Result<Vec<f32>>,
    ) -> Result<Tensor> {
        if blocks > BLOCKS {
            bail!("DINOv3 has only {BLOCKS} blocks, requested {blocks}");
        }
        let (batch, _, height, width) = normalized_rgb.dims4()?;
        if batch != 1 {
            bail!("DINOv3 encoder expects a single image");
        }
        let input = normalized_rgb.to_device(&Device::Cpu)?;
        let mut x = self.patch_embed.forward(&input)?.squeeze(0)?;
        if blocks != 0 {
            let rope = Rope::new(height / PATCH_SIZE, width / PATCH_SIZE)?;
            for i in 0..blocks {
                let name = format!("blocks.{i}");
                let y = affine_norm(&mut self.model, &format!("{name}.norm1"), &x)?;
                let qkv = linear(
                    &mut self.model,
                    &format!("{name}.attn.qkv"),
                    &y,
                    3 * WIDTH,
                    false,
                    &mut project,
                )?;
                let y = attention(&qkv, &rope, &mut attend)?;
                let y = linear(
                    &mut self.model,
                    &format!("{name}.attn.proj"),
                    &y,
                    WIDTH,
                    true,
                    &mut project,
                )?;
                x = residual(&mut self.model, &format!("{name}.gamma_1"), &x, &y)?;
                let y = affine_norm(&mut self.model, &format!("{name}.norm2"), &x)?;
                let y = linear(
                    &mut self.model,
                    &format!("{name}.mlp.fc1"),
                    &y,
                    MLP_WIDTH,
                    true,
                    &mut project,
                )?
                .gelu_erf()?;
                let y = linear(
                    &mut self.model,
                    &format!("{name}.mlp.fc2"),
                    &y,
                    WIDTH,
                    true,
                    &mut project,
                )?;
                x = residual(&mut self.model, &format!("{name}.gamma_2"), &x, &y)?;
            }
        }
        // trellis.cpp deliberately does not use the checkpoint's norm.weight or norm.bias.
        layer_norm(&x)?.unsqueeze(0)
    }
}

fn f32_vector(model: &mut Gguf, name: &str, len: usize) -> Result<Tensor> {
    let Some(info) = model.tensors().get(name) else {
        bail!("DINOv3 checkpoint is missing {name}");
    };
    if info.kind != Kind::F32 || info.dims != [len as u64] {
        bail!("DINOv3 expected F32 vector {name} of length {len}");
    }
    let bytes = model.read_tensor(name)?;
    let values: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    Tensor::from_vec(values, len, &Device::Cpu)
}

fn linear(
    model: &mut Gguf,
    name: &str,
    x: &Tensor,
    outputs: usize,
    bias: bool,
    project: &mut impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
) -> Result<Tensor> {
    let (tokens, inputs) = x.dims2()?;
    let weight = format!("{name}.weight");
    let Some(info) = model.tensors().get(&weight) else {
        bail!("DINOv3 checkpoint is missing {weight}");
    };
    if info.kind != Kind::Q4_0 || info.dims != [inputs as u64, outputs as u64] {
        bail!("DINOv3 expected Q4_0 weight {weight} with GGUF dimensions [{inputs}, {outputs}]");
    }
    let activations = x.flatten_all()?.to_vec1::<f32>()?;
    let output = {
        let bytes = model.read_tensor(&weight)?;
        let matrix = Matrix::new(&bytes, inputs, outputs)?;
        project(&matrix, &activations)?
    };
    let output = Tensor::from_vec(output, (tokens, outputs), &Device::Cpu)?;
    if bias {
        output.broadcast_add(&f32_vector(model, &format!("{name}.bias"), outputs)?)
    } else {
        Ok(output)
    }
}

fn layer_norm(x: &Tensor) -> Result<Tensor> {
    let centered = x.broadcast_sub(&x.mean_keepdim(1)?)?;
    let std_dev = centered
        .sqr()?
        .mean_keepdim(1)?
        .affine(1., NORM_EPSILON)?
        .sqrt()?;
    centered.broadcast_div(&std_dev)
}

fn affine_norm(model: &mut Gguf, name: &str, x: &Tensor) -> Result<Tensor> {
    let weight = f32_vector(model, &format!("{name}.weight"), WIDTH)?;
    let bias = f32_vector(model, &format!("{name}.bias"), WIDTH)?;
    layer_norm(x)?.broadcast_mul(&weight)?.broadcast_add(&bias)
}

fn residual(model: &mut Gguf, gamma: &str, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let gamma = f32_vector(model, gamma, WIDTH)?;
    x.add(&y.broadcast_mul(&gamma)?)
}

struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    fn new(rows: usize, cols: usize) -> Result<Self> {
        const AXIS_DIM: usize = HEAD_DIM / 4;
        let tokens = PREFIX_TOKENS + rows * cols;
        let mut cos = vec![1.; tokens * HEAD_DIM];
        let mut sin = vec![0.; tokens * HEAD_DIM];
        let freq: [f32; AXIS_DIM] =
            std::array::from_fn(|j| 1. / 100.0f32.powf(j as f32 / AXIS_DIM as f32));
        for row in 0..rows {
            for col in 0..cols {
                let coords = [
                    2. * (row as f32 + 0.5) / rows as f32 - 1.,
                    2. * (col as f32 + 0.5) / cols as f32 - 1.,
                ];
                let base = (PREFIX_TOKENS + row * cols + col) * HEAD_DIM;
                for (axis, coord) in coords.into_iter().enumerate() {
                    for (j, freq) in freq.into_iter().enumerate() {
                        let (s, c) = (std::f32::consts::TAU * coord * freq).sin_cos();
                        let d = base + axis * AXIS_DIM + j;
                        cos[d] = c;
                        cos[d + HEAD_DIM / 2] = c;
                        sin[d] = s;
                        sin[d + HEAD_DIM / 2] = s;
                    }
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (tokens, HEAD_DIM), &Device::Cpu)?,
            sin: Tensor::from_vec(sin, (tokens, HEAD_DIM), &Device::Cpu)?,
        })
    }

    // The input is [heads, tokens, head_dim], and each pair spans the two halves.
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let first = x.narrow(2, 0, HEAD_DIM / 2)?;
        let second = x.narrow(2, HEAD_DIM / 2, HEAD_DIM / 2)?;
        let rotated = Tensor::cat(&[&second.neg()?, &first], 2)?;
        x.broadcast_mul(&self.cos)?
            .add(&rotated.broadcast_mul(&self.sin)?)
    }
}

fn attention(
    qkv: &Tensor,
    rope: &Rope,
    attend: &mut impl FnMut(&[f32], &[f32], &[f32], usize, usize, usize) -> io::Result<Vec<f32>>,
) -> Result<Tensor> {
    let (tokens, _) = qkv.dims2()?;
    let qkv = qkv.reshape((tokens, 3, HEADS, HEAD_DIM))?;
    let pick = |i| qkv.narrow(1, i, 1)?.squeeze(1)?.transpose(0, 1);
    let q = rope.apply(&pick(0)?)?.flatten_all()?.to_vec1::<f32>()?;
    let k = rope.apply(&pick(1)?)?.flatten_all()?.to_vec1::<f32>()?;
    let v = pick(2)?.flatten_all()?.to_vec1::<f32>()?;
    let output = attend(&q, &k, &v, HEADS, tokens, HEAD_DIM)?;
    Tensor::from_vec(output, (HEADS, tokens, HEAD_DIM), &Device::Cpu)?
        .transpose(0, 1)?
        .reshape((tokens, WIDTH))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_preserves_prefix_and_rotates_row_and_column_pairs_independently() -> Result<()> {
        let rope = Rope::new(4, 2)?;
        let tokens = PREFIX_TOKENS + 8;
        let mut x = vec![0.; tokens * HEAD_DIM];
        for token in x.as_chunks_mut::<HEAD_DIM>().0 {
            token[0] = 1.;
            token[16] = 2.;
            token[32] = 3.;
            token[48] = 4.;
        }
        let y = rope
            .apply(&Tensor::from_slice(
                &x,
                (1, tokens, HEAD_DIM),
                &Device::Cpu,
            )?)?
            .squeeze(0)?
            .to_vec2::<f32>()?;
        for (actual, expected) in y[..PREFIX_TOKENS].iter().zip(x.as_chunks::<HEAD_DIM>().0) {
            assert_eq!(actual, expected);
        }
        // Grid point (0, 0): height angle -3π/2, width angle -π.
        let top_left = &y[PREFIX_TOKENS];
        // Grid point (1, 0): height angle -π/2, same width angle.
        let next_row = &y[PREFIX_TOKENS + 2];
        for (token, first, second) in [(top_left, -3., 1.), (next_row, 3., -1.)] {
            for (i, expected) in [(0, first), (16, -2.), (32, second), (48, -4.)] {
                assert!((token[i] - expected).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn attention_splits_qkv_into_head_major_and_reassembles_token_major() -> Result<()> {
        // A single patch is centered on both axes, so its RoPE is also identity.
        let rope = Rope::new(1, 1)?;
        let tokens = PREFIX_TOKENS + 1;
        let values: Vec<_> = (0..tokens * 3 * WIDTH).map(|i| i as f32).collect();
        let qkv = Tensor::from_slice(&values, (tokens, 3 * WIDTH), &Device::Cpu)?;
        let y = attention(&qkv, &rope, &mut |q, k, v, heads, count, dim| {
            assert_eq!((heads, count, dim), (HEADS, tokens, HEAD_DIM));
            for (part, data) in [q, k, v].into_iter().enumerate() {
                for t in 0..tokens {
                    for h in 0..HEADS {
                        let got = (h * tokens + t) * HEAD_DIM;
                        let expected = (t * 3 + part) * WIDTH + h * HEAD_DIM;
                        assert_eq!(
                            data[got..got + HEAD_DIM],
                            values[expected..expected + HEAD_DIM]
                        );
                    }
                }
            }
            Ok(v.to_vec())
        })?;
        for (token, actual) in y.to_vec2::<f32>()?.into_iter().enumerate() {
            let start = (token * 3 + 2) * WIDTH;
            assert_eq!(actual, values[start..start + WIDTH]);
        }
        Ok(())
    }
}
