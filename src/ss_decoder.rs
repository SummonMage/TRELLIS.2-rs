//! TRELLIS.2 sparse structure decoder, matching trellis.cpp v0.8.1 `ss_decoder.cpp`.

use std::{io, path::Path};

use candle_core::{DType, Device, Result, Tensor};
use half::f16;

use crate::gguf::{Gguf, Kind};

pub const LATENT_SIDE: usize = 16;
pub const LATENT_CHANNELS: usize = 8;
pub const LOGIT_SIDE: usize = 64;
pub const COORD_SIDE: usize = 32;

/// Dense 16³ latent → 64³ occupancy logits → sparse coordinates on a 32³ lattice.
pub struct SparseStructureDecoder {
    input: Conv3d,
    latent_blocks: [ResBlock; 4],
    up1: Conv3d,
    mid_blocks: [ResBlock; 2],
    up2: Conv3d,
    dense_blocks: [ResBlock; 2],
    output_norm: ChannelNorm,
    output: Conv3d,
}

impl SparseStructureDecoder {
    /// Load the F16 convolution kernels and F32 affine parameters from `ss_dec.gguf`.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut m = Gguf::open(path)?;
        Ok(Self {
            input: Conv3d::load(&mut m, "input_layer", LATENT_CHANNELS, 512, 3)?,
            latent_blocks: [
                ResBlock::load(&mut m, "middle_block.0", 512)?,
                ResBlock::load(&mut m, "middle_block.1", 512)?,
                ResBlock::load(&mut m, "blocks.0", 512)?,
                ResBlock::load(&mut m, "blocks.1", 512)?,
            ],
            up1: Conv3d::load(&mut m, "blocks.2.conv", 512, 128 * 8, 3)?,
            mid_blocks: [
                ResBlock::load(&mut m, "blocks.3", 128)?,
                ResBlock::load(&mut m, "blocks.4", 128)?,
            ],
            up2: Conv3d::load(&mut m, "blocks.5.conv", 128, 32 * 8, 3)?,
            dense_blocks: [
                ResBlock::load(&mut m, "blocks.6", 32)?,
                ResBlock::load(&mut m, "blocks.7", 32)?,
            ],
            output_norm: ChannelNorm::load(&mut m, "out_layer.0", 32)?,
            output: Conv3d::load(&mut m, "out_layer.2", 32, 1, 3)?,
        })
    }

    /// Decode flat channel-last flow output `[16³, 8]` into logits `[64³]`.
    ///
    /// Both use the token order `(x * side + y) * side + z`.
    pub fn logits(&self, latent: &[f32]) -> io::Result<Vec<f32>> {
        let shape = (LATENT_SIDE.pow(3), LATENT_CHANNELS);
        if latent.len() != shape.0 * shape.1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "expected sparse structure latent [16³, 8], got {} values",
                    latent.len()
                ),
            ));
        }
        let x = Tensor::from_slice(latent, shape, &Device::Cpu).map_err(io::Error::other)?;
        self.forward(&x)
            .and_then(|x| x.flatten_all()?.to_vec1::<f32>())
            .map_err(io::Error::other)
    }

    /// Return active `[x, y, z]` coordinates, in lexicographic order.
    ///
    /// A 32³-grid cell is active if any of its eight 64³-grid logits is positive.
    pub fn decode(&self, latent: &[f32]) -> io::Result<Vec<[i32; 3]>> {
        active_coords(&self.logits(latent)?)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = {
            let w = Windows::new(LATENT_SIDE)?;
            let mut h = self.input.forward(x, &w)?;
            for block in &self.latent_blocks {
                h = block.forward(&h, &w)?;
            }
            pixel_shuffle(&self.up1.forward(&h, &w)?, LATENT_SIDE)?
        };
        h = {
            let w = Windows::new(COORD_SIDE)?;
            for block in &self.mid_blocks {
                h = block.forward(&h, &w)?;
            }
            pixel_shuffle(&self.up2.forward(&h, &w)?, COORD_SIDE)?
        };
        let w = Windows::new(LOGIT_SIDE)?;
        for block in &self.dense_blocks {
            h = block.forward(&h, &w)?;
        }
        self.output
            .forward(&self.output_norm.forward(&h)?.silu()?, &w)
    }
}

/// Pool and threshold the flat `[64³]` logit grid exactly as the upstream CLI does.
pub fn active_coords(logits: &[f32]) -> io::Result<Vec<[i32; 3]>> {
    if logits.len() != LOGIT_SIDE.pow(3) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected sparse structure logits [64³]",
        ));
    }
    let mut coords = Vec::new();
    for x in 0..COORD_SIDE {
        for y in 0..COORD_SIDE {
            for z in 0..COORD_SIDE {
                let origin = ((2 * x * LOGIT_SIDE + 2 * y) * LOGIT_SIDE) + 2 * z;
                if [0, LOGIT_SIDE * LOGIT_SIDE].into_iter().any(|dx| {
                    [0, LOGIT_SIDE].into_iter().any(|dy| {
                        let i = origin + dx + dy;
                        logits[i] > 0.0 || logits[i + 1] > 0.0
                    })
                }) {
                    coords.push([x as i32, y as i32, z as i32]);
                }
            }
        }
    }
    Ok(coords)
}

fn read_parameter(m: &mut Gguf, name: &str, kind: Kind, dims: &[u64]) -> io::Result<Vec<u8>> {
    match m.tensors().get(name) {
        Some(info) if info.kind == kind && info.dims == dims => m.read_tensor(name),
        Some(info) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{name}: expected {kind:?} {dims:?}, got {:?} {:?}",
                info.kind, info.dims
            ),
        )),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("sparse structure checkpoint is missing {name}"),
        )),
    }
}

fn f32_vector(m: &mut Gguf, name: &str, len: usize) -> io::Result<Tensor> {
    let raw = read_parameter(m, name, Kind::F32, &[len as u64])?;
    let data = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    Tensor::from_vec(data, len, &Device::Cpu).map_err(io::Error::other)
}

struct ChannelNorm {
    weight: Tensor,
    bias: Tensor,
}

impl ChannelNorm {
    fn load(m: &mut Gguf, p: &str, channels: usize) -> io::Result<Self> {
        Ok(Self {
            weight: f32_vector(m, &format!("{p}.weight"), channels)?,
            bias: f32_vector(m, &format!("{p}.bias"), channels)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let centered = x.broadcast_sub(&x.mean_keepdim(1)?)?;
        let sigma = (centered.sqr()?.mean_keepdim(1)? + 1e-5)?.sqrt()?;
        centered
            .broadcast_div(&sigma)?
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)
    }
}

struct ResBlock {
    norm1: ChannelNorm,
    conv1: Conv3d,
    norm2: ChannelNorm,
    conv2: Conv3d,
}

impl ResBlock {
    fn load(m: &mut Gguf, p: &str, channels: usize) -> io::Result<Self> {
        Ok(Self {
            norm1: ChannelNorm::load(m, &format!("{p}.norm1"), channels)?,
            conv1: Conv3d::load(m, &format!("{p}.conv1"), channels, channels, 3)?,
            norm2: ChannelNorm::load(m, &format!("{p}.norm2"), channels)?,
            conv2: Conv3d::load(m, &format!("{p}.conv2"), channels, channels, 3)?,
        })
    }

    fn forward(&self, x: &Tensor, w: &Windows) -> Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward(x)?.silu()?, w)?;
        let h = self.conv2.forward(&self.norm2.forward(&h)?.silu()?, w)?;
        x + h
    }
}

/// The index map is reused by each convolution at this resolution. A sentinel
/// row at the end of the input supplies padding without extending spatial axes.
struct Windows {
    tokens: usize,
    indices: Tensor,
}

impl Windows {
    fn new(side: usize) -> Result<Self> {
        let tokens = side.pow(3);
        let mut indices = Vec::with_capacity(tokens * 27);
        let s = side as isize;
        for x in 0..s {
            for y in 0..s {
                for z in 0..s {
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                let (a, b, c) = (x + dx, y + dy, z + dz);
                                let i = if (0..s).contains(&a)
                                    && (0..s).contains(&b)
                                    && (0..s).contains(&c)
                                {
                                    ((a * s + b) * s + c) as u32
                                } else {
                                    tokens as u32
                                };
                                indices.push(i);
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            tokens,
            indices: Tensor::from_vec(indices, tokens * 27, &Device::Cpu)?,
        })
    }
}

struct Conv3d {
    kernel: usize,
    weight: Tensor,
    bias: Tensor,
}

impl Conv3d {
    fn load(m: &mut Gguf, p: &str, ci: usize, co: usize, k: usize) -> io::Result<Self> {
        let raw = read_parameter(
            m,
            &format!("{p}.weight"),
            Kind::F16,
            &[k as u64, k as u64, k as u64, (ci * co) as u64],
        )?;
        let data = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_bits(u16::from_le_bytes(b)))
            .collect();
        let weight = Self::pack(data, ci, co, k).map_err(io::Error::other)?;
        Ok(Self {
            kernel: k,
            weight,
            bias: f32_vector(m, &format!("{p}.bias"), co)?,
        })
    }

    fn pack(data: Vec<f16>, ci: usize, co: usize, k: usize) -> Result<Tensor> {
        // The converter flattens PyTorch [OC, IC, Kx, Ky, Kz] to rank 4 GGUF.
        // im2col gathers complete channel rows in Kx/Ky/Kz order.
        Tensor::from_vec(data, (co, ci, k, k, k), &Device::Cpu)?
            .permute((2, 3, 4, 1, 0))?
            .contiguous()?
            .reshape((k.pow(3) * ci, co))?
            .to_dtype(DType::F32)
    }

    fn forward(&self, x: &Tensor, w: &Windows) -> Result<Tensor> {
        let ci = x.dim(1)?;
        // v0.8.1's non-Metal ggml im2col stage rounds activations to F16, then
        // accumulates products in F32. Round once before gathering windows.
        let x = x.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        if self.kernel == 1 {
            return x.matmul(&self.weight)?.broadcast_add(&self.bias);
        }

        let x = x.pad_with_zeros(0, 0, 1)?;
        let cols = 27 * ci;
        // Bound im2col memory (a full 64³ × 864 F32 matrix is 864 MiB).
        let tile = (16 * 1024 * 1024 / (cols * size_of::<f32>())).min(w.tokens);
        let mut out = Vec::with_capacity(w.tokens.div_ceil(tile));
        for start in (0..w.tokens).step_by(tile) {
            let len = tile.min(w.tokens - start);
            let indices = w.indices.narrow(0, start * 27, len * 27)?;
            let patches = x.index_select(&indices, 0)?.reshape((len, cols))?;
            out.push(patches.matmul(&self.weight)?);
        }
        Tensor::cat(&out, 0)?.broadcast_add(&self.bias)
    }
}

fn pixel_shuffle(x: &Tensor, side: usize) -> Result<Tensor> {
    let co = x.dim(1)? / 8;
    // c = co_idx*8 + dx*4 + dy*2 + dz. Interleave each offset with its axis.
    x.reshape(&[side, side, side, co, 2, 2, 2])?
        .permute(&[0, 4, 1, 5, 2, 6, 3][..])?
        .contiguous()?
        .reshape(((2 * side).pow(3), co))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_axes_channels_and_zero_padding() -> Result<()> {
        let w = Windows::new(2)?;
        let mut weights = vec![f16::ZERO; 2 * 2 * 27];
        weights[27 + 2 * 9 + 3] = f16::from_f32(2.0); // output 0, input 1, (+1, 0, -1)
        weights[2 * 27 + 9 + 1] = f16::from_f32(-1.0); // output 1, input 0, (0, -1, 0)
        let conv = Conv3d {
            kernel: 3,
            weight: Conv3d::pack(weights, 2, 2, 3)?,
            bias: Tensor::from_slice(&[1f32, 2.], 2, &Device::Cpu)?,
        };
        let volume = Tensor::from_iter((0..16).map(|v| v as f32), &Device::Cpu)?.reshape((8, 2))?;
        let out = conv.forward(&volume, &w)?.to_vec2::<f32>()?;
        assert_eq!(
            out,
            [
                [1., 2.],
                [19., 2.],
                [1., 2.],
                [27., 0.],
                [1., 2.],
                [1., 2.],
                [1., -6.],
                [1., -8.]
            ]
        );
        Ok(())
    }

    #[test]
    fn shuffle_interleaves_xyz_and_keeps_channels_last() -> Result<()> {
        let x = Tensor::from_iter((0..128).map(|v| v as f32), &Device::Cpu)?.reshape((8, 16))?;
        let y = pixel_shuffle(&x, 2)?.to_vec2::<f32>()?;
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    let src = (((a / 2) * 2 + b / 2) * 2 + c / 2) * 16;
                    let offset = (a % 2) * 4 + (b % 2) * 2 + c % 2;
                    assert_eq!(
                        y[(a * 4 + b) * 4 + c],
                        [(src + offset) as f32, (src + offset + 8) as f32]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn occupancy_thresholds_and_deduplicates_in_xyz_order() {
        let mut logits = vec![-1.; LOGIT_SIDE.pow(3)];
        let i = |x, y, z| (x * LOGIT_SIDE + y) * LOGIT_SIDE + z;
        logits[i(63, 63, 63)] = 0.1;
        logits[i(1, 2, 5)] = 1.;
        logits[i(0, 3, 4)] = 1.;
        logits[i(6, 8, 9)] = 0.;
        assert_eq!(active_coords(&logits).unwrap(), [[0, 1, 2], [31, 31, 31]]);
        assert!(active_coords(&logits[..100]).is_err());
    }
}
